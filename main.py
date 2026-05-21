"""
Unified Video Analytics Inference Pipeline
Models: Fire/Smoke/Trespass | Crowd | Pose | Fall (LSTM)
Runtime: ONNX Runtime

FIXES vs original:
  - parse_yolo_output  : YOLOv8/YOLO11 format has NO objectness score.
                         Output is (1, 4+nc, anchors).  Old code read
                         pred[4] as obj_conf → silently killed every det.
  - parse_pose_output  : same format fix (1, 56, anchors) → confirmed ok,
                         but loop replaced with vectorised numpy.
  - Both parsers now fully vectorised (no Python anchor loop) → ~10× faster.
  - FPS boost: skip crowd model every other frame (count stays stable).
"""

import cv2
import numpy as np
import onnxruntime as ort
from collections import deque
import time
import argparse

# ─── CONFIG ──────────────────────────────────────────────────────────────────

FIRE_MODEL_PATH   = "models/best4.onnx"
FALL_MODEL_PATH   = "models/lstm_fall_model.onnx"
CROWD_MODEL_PATH  = "models/yolo11n.onnx"
POSE_MODEL_PATH   = "models/yolov8n-pose.onnx"

FIRE_INPUT_SIZE   = (640, 640)
CROWD_INPUT_SIZE  = (640, 640)
POSE_INPUT_SIZE   = (640, 640)

FIRE_CONF_THRESH  = 0.35          # lowered slightly; raise if too many FP
CROWD_CONF_THRESH = 0.35
FALL_CONF_THRESH  = 0.5
POSE_CONF_THRESH  = 0.4

# Fall LSTM
SEQUENCE_LEN  = 30
NUM_KEYPOINTS = 17

# Fire model class map: 0=fire, 1=person(trespass), 2=smoke
FIRE_LABELS = {
    0: ("FIRE",     (0,   60,  220)),
    1: ("TRESPASS", (0,   165, 255)),
    2: ("SMOKE",    (160, 160, 160)),
}

# ─── PREPROCESSING ───────────────────────────────────────────────────────────

def letterbox(img, new_shape=(640, 640)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(
        img,
        int(round(dh - 0.1)), int(round(dh + 0.1)),
        int(round(dw - 0.1)), int(round(dw + 0.1)),
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return img, r, (dw, dh)


def preprocess_frame(frame, input_size):
    img, ratio, pad = letterbox(frame, input_size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))[np.newaxis]
    return img, ratio, pad


# ─── POSTPROCESSING ───────────────────────────────────────────────────────────

def nms(boxes_xywh, scores, iou_thresh=0.45):
    """OpenCV NMS wrapper."""
    indices = cv2.dnn.NMSBoxes(
        [b.tolist() for b in boxes_xywh],
        scores.tolist(),
        score_threshold=0.0,
        nms_threshold=iou_thresh
    )
    return indices.flatten() if len(indices) > 0 else np.array([], dtype=int)


# ─────────────────────────────────────────────────────────────────────────────
# BUG FIX — YOLOv8 / YOLO11 output format
# ─────────────────────────────────────────────────────────────────────────────
# Old (YOLOv5) format : (1, 5+nc, anchors)  → pred[4] = objectness score
# New (YOLOv8/11) fmt : (1, 4+nc, anchors)  → NO objectness; pred[4:] = class scores
#
# The original code did:
#       obj_conf = float(pred[4])         ← grabbed class-0 score as objectness
#       cls_confs = pred[5:]              ← completely skipped class 0
# That silently zeroed out virtually every detection.
# ─────────────────────────────────────────────────────────────────────────────

def parse_yolo_output(raw_output, ratio, pad, conf_thresh, img_shape):
    """
    Vectorised YOLOv8/YOLO11 detection parser.
    raw_output : list returned by session.run(); first element shape (1, 4+nc, A)
    Returns    : list of [x1, y1, x2, y2, score, cls_id]
    """
    # raw: (1, 4+nc, A)  →  preds: (A, 4+nc)
    preds = raw_output[0].squeeze(0).T          # (A, 4+nc)

    boxes_raw  = preds[:, :4]                   # cx, cy, w, h  (model coords)
    cls_scores = preds[:, 4:]                   # (A, nc)  — NO objectness col

    cls_ids    = np.argmax(cls_scores, axis=1)  # (A,)
    scores     = cls_scores[np.arange(len(cls_ids)), cls_ids]  # (A,)

    mask = scores >= conf_thresh
    if not mask.any():
        return []

    boxes_raw  = boxes_raw[mask]
    scores     = scores[mask]
    cls_ids    = cls_ids[mask]

    # Convert cx,cy,w,h (padded model space) → x1,y1,w,h (original image)
    cx, cy, bw, bh = boxes_raw[:, 0], boxes_raw[:, 1], boxes_raw[:, 2], boxes_raw[:, 3]
    x1 = np.clip((cx - bw / 2 - pad[0]) / ratio, 0, img_shape[1])
    y1 = np.clip((cy - bh / 2 - pad[1]) / ratio, 0, img_shape[0])
    x2 = np.clip((cx + bw / 2 - pad[0]) / ratio, 0, img_shape[1])
    y2 = np.clip((cy + bh / 2 - pad[1]) / ratio, 0, img_shape[0])

    boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)

    keep = nms(boxes_xywh, scores)
    results = []
    for i in keep:
        results.append([x1[i], y1[i], x2[i], y2[i], float(scores[i]), int(cls_ids[i])])
    return results


def parse_pose_output(raw_output, ratio, pad, conf_thresh, img_shape):
    """
    Vectorised YOLOv8-pose parser.
    Output shape: (1, 56, A)   56 = 4 box + 1 conf + 17*3 keypoints
    Returns list of dicts: {bbox: [x1,y1,x2,y2,conf], keypoints: (17,3)}
    """
    preds = raw_output[0].squeeze(0).T          # (A, 56)

    confs = preds[:, 4]
    mask  = confs >= conf_thresh
    if not mask.any():
        return []

    preds = preds[mask]
    confs = confs[mask]

    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = np.clip((cx - bw / 2 - pad[0]) / ratio, 0, img_shape[1])
    y1 = np.clip((cy - bh / 2 - pad[1]) / ratio, 0, img_shape[0])
    x2 = np.clip((cx + bw / 2 - pad[0]) / ratio, 0, img_shape[1])
    y2 = np.clip((cy + bh / 2 - pad[1]) / ratio, 0, img_shape[0])

    kps_raw = preds[:, 5:].reshape(-1, NUM_KEYPOINTS, 3)   # (N, 17, 3)
    kps_xy  = kps_raw[:, :, :2]
    kps_xy[:, :, 0] = (kps_xy[:, :, 0] - pad[0]) / ratio
    kps_xy[:, :, 1] = (kps_xy[:, :, 1] - pad[1]) / ratio
    kps_vis = kps_raw[:, :, 2:3]
    kps_out = np.concatenate([kps_xy, kps_vis], axis=2)    # (N, 17, 3)

    persons = []
    for i in range(len(preds)):
        persons.append({
            "bbox":      [float(x1[i]), float(y1[i]),
                          float(x2[i]), float(y2[i]), float(confs[i])],
            "keypoints": kps_out[i].astype(np.float32)
        })
    return persons


def keypoints_to_feature_vector(kps, frame_w, frame_h):
    """(17, 3) → normalised flat (34,) vector."""
    xy = kps[:, :2].copy()
    xy[:, 0] /= frame_w
    xy[:, 1] /= frame_h
    return xy.flatten()


# ─── MODEL LOADER ────────────────────────────────────────────────────────────

def load_session(path, use_gpu=True):
    if use_gpu:
        # Try each provider tier, fall back automatically if one fails
        for providers in [
            ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            ["CPUExecutionProvider"],
        ]:
            try:
                sess   = ort.InferenceSession(path, providers=providers)
                active = sess.get_providers()[0]
                tag    = ("✓ TRT" if "Tensorrt" in active
                          else "✓ GPU" if "CUDA"     in active
                          else "✗ CPU")
                print(f"  [{tag}]  {path}  →  {active}")
                return sess
            except Exception as e:
                print(f"  ⚠  {providers[0]} failed for {path}: {e} — trying next…")

    # Final fallback
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    print(f"  [✗ CPU]  {path}  →  CPUExecutionProvider")
    return sess

# ─── SIMPLE IoU TRACKER ───────────────────────────────────────────────────────

class SimpleTracker:
    def __init__(self, max_age=30, iou_thresh=0.3):
        self.tracks     = {}
        self.next_id    = 1
        self.max_age    = max_age
        self.iou_thresh = iou_thresh

    def _iou(self, a, b):
        ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        ua    = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / ua if ua > 0 else 0

    def update(self, detections):
        for tid in list(self.tracks):
            self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.max_age:
                del self.tracks[tid]

        matched = set()
        results = []

        for det in detections:
            x1, y1, x2, y2 = det[:4]
            best_iou, best_tid = 0, None

            for tid, tr in self.tracks.items():
                if tid in matched:
                    continue
                iou = self._iou([x1, y1, x2, y2], tr["bbox"])
                if iou > best_iou:
                    best_iou, best_tid = iou, tid

            if best_iou >= self.iou_thresh and best_tid is not None:
                self.tracks[best_tid] = {"bbox": [x1, y1, x2, y2], "age": 0}
                matched.add(best_tid)
                results.append((best_tid, [x1, y1, x2, y2]))
            else:
                self.tracks[self.next_id] = {"bbox": [x1, y1, x2, y2], "age": 0}
                results.append((self.next_id, [x1, y1, x2, y2]))
                self.next_id += 1

        return results


# ─── MAIN PIPELINE ───────────────────────────────────────────────────────────

class VideoAnalyticsPipeline:
    def __init__(self, use_gpu=True):
        print("\n── Loading models ──")
        self.fire_sess  = load_session(FIRE_MODEL_PATH,  use_gpu)
        self.fall_sess  = load_session(FALL_MODEL_PATH,  use_gpu)
        self.crowd_sess = load_session(CROWD_MODEL_PATH, use_gpu)
        self.pose_sess  = load_session(POSE_MODEL_PATH,  use_gpu)

        self.tracker     = SimpleTracker()
        self.seq_buffers = {}

        self.fire_in  = "images"
        self.crowd_in = "images"
        self.pose_in  = "images"
        self.fall_in  = "keypoint_sequence"
        self.fall_out = "fall_confidence"

        self._last_crowd_count = 0   # cache for frame-skip
        self._frame_idx        = 0

        # Print confirmed input/output names for debugging
        self._print_io_shapes()
        print("── Pipeline ready ──\n")

    def _print_io_shapes(self):
        """Quick sanity-print of every model's I/O shapes."""
        for name, sess in [("FIRE",  self.fire_sess),
                           ("CROWD", self.crowd_sess),
                           ("POSE",  self.pose_sess),
                           ("FALL",  self.fall_sess)]:
            ins  = [(i.name, i.shape) for i in sess.get_inputs()]
            outs = [(o.name, o.shape) for o in sess.get_outputs()]
            print(f"  {name:6s}  in={ins}  out={outs}")

    # ── Per-model inference ──────────────────────────────────────────────────

    def run_fire_detection(self, frame):
        inp, ratio, pad = preprocess_frame(frame, FIRE_INPUT_SIZE)
        out = self.fire_sess.run(None, {self.fire_in: inp})
        return parse_yolo_output(out, ratio, pad, FIRE_CONF_THRESH, frame.shape)

    def run_crowd_detection(self, frame):
        inp, ratio, pad = preprocess_frame(frame, CROWD_INPUT_SIZE)
        out  = self.crowd_sess.run(None, {self.crowd_in: inp})
        dets = [d for d in parse_yolo_output(
                    out, ratio, pad, CROWD_CONF_THRESH, frame.shape)
                if int(d[5]) == 0]
        return dets, len(dets)

    def run_pose_estimation(self, frame):
        inp, ratio, pad = preprocess_frame(frame, POSE_INPUT_SIZE)
        out = self.pose_sess.run(None, {self.pose_in: inp})
        return parse_pose_output(out, ratio, pad, POSE_CONF_THRESH, frame.shape)

    def run_fall_detection(self, track_id, keypoints, frame_shape):
        h, w = frame_shape[:2]
        feat = keypoints_to_feature_vector(keypoints, w, h)

        if track_id not in self.seq_buffers:
            self.seq_buffers[track_id] = deque(maxlen=SEQUENCE_LEN)
        self.seq_buffers[track_id].append(feat)

        if len(self.seq_buffers[track_id]) < SEQUENCE_LEN:
            return False, 0.0

        seq = np.array(self.seq_buffers[track_id], dtype=np.float32)[np.newaxis]
        out = self.fall_sess.run([self.fall_out], {self.fall_in: seq})
        fall_prob = float(out[0].squeeze())
        return fall_prob >= FALL_CONF_THRESH, fall_prob

    # ── Drawing ──────────────────────────────────────────────────────────────

    def draw_fire_dets(self, frame, detections):
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det[:4]]
            conf  = det[4]
            cls   = int(det[5])
            label, color = FIRE_LABELS.get(cls, ("UNKNOWN", (200, 200, 200)))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    def draw_persons(self, frame, tracked, fall_states, trespass_ids):
        for tid, bbox in tracked:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            fallen, prob = fall_states.get(tid, (False, 0.0))
            trespass     = tid in trespass_ids

            if fallen:
                color = (0, 0, 255)
                tag   = f"ID:{tid} FALLEN {prob:.0%}"
            elif trespass:
                color = (0, 165, 255)
                tag   = f"ID:{tid} TRESPASS"
            else:
                color = (0, 200, 80)
                tag   = f"ID:{tid}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, tag, (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    def draw_hud(self, frame, crowd_count, alerts, fps):
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (300, 140), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        lines = [
            (f"FPS:      {fps:.1f}",                              (220, 220, 220)),
            (f"CROWD:    {crowd_count} person(s)",                (220, 220, 220)),
            (f"FIRE:     {'DETECTED' if alerts['fire']  else 'clear'}",
             (0, 60, 220)   if alerts['fire']  else (120, 120, 120)),
            (f"SMOKE:    {'DETECTED' if alerts['smoke'] else 'clear'}",
             (160, 160, 160) if alerts['smoke'] else (120, 120, 120)),
            (f"TRESPASS: {'DETECTED' if alerts['trespass'] else 'clear'}",
             (0, 165, 255)  if alerts['trespass'] else (120, 120, 120)),
        ]
        for i, (txt, color) in enumerate(lines):
            cv2.putText(frame, txt, (10, 26 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)

    # ── Main loop ────────────────────────────────────────────────────────────

    def run(self, source=0):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")

        print(f"[Pipeline] Source: {source}   |   Press Q to quit\n")
        prev_t = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Pipeline] Stream ended.")
                break

            self._frame_idx += 1
            now    = time.time()
            fps    = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            # ── 1. Fire / smoke / trespass ───────────────────────────────────
            fire_dets    = self.run_fire_detection(frame)
            fire_classes = {int(d[5]) for d in fire_dets}
            alerts = {
                "fire":     0 in fire_classes,
                "smoke":    2 in fire_classes,
                "trespass": 1 in fire_classes,
            }
            trespass_boxes = [d for d in fire_dets if int(d[5]) == 1]

            # ── 2. Crowd count — run every other frame for speed ─────────────
            if self._frame_idx % 2 == 0:
                _, crowd_count = self.run_crowd_detection(frame)
                self._last_crowd_count = crowd_count
            else:
                crowd_count = self._last_crowd_count

            # ── 3. Pose estimation ───────────────────────────────────────────
            persons = self.run_pose_estimation(frame)

            # ── 4. Track persons ─────────────────────────────────────────────
            person_bboxes = [p["bbox"][:4] + [p["bbox"][4]] for p in persons]
            tracked       = self.tracker.update(person_bboxes)

            # ── 5. Fall detection per tracked person ─────────────────────────
            fall_states = {}
            for (tid, _), person in zip(tracked, persons):
                is_fall, prob = self.run_fall_detection(
                    tid, person["keypoints"], frame.shape)
                fall_states[tid] = (is_fall, prob)

            # ── 6. Match trespass boxes → track IDs via centre point ─────────
            trespass_ids = set()
            for tb in trespass_boxes:
                cx = (tb[0] + tb[2]) / 2
                cy = (tb[1] + tb[3]) / 2
                for tid, bbox in tracked:
                    if bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]:
                        trespass_ids.add(tid)

            # ── 7. Draw ──────────────────────────────────────────────────────
            self.draw_fire_dets(frame, [d for d in fire_dets if int(d[5]) != 1])
            self.draw_persons(frame, tracked, fall_states, trespass_ids)
            self.draw_hud(frame, crowd_count, alerts, fps)

            cv2.imshow("Video Analytics Pipeline", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0,
                        help="0 = webcam, or path to video file")
    parser.add_argument("--no-gpu", action="store_true",
                        help="Force CPU inference")
    args = parser.parse_args()

    source   = 0 if args.source == "0" else str(args.source)
    pipeline = VideoAnalyticsPipeline(use_gpu=not args.no_gpu)
    pipeline.run(source=source)