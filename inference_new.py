"""
Fall Detection — Live Inference Script (LSTM version)
Uses YOLOv8-pose for keypoints → LSTM for fall classification
"""

import cv2
import numpy as np
import os
import onnxruntime as ort
from ultralytics import YOLO
from collections import deque

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
CAMERA_SOURCE     = r"C:\Datasets\BMW CEO Collapses.mp4"
OUTPUT_VIDEO_PATH = r"C:\Datasets\LSTM\output4.mp4"   # set None to disable

# ─────────────────────────────────────────────
# HYPERPARAMETERS — confirmed from your training code
# ─────────────────────────────────────────────
SEQUENCE_LENGTH       = 30     # must match train_lstm.py
INPUT_SIZE            = 34     # 17 keypoints x 2 (x, y)
MIN_VISIBLE_KEYPOINTS = 5
MAX_TRACK_DISTANCE    = 0.25
MAX_MISSED_FRAMES     = 15
FALL_THRESHOLD        = 0.8    # confirmed: sigmoid > 0.5 = fall

# ─────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────
print("Loading YOLOv8-Pose...")
yolo_model = YOLO("yolov8n-pose.onnx")

print("Loading LSTM fall model...")
lstm_sess    = ort.InferenceSession(
    "lstm_fall_model.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
# Confirmed input/output names from shape inspection
LSTM_INPUT  = "keypoint_sequence"   # shape (1, 30, 34)
LSTM_OUTPUT = "fall_confidence"     # shape (1,)  — sigmoid scalar

print(f"  LSTM running on: {lstm_sess.get_providers()[0]}")
print("Starting inference...\n")

# ─────────────────────────────────────────────
# KEYPOINT HELPERS
# ─────────────────────────────────────────────
def keypoint_visibility(kp):
    return int(np.sum((kp[:, 0] > 0) & (kp[:, 1] > 0)))

def pose_center(kp):
    visible = (kp[:, 0] > 0) & (kp[:, 1] > 0)
    if np.sum(visible) == 0:
        return np.array([0.5, 0.5], dtype=np.float32)
    return kp[visible].mean(axis=0).astype(np.float32)

def extract_people(frame, h, w):
    results = yolo_model(frame, verbose=False)
    people  = []
    if results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return people, results[0]
    for kp_pixels in results[0].keypoints.xy.cpu().numpy():
        if keypoint_visibility(kp_pixels) < MIN_VISIBLE_KEYPOINTS:
            continue
        kp_norm = kp_pixels.copy()
        kp_norm[:, 0] /= w    # normalize x to [0,1]
        kp_norm[:, 1] /= h    # normalize y to [0,1]
        people.append({
            "kp_pixels": kp_pixels,
            "keypoints": kp_norm.flatten(),   # (34,) — matches LSTM input_size
            "center":    pose_center(kp_norm),
        })
    return people, results[0]

# ─────────────────────────────────────────────
# TRACKING
# ─────────────────────────────────────────────
def match_people_to_tracks(people, tracks, next_track_id):
    matched_track_ids = set()
    for person in people:
        best_track_id = None
        best_distance = float("inf")
        for track_id, track in tracks.items():
            if track_id in matched_track_ids:
                continue
            distance = float(np.linalg.norm(person["center"] - track["center"]))
            if distance < best_distance:
                best_distance = distance
                best_track_id = track_id

        if best_track_id is None or best_distance > MAX_TRACK_DISTANCE:
            best_track_id = next_track_id
            next_track_id += 1
            tracks[best_track_id] = {
                "buffer":        deque(maxlen=SEQUENCE_LENGTH),
                "fall_detected": False,
                "confidence":    0.0,
                "center":        person["center"],
                "missed":        0,
            }

        track = tracks[best_track_id]
        track["center"] = person["center"]
        track["missed"] = 0
        person["track_id"] = best_track_id
        matched_track_ids.add(best_track_id)

    for track_id in list(tracks.keys()):
        if track_id not in matched_track_ids:
            tracks[track_id]["missed"] += 1
            if tracks[track_id]["missed"] > MAX_MISSED_FRAMES:
                del tracks[track_id]

    return next_track_id

# ─────────────────────────────────────────────
# LSTM INFERENCE — the key change
# ─────────────────────────────────────────────
def run_lstm(track):
    """
    Feed the track's keypoint buffer into the LSTM.
    Returns (is_fall: bool, confidence: float).

    Buffer must have SEQUENCE_LENGTH frames before we run —
    same warmup logic your training assumed.
    """
    if len(track["buffer"]) < SEQUENCE_LENGTH:
        return False, 0.0   # still warming up — not enough frames yet

    seq = np.array(track["buffer"], dtype=np.float32)  # (30, 34)
    seq = np.expand_dims(seq, axis=0)                   # (1, 30, 34)

    out        = lstm_sess.run([LSTM_OUTPUT], {LSTM_INPUT: seq})
    confidence = float(out[0].squeeze())                # scalar in [0, 1]
    is_fall    = confidence >= FALL_THRESHOLD
    return is_fall, confidence

# ─────────────────────────────────────────────
# DRAWING
# ─────────────────────────────────────────────
SKELETON_PAIRS = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
]

def draw_skeletons(frame, people, tracks):
    for person in people:
        track         = tracks.get(person["track_id"], {})
        fall_detected = track.get("fall_detected", False)
        confidence    = track.get("confidence", 0.0)
        buffer_fill   = len(track.get("buffer", []))
        color         = (0, 0, 255) if fall_detected else (0, 255, 0)

        kp = person["kp_pixels"]
        for p1, p2 in SKELETON_PAIRS:
            x1, y1 = int(kp[p1][0]), int(kp[p1][1])
            x2, y2 = int(kp[p2][0]), int(kp[p2][1])
            if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                cv2.line(frame, (x1, y1), (x2, y2), color, 2)
        for x, y in kp:
            x, y = int(x), int(y)
            if x > 0 and y > 0:
                cv2.circle(frame, (x, y), 4, color, -1)

        visible = (kp[:, 0] > 0) & (kp[:, 1] > 0)
        if np.any(visible):
            x_min = int(kp[visible, 0].min())
            y_min = int(kp[visible, 1].min())

            if buffer_fill < SEQUENCE_LENGTH:
                # Still collecting frames — show warmup progress
                label = f"Warmup {buffer_fill}/{SEQUENCE_LENGTH}"
                label_color = (180, 180, 0)
            else:
                label = f"{'FALL' if fall_detected else 'Normal'} {confidence*100:.0f}%"
                label_color = color

            cv2.putText(frame, label, (x_min, max(20, y_min - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, label_color, 2)
    return frame

def draw_status(frame, confidence, fall_detected):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    if fall_detected:
        status_text  = f"FALL DETECTED  ({confidence*100:.0f}% confidence)"
        status_color = (0, 0, 255)
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 180), 6)
    else:
        status_text  = f"Normal  ({confidence*100:.0f}% fall confidence)"
        status_color = (0, 220, 80)

    cv2.putText(frame, status_text, (12, 34),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, status_color, 2)

    bar_w     = int((w - 24) * confidence)
    bar_color = (0, 0, 255) if confidence > 0.5 else (0, 200, 80)
    cv2.rectangle(frame, (12, 44), (12 + bar_w, 52), bar_color, -1)
    cv2.rectangle(frame, (12, 44), (w - 12, 52), (100, 100, 100), 1)
    cv2.putText(frame, "Press Q to quit", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    return frame

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_SOURCE)
if not cap.isOpened():
    print(f"ERROR: Could not open: {CAMERA_SOURCE}")
    exit()

video_writer = None
if OUTPUT_VIDEO_PATH:
    output_dir = os.path.dirname(OUTPUT_VIDEO_PATH)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc       = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))
    if video_writer.isOpened():
        print(f"Saving output to: {OUTPUT_VIDEO_PATH}")
    else:
        print(f"WARNING: Could not open video writer.")
        video_writer = None

tracks        = {}
next_track_id = 1
print("Running. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video or camera disconnected.")
        break

    h, w = frame.shape[:2]

    # Step 1 — extract keypoints via YOLOv8-pose
    people, _     = extract_people(frame, h, w)
    next_track_id = match_people_to_tracks(people, tracks, next_track_id)

    # Step 2 — per person: push keypoints into buffer, run LSTM
    for person in people:
        track = tracks[person["track_id"]]
        track["buffer"].append(person["keypoints"])          # (34,) vector

        is_fall, conf         = run_lstm(track)              # ← LSTM here
        track["fall_detected"] = is_fall
        track["confidence"]    = conf

    # Step 3 — global status for HUD
    current_confidence = max(
        (t["confidence"] for t in tracks.values()), default=0.0)
    fall_detected = any(t["fall_detected"] for t in tracks.values())

    # Step 4 — draw
    frame = draw_skeletons(frame, people, tracks)
    frame = draw_status(frame, current_confidence, fall_detected)

    if video_writer is not None:
        video_writer.write(frame)

    cv2.imshow("Fall Detection — LSTM", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Quit.")
        break

cap.release()
if video_writer is not None:
    video_writer.release()
cv2.destroyAllWindows()
print("Inference stopped.")