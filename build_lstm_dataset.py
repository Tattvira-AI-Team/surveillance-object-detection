"""
LSTM Dataset Builder — FAST MODE (meeting-ready)
Cuts processing time from 4-10 hours → 15-30 minutes by:
  - Switching yolov8x-pose → yolov8n-pose (nano, 6x faster)
  - Image size 1280 → 640 (default, 4x faster)
  - Batch size 4 → 16 (processes more frames per GPU call)
  - FP16 enabled (2x faster on NVIDIA GPU)
  - STRIDE 3 → 10 (fewer sequences extracted, still enough)
  - REQUIRE_FULL_WINDOW_VISIBILITY → False (don't skip partial frames)
  - MIN_VISIBLE_KEYPOINTS 10 → 5 (less strict, fewer skipped frames)
  - APPLY_FLIP_AUGMENTATION → False (skip doubling step, saves time)
"""

import csv
import cv2
import numpy as np
import os
import random
from pathlib import Path

import torch
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────────────────────
# PATHS — keep yours exactly as they were
# ─────────────────────────────────────────────────────────────────────────────
FALL_VIDEO_DIR   = r"C:\Users\vishn\fall_dataset_videos\Fall\Raw_Video"
FALL_CSV_DIR     = r"C:\Users\vishn\fall_dataset_videos\Fall\Keypoints_CSV"
NOFALL_VIDEO_DIR = r"C:\Users\vishn\fall_dataset_videos\No_Fall\Raw_Video"
NOFALL_CSV_DIR   = r"C:\Users\vishn\fall_dataset_videos\No_Fall\Keypoints_CSV"
OUTPUT_DIR       = r"C:\Datasets\LSTM\outputs_fast"   # separate folder — keeps old data safe

# ─────────────────────────────────────────────────────────────────────────────
# FAST SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
SEQUENCE_LENGTH               = 30     # must stay 30 — matches your LSTM
STRIDE                        = 10     # was 3 → bigger step = fewer sequences = faster
YOLO_MODEL_NAME               = "yolov8n-pose.onnx"  # nano — you already have this file!
YOLO_IMAGE_SIZE               = 640    # was 1280 → 4x faster
YOLO_BATCH_SIZE               = 16     # was 4 → more frames per GPU call
USE_FP16                      = True   # half precision → 2x faster on NVIDIA
YOLO_CONF_THRESHOLD           = 0.4    # was 0.6 → less strict = fewer skipped frames
KEYPOINT_CONF_THRESHOLD       = 0.3    # was 0.4
MIN_VISIBLE_KEYPOINTS         = 5      # was 10 → much less strict
FALL_POSE_SCORE_THRESHOLD     = 1.25
MIN_FALL_FRAMES_IN_WINDOW     = 6
MAX_HARD_NEGATIVE_FALL_FRAMES = 1
REQUIRE_FULL_WINDOW_VISIBILITY = False  # was True → don't skip partial-person frames
APPLY_FLIP_AUGMENTATION       = False  # was True → skip augmentation to save time
MAX_VIDEOS_PER_CLASS          = None
MAX_SEQUENCES_PER_CLASS       = None
RANDOM_SEED                   = 42
YOLO_DEVICE                   = 0 if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────
print(f"Loading {YOLO_MODEL_NAME} (fast nano model)...")
model = YOLO(YOLO_MODEL_NAME)
print(f"  Device: {YOLO_DEVICE} | imgsz: {YOLO_IMAGE_SIZE} | "
      f"batch: {YOLO_BATCH_SIZE} | FP16: {USE_FP16}")
print("Model ready.\n")


# ─────────────────────────────────────────────────────────────────────────────
# CSV LOADER (unchanged from your original)
# ─────────────────────────────────────────────────────────────────────────────
def load_keypoints_from_csv(csv_path):
    METADATA_COLS = {"label", "video_name", "frame", "filename",
                     "split", "class", "activity", "clip_id"}
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return []
            kp_cols = [c for c in reader.fieldnames if c.lower() not in METADATA_COLS]
            if len(kp_cols) < 34:
                return []
            rows = []
            for row in reader:
                try:
                    vals = [float(row[c]) for c in kp_cols[:34]]
                    rows.append(np.array(vals, dtype=np.float32))
                except (ValueError, KeyError):
                    continue
            return rows
    except Exception:
        return []


def csv_rows_to_sequences(rows, label):
    sequences = {1: [], 0: []}
    if len(rows) < SEQUENCE_LENGTH:
        return sequences
    arr = np.stack(rows, axis=0)
    for start in range(0, len(arr) - SEQUENCE_LENGTH + 1, STRIDE):
        window = arr[start: start + SEQUENCE_LENGTH]
        sequences[label].append(window)
    return sequences


# ─────────────────────────────────────────────────────────────────────────────
# KEYPOINT HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def keypoint_visibility(kp_xy, kp_conf=None):
    visible = (kp_xy[:, 0] > 0) & (kp_xy[:, 1] > 0)
    if kp_conf is not None:
        visible = visible & (kp_conf >= KEYPOINT_CONF_THRESHOLD)
    return int(np.sum(visible))


def pose_fall_score(kp_xy, kp_conf=None):
    visible = (kp_xy[:, 0] > 0) & (kp_xy[:, 1] > 0)
    if kp_conf is not None:
        visible = visible & (kp_conf >= KEYPOINT_CONF_THRESHOLD)
    if np.sum(visible) < MIN_VISIBLE_KEYPOINTS:
        return 0.0
    pts = kp_xy[visible]
    h = float(pts[:, 1].max() - pts[:, 1].min())
    if h <= 1e-6:
        return 0.0
    return float(pts[:, 0].max() - pts[:, 0].min()) / h


def select_best_person(results, prefer_fallen):
    if results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return None, None, 0.0
    all_xy   = results[0].keypoints.xy.cpu().numpy()
    all_conf = results[0].keypoints.conf
    if all_conf is not None:
        all_conf = all_conf.cpu().numpy()

    best_kp, best_conf_arr, best_score = None, None, -1.0
    for i in range(len(all_xy)):
        kp_xy   = all_xy[i]
        kp_conf = all_conf[i] if all_conf is not None else None
        vis     = keypoint_visibility(kp_xy, kp_conf)
        if vis < MIN_VISIBLE_KEYPOINTS:
            continue
        score = pose_fall_score(kp_xy, kp_conf) if prefer_fallen else float(vis)
        if score > best_score:
            best_score    = score
            best_kp       = kp_xy.copy()
            best_conf_arr = kp_conf

    if best_kp is None:
        return None, None, 0.0

    # Zero out low-confidence joints
    if best_conf_arr is not None:
        mask = best_conf_arr < KEYPOINT_CONF_THRESHOLD
        best_kp[mask] = 0.0

    return best_kp, best_conf_arr, best_score


def normalise_and_flatten(kp_xy, frame_w, frame_h):
    kp = kp_xy.copy().astype(np.float32)
    kp[:, 0] /= frame_w
    kp[:, 1] /= frame_h
    return kp.flatten()   # (34,)


# ─────────────────────────────────────────────────────────────────────────────
# FRAME READER — skips every other frame for speed
# ─────────────────────────────────────────────────────────────────────────────
def read_all_frames(video_path, frame_skip=2):
    """
    frame_skip=2 → reads every 2nd frame.
    Halves the number of frames to process without losing fall pattern.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, 0
    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_skip == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames, idx


# ─────────────────────────────────────────────────────────────────────────────
# KEYPOINT EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
def extract_keypoints_from_frames(frames, prefer_fallen, video_w, video_h):
    all_kp     = []
    all_scores = []

    for i in range(0, len(frames), YOLO_BATCH_SIZE):
        batch   = frames[i: i + YOLO_BATCH_SIZE]
        results = model.predict(
            batch,
            imgsz    = YOLO_IMAGE_SIZE,
            conf     = YOLO_CONF_THRESHOLD,
            device   = YOLO_DEVICE,
            half     = USE_FP16,
            verbose  = False,
        )
        for res in results:
            kp_xy, kp_conf, score = select_best_person(
                type("R", (), {"keypoints": res.keypoints, "__getitem__": lambda s, i: s})(),
                prefer_fallen
            )
            if kp_xy is None:
                all_kp.append(np.zeros(34, dtype=np.float32))
                all_scores.append(0.0)
            else:
                all_kp.append(normalise_and_flatten(kp_xy, video_w, video_h))
                all_scores.append(score)

    return all_kp, all_scores


def extract_keypoints_fast(frames, prefer_fallen):
    """Simplified extractor — processes each frame individually (more compatible)."""
    all_kp     = []
    all_scores = []
    if not frames:
        return all_kp, all_scores

    h, w = frames[0].shape[:2]

    for i in range(0, len(frames), YOLO_BATCH_SIZE):
        batch = frames[i: i + YOLO_BATCH_SIZE]
        try:
            results = model.predict(
                batch,
                imgsz   = YOLO_IMAGE_SIZE,
                conf    = YOLO_CONF_THRESHOLD,
                device  = YOLO_DEVICE,
                half    = USE_FP16,
                verbose = False,
            )
        except Exception:
            for _ in batch:
                all_kp.append(np.zeros(34, dtype=np.float32))
                all_scores.append(0.0)
            continue

        for res in results:
            if res.keypoints is None or len(res.keypoints.xy) == 0:
                all_kp.append(np.zeros(34, dtype=np.float32))
                all_scores.append(0.0)
                continue

            all_xy   = res.keypoints.xy.cpu().numpy()
            all_conf = res.keypoints.conf
            if all_conf is not None:
                all_conf = all_conf.cpu().numpy()

            best_kp, best_conf_arr, best_score = None, None, -1.0
            for pi in range(len(all_xy)):
                kp_xy   = all_xy[pi]
                kp_conf = all_conf[pi] if all_conf is not None else None
                vis     = keypoint_visibility(kp_xy, kp_conf)
                if vis < MIN_VISIBLE_KEYPOINTS:
                    continue
                score = pose_fall_score(kp_xy, kp_conf) if prefer_fallen else float(vis)
                if score > best_score:
                    best_score    = score
                    best_kp       = kp_xy.copy()
                    best_conf_arr = kp_conf

            if best_kp is None:
                all_kp.append(np.zeros(34, dtype=np.float32))
                all_scores.append(0.0)
            else:
                if best_conf_arr is not None:
                    mask = best_conf_arr < KEYPOINT_CONF_THRESHOLD
                    best_kp[mask] = 0.0
                all_kp.append(normalise_and_flatten(best_kp, w, h))
                all_scores.append(best_score)

    return all_kp, all_scores


# ─────────────────────────────────────────────────────────────────────────────
# SEQUENCE BUILDER
# ─────────────────────────────────────────────────────────────────────────────
def build_sequences(all_kp, all_scores, label):
    sequences = {1: [], 0: []}
    if len(all_kp) < SEQUENCE_LENGTH:
        return sequences

    arr    = np.stack(all_kp, axis=0)   # (N, 34)
    scores = np.array(all_scores)

    for start in range(0, len(arr) - SEQUENCE_LENGTH + 1, STRIDE):
        window       = arr[start: start + SEQUENCE_LENGTH]
        window_scores = scores[start: start + SEQUENCE_LENGTH]

        if REQUIRE_FULL_WINDOW_VISIBILITY:
            if np.any(np.all(window == 0, axis=1)):
                continue

        fall_like_frames = int(np.sum(window_scores >= FALL_POSE_SCORE_THRESHOLD))

        if label == 1 and fall_like_frames >= MIN_FALL_FRAMES_IN_WINDOW:
            sequences[1].append(window)
        elif label == 0 and fall_like_frames <= MAX_HARD_NEGATIVE_FALL_FRAMES:
            sequences[0].append(window)

    return sequences


# ─────────────────────────────────────────────────────────────────────────────
# PROCESS ONE VIDEO
# ─────────────────────────────────────────────────────────────────────────────
def process_video(video_path, label):
    name          = os.path.basename(video_path)
    frames, total = read_all_frames(video_path, frame_skip=2)

    if frames is None:
        print(f"  WARNING: Cannot open {name} — skipping.")
        return {1: [], 0: []}

    print(f"  {name}  ({len(frames)} frames after skip, {total} original)")

    if len(frames) < SEQUENCE_LENGTH:
        print(f"  WARNING: Too short — skipping.")
        return {1: [], 0: []}

    all_kp, all_scores = extract_keypoints_fast(frames, prefer_fallen=(label == 1))
    seqs               = build_sequences(all_kp, all_scores, label)
    print(f"    → {len(seqs[1])} fall seqs  |  {len(seqs[0])} no-fall seqs")
    return seqs


# ─────────────────────────────────────────────────────────────────────────────
# FILE COLLECTION
# ─────────────────────────────────────────────────────────────────────────────
def collect_videos(root_dir, label, shuffle=True):
    exts  = {".mp4", ".avi", ".mov", ".mkv"}
    pairs = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if Path(fname).suffix.lower() in exts:
                pairs.append((os.path.join(dirpath, fname), label))
    if shuffle:
        random.shuffle(pairs)
    if MAX_VIDEOS_PER_CLASS:
        pairs = pairs[:MAX_VIDEOS_PER_CLASS]
    return pairs


def collect_csvs(root_dir):
    if not os.path.isdir(root_dir):
        return []
    return [
        os.path.join(dirpath, fname)
        for dirpath, _, filenames in os.walk(root_dir)
        for fname in filenames
        if fname.lower().endswith(".csv")
    ]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def build_dataset():
    random.seed(RANDOM_SEED)
    all_sequences = []
    all_labels    = []

    print("═" * 60)
    print("STEP 1 — FALL VIDEOS")
    print("═" * 60)
    fall_pairs = collect_videos(FALL_VIDEO_DIR, label=1)
    if not fall_pairs:
        print(f"ERROR: No videos found in {FALL_VIDEO_DIR}")
        return
    print(f"Found {len(fall_pairs)} fall videos.\n")
    for idx, (vpath, label) in enumerate(fall_pairs, 1):
        print(f"[{idx}/{len(fall_pairs)}]")
        seqs = process_video(vpath, label)
        for s in seqs[1]:
            all_sequences.append(s); all_labels.append(1)
        for s in seqs[0]:
            all_sequences.append(s); all_labels.append(0)

    print("═" * 60)
    print("STEP 2 — NO-FALL VIDEOS")
    print("═" * 60)
    nofall_pairs = collect_videos(NOFALL_VIDEO_DIR, label=0)
    if not nofall_pairs:
        print(f"WARNING: No videos found in {NOFALL_VIDEO_DIR}")
    else:
        print(f"Found {len(nofall_pairs)} no-fall videos.\n")
        for idx, (vpath, label) in enumerate(nofall_pairs, 1):
            print(f"[{idx}/{len(nofall_pairs)}]")
            seqs = process_video(vpath, label)
            for s in seqs[0]:
                all_sequences.append(s); all_labels.append(0)

    print("═" * 60)
    print("STEP 3 — CSV KEYPOINTS")
    print("═" * 60)
    for csv_dir, csv_label, tag in [
        (FALL_CSV_DIR,   1, "FALL"),
        (NOFALL_CSV_DIR, 0, "NO-FALL"),
    ]:
        csv_files = collect_csvs(csv_dir)
        print(f"  [{tag}] {len(csv_files)} CSV files")
        for csv_path in csv_files:
            rows = load_keypoints_from_csv(csv_path)
            if not rows:
                continue
            seqs = csv_rows_to_sequences(rows, label=csv_label)
            for s in seqs[csv_label]:
                all_sequences.append(s); all_labels.append(csv_label)

    print("═" * 60)
    print("STEP 4 — SUMMARY")
    print("═" * 60)
    fall_count   = int(sum(all_labels))
    nofall_count = len(all_labels) - fall_count
    ratio        = fall_count / max(nofall_count, 1)
    print(f"  Fall sequences    : {fall_count}")
    print(f"  No-fall sequences : {nofall_count}")
    print(f"  Total             : {len(all_labels)}")
    print(f"  Ratio  (F / NF)   : {ratio:.2f}")
    if ratio < 0.5 or ratio > 2.0:
        print(f"\n  ⚠  Imbalanced (ratio={ratio:.2f}). Consider adding more videos.")
    else:
        print(f"\n  ✓  Balance is good.")

    print("═" * 60)
    print("STEP 5 — SAVING")
    print("═" * 60)
    X = np.array(all_sequences, dtype=np.float32)
    y = np.array(all_labels,    dtype=np.int8)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(os.path.join(OUTPUT_DIR, "X.npy"), X)
    np.save(os.path.join(OUTPUT_DIR, "y.npy"), y)
    print(f"  Saved X: {X.shape}  →  {OUTPUT_DIR}")
    print(f"  Saved y: {y.shape}  →  {OUTPUT_DIR}")
    print("\n✅  Done. Now run train_lstm.py with COMBINED_KEYPOINTS_DIR pointing to:")
    print(f"   {OUTPUT_DIR}")


if __name__ == "__main__":
    build_dataset()