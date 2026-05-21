# 🚨 Fall Detection — LSTM Pipeline

A real-time human fall detection system that combines **YOLOv8-Pose** (for skeleton keypoint extraction) with an **LSTM neural network** (for fall classification). The pipeline consists of three scripts that must be run in order.

---

## 📁 File Overview

| File | Purpose | Run Order |
|---|---|---|
| `build_lstm_dataset.py` | Extract keypoints from videos → build training dataset | Step 1 |
| `train_lstm.py` | Train (or fine-tune) the LSTM model on that dataset | Step 2 |
| `inference_new.py` | Run real-time fall detection on a live camera or video file | Step 3 |

---

## ⚙️ Shared Hyperparameters (must stay consistent across all 3 files)

These values are used by all three scripts and **must not be changed independently**:

| Parameter | Value | Meaning |
|---|---|---|
| `SEQUENCE_LENGTH` | 30 | Number of consecutive frames fed into the LSTM at once |
| `INPUT_SIZE` | 34 | 17 body keypoints × 2 (x, y coordinates) |
| `FALL_THRESHOLD` | 0.5–0.8 | Sigmoid confidence score above which a fall is declared |

---

## 📄 Script Details

### 1. `build_lstm_dataset.py` — Dataset Builder (Fast Mode)

**What it does:** Scans fall and no-fall video folders, runs YOLOv8-Pose on every frame to extract body keypoints, and assembles them into fixed-length sequences saved as `.npy` files ready for training.

**Key inputs:**
- `FALL_VIDEO_DIR` — folder containing raw fall videos
- `NOFALL_VIDEO_DIR` — folder containing raw no-fall videos
- `FALL_CSV_DIR` / `NOFALL_CSV_DIR` — optional pre-extracted keypoint CSVs (skips re-running YOLO on those)

**Key outputs:**
- `OUTPUT_DIR/X.npy` — shape `(N, 30, 34)` — N sequences, each 30 frames of 34 keypoint values
- `OUTPUT_DIR/y.npy` — shape `(N,)` — binary labels: `1` = fall, `0` = no-fall

**How it works (step by step):**
1. Reads every video frame (skipping every 2nd frame for speed)
2. Runs YOLOv8-Nano-Pose on batches of frames to detect body keypoints
3. For each frame, picks the "best" person — the one most likely falling (if fall video) or most visible (if no-fall video)
4. Normalises keypoint coordinates to `[0, 1]` relative to frame size
5. Slides a 30-frame window (with stride 10) across the keypoint sequence to create training samples
6. Filters windows: fall sequences must have ≥6 fall-like poses; no-fall sequences must have ≤1

**Fast Mode optimisations (vs. original slow version):**

| Setting | Slow | Fast | Speedup |
|---|---|---|---|
| YOLO model | yolov8x-pose | yolov8n-pose | ~6× |
| Image size | 1280 | 640 | ~4× |
| Batch size | 4 | 16 | ~4× |
| Precision | FP32 | FP16 | ~2× |
| Stride | 3 | 10 | fewer sequences |
| Flip augmentation | On | Off | 2× fewer |

> **Total speedup: 4–10 hours → 15–30 minutes**

---

### 2. `train_lstm.py` — LSTM Model Training

**What it does:** Loads the dataset built by Step 1 and trains (or fine-tunes) a 2-layer LSTM to classify fall vs. no-fall sequences. Saves the best model checkpoint.

**Key inputs:**
- `COMBINED_KEYPOINTS_DIR` — the `OUTPUT_DIR` from Step 1 (must contain `X.npy` and `y.npy`)
- `EXISTING_MODEL_PATH` *(optional)* — path to a previously trained `.pth` file for fine-tuning

**Key outputs:**
- `MODEL_SAVE_DIR/lstm_fall_model.pth` — best model checkpoint (saved whenever validation accuracy improves)

**Model architecture:**

```
Input (batch, 30, 34)
    └─► LSTM (2 layers, hidden_size=128, dropout=0.3)
            └─► Last hidden state
                    └─► Dropout(0.3)
                            └─► Linear(128 → 1)
                                    └─► Sigmoid → fall confidence score [0, 1]
```

**Training configuration (Fast Mode):**

| Parameter | Value | Why |
|---|---|---|
| Epochs | 10 | Enough for fine-tuning |
| Batch size | 256 | Fewer steps per epoch |
| Learning rate | 0.0001 | Low = gentle fine-tuning, preserves existing knowledge |
| Early stop patience | 2 | Stops if val accuracy doesn't improve for 2 epochs |
| Optimiser | Adam | Standard |
| Loss | BCELoss | Binary classification |
| LR scheduler | ReduceLROnPlateau | Halves LR if val loss stalls |

**Console output:** After training, prints a full classification report and confusion matrix. The bottom-right of the confusion matrix (falls correctly caught) should be **high**; top-right (false alarms) should be **low**.

**After training:** Export the `.pth` to ONNX and replace `lstm_fall_model.onnx` used by inference.

---

### 3. `inference_new.py` — Live Fall Detection

**What it does:** Opens a video file or camera stream, detects people using YOLOv8-Pose, tracks each person across frames, and runs the trained LSTM on a rolling 30-frame buffer to classify falls in real time.

**Key inputs (edit at the top of the file):**
- `CAMERA_SOURCE` — video file path or `0` for webcam
- `OUTPUT_VIDEO_PATH` — where to save the annotated output video (`None` to disable)

**Required model files (must be in the same directory):**
- `yolov8n-pose.onnx` — pose estimation model
- `lstm_fall_model.onnx` — the trained fall classifier (exported from Step 2)

**How it works (per frame):**
1. YOLOv8-Pose detects all people and returns 17 keypoints each
2. Each detected person is matched to an existing track using centre-of-mass distance
3. New tracks are created for unmatched detections; stale tracks (missed >15 frames) are deleted
4. Each track holds a rolling buffer of the last 30 keypoint vectors
5. Once the buffer is full, it is fed into the LSTM → returns a confidence score in `[0, 1]`
6. If confidence ≥ 0.8, that person is marked as **FALL DETECTED**

**On-screen display:**
- **Green skeleton** = person is normal
- **Red skeleton** = fall detected
- Top bar shows overall fall confidence and a progress bar
- A red border flashes around the entire frame during a fall
- `Warmup X/30` label appears while the buffer is filling up for a new track

**Multi-person tracking parameters:**

| Parameter | Value | Meaning |
|---|---|---|
| `MAX_TRACK_DISTANCE` | 0.25 | Max normalised distance to match a detection to an existing track |
| `MAX_MISSED_FRAMES` | 15 | Frames before a lost track is deleted |
| `MIN_VISIBLE_KEYPOINTS` | 5 | Minimum keypoints needed to count a detection as valid |

---

## 🔄 End-to-End Workflow

```
Raw Videos
    │
    ▼
build_lstm_dataset.py  ──►  X.npy, y.npy  (keypoint sequences)
    │
    ▼
train_lstm.py  ──►  lstm_fall_model.pth  ──►  [export to ONNX]  ──►  lstm_fall_model.onnx
    │
    ▼
inference_new.py  ──►  Real-time fall detection on video/camera
```

---

## 📦 Dependencies

```
torch
torchvision
onnxruntime-gpu   # or onnxruntime for CPU-only
ultralytics       # YOLOv8
opencv-python
numpy
scikit-learn      # for classification report in train_lstm.py
```

---

## 📂 Expected Folder Structure

```
project/
├── build_lstm_dataset.py
├── train_lstm.py
├── inference_new.py
├── yolov8n-pose.onnx           ← required for dataset build + inference
├── lstm_fall_model.onnx        ← generated after training + ONNX export
│
├── datasets/
│   ├── Fall/
│   │   ├── Raw_Video/          ← fall video files (.mp4, .avi, etc.)
│   │   └── Keypoints_CSV/      ← optional pre-extracted CSVs
│   └── No_Fall/
│       ├── Raw_Video/
│       └── Keypoints_CSV/
│
└── outputs/
    ├── X.npy                   ← built by Step 1
    └── y.npy                   ← built by Step 1
```

---

## ⚠️ Important Notes

- All three files use `SEQUENCE_LENGTH = 30` and `INPUT_SIZE = 34`. **Do not change these independently** — they must match.
- The LSTM input name in the ONNX model is `keypoint_sequence` and the output is `fall_confidence`. If you re-export the model, verify these names match what `inference_new.py` expects.
- `train_lstm.py` fine-tunes from an existing checkpoint by default. To train from scratch, either delete or change `EXISTING_MODEL_PATH`.
- GPU is strongly recommended for `build_lstm_dataset.py`. CPU mode automatically reduces batch size to 64.
