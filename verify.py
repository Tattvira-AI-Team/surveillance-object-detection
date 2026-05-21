import onnxruntime as ort
import numpy as np

models = {
    "fire":  "models/best4.onnx",
    "crowd": "models/yolo11n.onnx",
    "pose":  "models/yolov8n-pose.onnx",
    "fall":  "models/lstm_fall_model.onnx",
}

dummy_frame  = np.zeros((1, 3, 640, 640), dtype=np.float32)
dummy_seq    = np.zeros((1, 30, 34),      dtype=np.float32)  # fall model input

for name, path in models.items():
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp  = sess.get_inputs()[0].name
    feed = dummy_seq if name == "fall" else dummy_frame
    out  = sess.run(None, {inp: feed})
    print(f"[OK] {name:6s}  input={feed.shape}  output={out[0].shape}")