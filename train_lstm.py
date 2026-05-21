"""
LSTM Training Script — FAST MODE (meeting-ready)
Cuts training time by:
  - EPOCHS 15 → 5
  - BATCH_SIZE 128 → 256
  - LEARNING_RATE lowered to 0.0001 (fine-tuning from existing weights)
  - EARLY_STOP_PATIENCE 4 → 2
"""

import numpy as np
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import classification_report, confusion_matrix

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
COMBINED_KEYPOINTS_DIR = r"C:\Datasets\LSTM\outputs_fast"  # ← new fast dataset
MODEL_SAVE_DIR         = r"C:\falldetect\new_model"
EXISTING_MODEL_PATH    = r"C:\falldetect\model\lstm_fall_model.pth"  # fine-tune from this

# Hyperparameters — must match existing model exactly
SEQUENCE_LENGTH     = 30
INPUT_SIZE          = 34
HIDDEN_SIZE         = 128
NUM_LAYERS          = 2
DROPOUT             = 0.3
FALL_THRESHOLD      = 0.5

# Fast training settings
BATCH_SIZE          = 256   # was 128 → larger batches = fewer steps per epoch
EPOCHS              = 10     # was 15 → just enough to fine-tune
LEARNING_RATE       = 0.0001  # 10x lower → gentle fine-tuning, preserves old knowledge
TRAIN_SPLIT         = 0.8
EARLY_STOP_PATIENCE = 2     # was 4 → stop faster if not improving

# ─────────────────────────────────────────────
# DETECT GPU
# ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = True
else:
    print("WARNING: No GPU. Training will be slow.")
    BATCH_SIZE = 64

# ─────────────────────────────────────────────
# LOAD DATASET
# ─────────────────────────────────────────────
print("\nLoading dataset...")
x_path = os.path.join(COMBINED_KEYPOINTS_DIR, "X.npy")
y_path = os.path.join(COMBINED_KEYPOINTS_DIR, "y.npy")

if not os.path.exists(x_path) or not os.path.exists(y_path):
    print(f"ERROR: Could not find X.npy or y.npy in {COMBINED_KEYPOINTS_DIR}")
    exit()

X = np.load(x_path)
y = np.load(y_path)

num_fall   = int(y.sum())
num_nofall = int((y == 0).sum())
ratio      = num_fall / max(num_nofall, 1)

print(f"  Total     : {X.shape[0]} sequences")
print(f"  Fall      : {num_fall}")
print(f"  No-fall   : {num_nofall}")
print(f"  Ratio     : {ratio:.2f}  {'✓' if 0.5 <= ratio <= 2.0 else '⚠ imbalanced'}")

pos_weight = torch.tensor([num_nofall / max(num_fall, 1)], dtype=torch.float32).to(device)

# ─────────────────────────────────────────────
# TENSORS + SPLIT
# ─────────────────────────────────────────────
X_tensor   = torch.tensor(X, dtype=torch.float32)
y_tensor   = torch.tensor(y, dtype=torch.float32)
dataset    = TensorDataset(X_tensor, y_tensor)
train_size = int(TRAIN_SPLIT * len(dataset))
val_size   = len(dataset) - train_size

train_set, val_set = random_split(
    dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

pin_memory   = device.type == "cuda"
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,  pin_memory=pin_memory)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin_memory)

print(f"\n  Train: {train_size}  |  Val: {val_size}  |  Batch: {BATCH_SIZE}")

# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
class FallDetectorLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        h0  = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0  = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out = self.dropout(out)
        out = self.fc(out)
        out = self.sigmoid(out)
        return out.squeeze(1)

model = FallDetectorLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(device)

# ── Load existing weights — fine-tune, don't retrain from scratch ──
if os.path.exists(EXISTING_MODEL_PATH):
    checkpoint = torch.load(EXISTING_MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"\n✓ Loaded existing weights from: {EXISTING_MODEL_PATH}")
    print("  Fine-tuning with new ADL data at LR=0.0001")
else:
    print(f"\n⚠ No existing model found at {EXISTING_MODEL_PATH} — training from scratch.")

print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ─────────────────────────────────────────────
# LOSS + OPTIMIZER
# ─────────────────────────────────────────────
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=1, verbose=True)

# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
model_path = os.path.join(MODEL_SAVE_DIR, "lstm_fall_model.pth")

best_val_acc             = 0.0
epochs_without_improvement = 0

print(f"\n{'='*60}")
print(f"Fine-tuning for up to {EPOCHS} epochs (early stop at {EARLY_STOP_PATIENCE})...")
print(f"{'='*60}\n")

for epoch in range(EPOCHS):

    # Training
    model.train()
    train_loss, train_correct, train_total = 0.0, 0, 0
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        preds = model(X_batch)
        loss  = criterion(preds, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss    += loss.item()
        train_correct += ((preds > 0.5).float() == y_batch).sum().item()
        train_total   += y_batch.size(0)

    avg_train_loss = train_loss / len(train_loader)
    train_acc      = train_correct / train_total

    # Validation
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            preds   = model(X_batch)
            loss    = criterion(preds, y_batch)
            val_loss    += loss.item()
            val_correct += ((preds > 0.5).float() == y_batch).sum().item()
            val_total   += y_batch.size(0)

    avg_val_loss = val_loss / len(val_loader)
    val_acc      = val_correct / val_total
    scheduler.step(avg_val_loss)

    if val_acc > best_val_acc:
        best_val_acc               = val_acc
        epochs_without_improvement = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'val_loss': avg_val_loss,
            'config': {
                'input_size': INPUT_SIZE, 'hidden_size': HIDDEN_SIZE,
                'num_layers': NUM_LAYERS, 'dropout': DROPOUT,
                'sequence_length': SEQUENCE_LENGTH,
                'fall_threshold': FALL_THRESHOLD, 'batch_size': BATCH_SIZE
            }
        }, model_path)
        saved_marker = "  ← BEST SAVED"
    else:
        epochs_without_improvement += 1
        saved_marker = ""

    print(f"Epoch [{epoch+1}/{EPOCHS}]  "
          f"Train Loss: {avg_train_loss:.4f}  Acc: {train_acc*100:.1f}%  |  "
          f"Val Loss: {avg_val_loss:.4f}  Acc: {val_acc*100:.1f}%"
          f"{saved_marker}")

    if epochs_without_improvement >= EARLY_STOP_PATIENCE:
        print(f"\nEarly stop — no improvement for {EARLY_STOP_PATIENCE} epochs.")
        break

# ─────────────────────────────────────────────
# FINAL REPORT
# ─────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Best val accuracy: {best_val_acc*100:.1f}%")
print(f"Model saved to   : {model_path}")
print(f"{'='*60}\n")

checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for X_batch, y_batch in val_loader:
        preds = (model(X_batch.to(device)) > 0.5).float().cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y_batch.numpy())

print("Classification report:")
print(classification_report(all_labels, all_preds,
                             target_names=["No Fall", "Fall"], digits=3))
cm = confusion_matrix(all_labels, all_preds)
print("Confusion matrix:")
print("                Predicted No-Fall  Predicted Fall")
print(f"Actual No-Fall       {cm[0][0]:>6}             {cm[0][1]:>6}")
print(f"Actual Fall          {cm[1][0]:>6}             {cm[1][1]:>6}")
print("\nBot-right = falls correctly caught ← want HIGH")
print("Top-right = false alarms           ← want LOW")
print("\n✅ Done. Export to ONNX and replace lstm_fall_model.onnx.")