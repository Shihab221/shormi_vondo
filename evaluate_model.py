import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Dataset
import os
from unet3d_simple import UNet3DSimple
from patch_utils import PatchSampler3D
from sklearn.metrics import confusion_matrix, classification_report

# ========== CONFIG ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "checkpoints/best_model_epoch16.pt"
PATCH_SIZE = (80, 80, 80)
BATCH_SIZE = 1
NUM_CLASSES = 4

print(f"Device: {DEVICE}")
print(f"Loading model from: {CHECKPOINT_PATH}")

# ========== LOAD DATA ==========
X = np.load("X_train.npy", mmap_mode='r')
y = np.load("y_train.npy", mmap_mode='r')

n_samples = X.shape[0]
n_train = int(n_samples * 0.8)

indices = np.arange(n_samples)
np.random.shuffle(indices)

train_indices = indices[:n_train]
test_indices = indices[n_train:]

print("\nDataset split:")
print(f"Train: {len(train_indices)}, Test: {len(test_indices)}")
print(f"Data shape: {X.shape}, Labels shape: {y.shape}")

# ========== DATASET ==========
class EvalPatchDataset(Dataset):
    def __init__(self, X_mmap, y_mmap, indices, patch_size):
        self.X_mmap = X_mmap
        self.y_mmap = y_mmap
        self.indices = indices
        self.patcher = PatchSampler3D(patch_size=patch_size)

    def __len__(self):
        return len(self.indices) * 4

    def __getitem__(self, idx):
        volume_idx = self.indices[idx % len(self.indices)]

        X_vol = self.X_mmap[volume_idx]
        y_vol = self.y_mmap[volume_idx]

        # Rearrange axes
        X_vol = np.transpose(X_vol, (3, 2, 0, 1)).copy()
        y_vol = np.transpose(y_vol, (2, 0, 1)).copy()

        patch_vol, patch_label = self.patcher.extract_patch(
            torch.from_numpy(X_vol).float(),
            torch.from_numpy(y_vol).long()
        )

        return patch_vol, patch_label


# ========== LOAD MODEL ==========
model = UNet3DSimple(in_channels=2, out_channels=NUM_CLASSES, base_filters=16).to(DEVICE)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])

model.eval()

print("Model loaded successfully!")
total_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_params:,}")

# ========== METRIC FUNCTIONS ==========
def dice_score(pred, target):
    intersection = (pred * target).sum()
    return (2. * intersection) / (pred.sum() + target.sum() + 1e-6)

def iou_score(pred, target):
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return intersection / (union + 1e-6)

# ========== EVALUATION ==========
print("\n" + "="*60)
print("EVALUATING MODEL ON TEST SET")
print("="*60)

test_dataset = EvalPatchDataset(X, y, test_indices, PATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

all_preds = []
all_targets = []

with torch.no_grad():
    for batch_idx, (X_batch, y_batch) in enumerate(test_loader):

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        outputs = model(X_batch)
        predictions = torch.argmax(outputs, dim=1)

        all_preds.append(predictions.cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())

        if (batch_idx + 1) % 10 == 0:
            print(f"Evaluated {batch_idx + 1}/{len(test_loader)} patches")

all_preds = np.concatenate(all_preds).flatten()
all_targets = np.concatenate(all_targets).flatten()

# ========== PER CLASS METRICS ==========
print("\n" + "="*60)
print("EVALUATION RESULTS")
print("="*60)

class_names = ['Background', 'Class 1', 'Class 2', 'Class 3']

dice_scores = []
iou_scores = []

print("\nPer-Class Metrics:")
print("-"*70)
print(f"{'Class':<15}{'Dice':<15}{'IoU':<15}")
print("-"*70)

for cls in range(NUM_CLASSES):
    pred_cls = (all_preds == cls).astype(np.float32)
    target_cls = (all_targets == cls).astype(np.float32)

    if target_cls.sum() > 0:
        dice = dice_score(pred_cls, target_cls)
        iou = iou_score(pred_cls, target_cls)
        dice_scores.append(dice)
        iou_scores.append(iou)

        print(f"{class_names[cls]:<15}{dice:<15.4f}{iou:<15.4f}")
    else:
        print(f"{class_names[cls]:<15}{'N/A':<15}{'N/A':<15}")

overall_dice = np.mean(dice_scores)
overall_iou = np.mean(iou_scores)
accuracy = (all_preds == all_targets).mean()

print("\nOverall Metrics:")
print("-"*50)
print(f"Macro Dice Score: {overall_dice:.4f}")
print(f"Macro IoU Score:  {overall_iou:.4f}")
print(f"Pixel Accuracy:   {accuracy:.4f}")

# ========== CONFUSION MATRIX ==========
cm = confusion_matrix(all_targets, all_preds, labels=list(range(NUM_CLASSES)))
print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    all_targets,
    all_preds,
    target_names=class_names,
    zero_division=0
))

# ========== SAVE RESULTS ==========
results = {
    "macro_dice": float(overall_dice),
    "macro_iou": float(overall_iou),
    "accuracy": float(accuracy),
    "confusion_matrix": cm.tolist()
}

np.save("evaluation_results.npy", results, allow_pickle=True)

print("\n[SAVED] evaluation_results.npy")
print("\n" + "="*60)
print("EVALUATION COMPLETE")
print("="*60)