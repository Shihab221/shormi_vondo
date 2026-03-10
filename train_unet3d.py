import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from tqdm import tqdm
import os
from unet3d_simple import UNet3DSimple
from patch_utils import PatchSampler3D


# ========== CONFIGURATION ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Hyperparameters
BATCH_SIZE = 1  # Single patch per batch
PATCH_SIZE = (80, 80, 80)  # Smaller patches for RTX 3050
LEARNING_RATE = 0.001
EPOCHS = 20
VALIDATION_SPLIT = 0.2
CHECKPOINT_DIR = "checkpoints"


# ========== CUSTOM PATCH DATASET ==========
class MemMapPatchDataset(Dataset):
    """Dataset that extracts patches from memory-mapped data on-the-fly"""

    def __init__(self, X_mmap, y_mmap, indices, patch_size=(80, 80, 80), patches_per_volume=8):
        """
        Args:
            X_mmap: Memory-mapped numpy array of shape (N, H, W, D, C)
            y_mmap: Memory-mapped numpy array of shape (N, H, W, D)
            indices: Array of volume indices for this split
            patch_size: Size of patches to extract
            patches_per_volume: Number of patches to generate per volume
        """
        self.X_mmap = X_mmap
        self.y_mmap = y_mmap
        self.indices = indices
        self.patch_size = patch_size
        self.patches_per_volume = patches_per_volume
        self.patcher = PatchSampler3D(patch_size=patch_size)
        self.n_samples = len(indices) * patches_per_volume

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # Get volume index
        volume_idx = self.indices[idx % len(self.indices)]

        # Load single volume from memory-mapped file
        X_vol = self.X_mmap[volume_idx]  # Shape: (H, W, D, C)
        y_vol = self.y_mmap[volume_idx]  # Shape: (H, W, D)

        # Rearrange: (H, W, D, C) -> (C, D, H, W)
        X_vol = np.transpose(X_vol, (3, 2, 0, 1))
        # Rearrange: (H, W, D) -> (D, H, W)
        y_vol = np.transpose(y_vol, (2, 0, 1))

        # Extract patch
        patch_vol, patch_label = self.patcher.extract_patch(
            torch.from_numpy(X_vol).float(),
            torch.from_numpy(y_vol).long()
        )

        return patch_vol, patch_label

# Create checkpoint directory
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ========== LOAD DATA ==========
print("\nLoading data...")
try:
    # Use memory-mapped mode to avoid loading entire dataset into RAM
    X = np.load("X_train.npy", mmap_mode='r')  # Shape: (N, H, W, D, C)
    y = np.load("y_train.npy", mmap_mode='r')  # Shape: (N, H, W, D)
    print(f"Data loaded successfully (memory-mapped)!")
    print(f"X shape: {X.shape}, dtype: {X.dtype}")
    print(f"y shape: {y.shape}, dtype: {y.dtype}")
except FileNotFoundError:
    print("ERROR: X_train.npy or y_train.npy not found!")
    print("Please run dataload.py first.")
    exit(1)

# ========== DATA PREPROCESSING ==========
# Get unique classes from memory-mapped array
unique_classes_np = np.unique(y[:])
out_channels = len(unique_classes_np)
print(f"Output channels (classes): {out_channels}")
print(f"Classes found: {sorted(unique_classes_np.tolist())}")

print(f"\nData info (memory-mapped):")
print(f"X shape: {X.shape} (H, W, D, C)")
print(f"y shape: {y.shape} (H, W, D)")

# ========== TRAIN-VALIDATION SPLIT ==========
n_samples = X.shape[0]
n_train = int(n_samples * (1 - VALIDATION_SPLIT))

# Create index split
indices = np.random.permutation(n_samples)
train_indices = indices[:n_train]
val_indices = indices[n_train:]

print(f"\nTrain volumes: {len(train_indices)}, Validation volumes: {len(val_indices)}")

# ========== CREATE PATCH-BASED DATALOADERS ==========
train_dataset = MemMapPatchDataset(X, y, train_indices, patch_size=PATCH_SIZE, patches_per_volume=8)
val_dataset = MemMapPatchDataset(X, y, val_indices, patch_size=PATCH_SIZE, patches_per_volume=4)

print(f"Training patches per epoch: {len(train_dataset)}")
print(f"Validation patches per epoch: {len(val_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=1, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

# ========== MODEL SETUP ==========
in_channels = X.shape[4]  # Number of modalities (C in H, W, D, C)

# Use simplified U-Net for patch-based training
model = UNet3DSimple(in_channels=in_channels, out_channels=out_channels, base_filters=16).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_params:,}")

# ========== LOSS & OPTIMIZER ==========
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

# ========== TRAINING FUNCTION ==========
def train_epoch(epoch):
    model.train()
    total_loss = 0
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [TRAIN]")

    for X_batch, y_batch in progress_bar:
        X_batch = X_batch.to(DEVICE, non_blocking=True)
        y_batch = y_batch.to(DEVICE, non_blocking=True)

        # Forward pass
        outputs = model(X_batch)

        # Reshape for loss computation
        # outputs: (B, C, D, H, W), y_batch: (B, D, H, W)
        loss = criterion(outputs, y_batch)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(train_loader)
    return avg_loss

# ========== VALIDATION FUNCTION ==========
def validate():
    model.eval()
    total_loss = 0

    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Validation")
        for X_batch, y_batch in progress_bar:
            X_batch = X_batch.to(DEVICE, non_blocking=True)
            y_batch = y_batch.to(DEVICE, non_blocking=True)

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(val_loader)
    return avg_loss

# ========== MAIN TRAINING LOOP ==========
if __name__ == '__main__':
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")

    for epoch in range(EPOCHS):
        # Train
        train_loss = train_epoch(epoch)
        train_losses.append(train_loss)

        # Validate
        val_loss = validate()
        val_losses.append(val_loss)

        print(f"\nEpoch {epoch + 1}/{EPOCHS} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(CHECKPOINT_DIR, f"best_model_epoch{epoch + 1}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, checkpoint_path)
            print(f"[SAVED] Best model: {checkpoint_path}")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch{epoch + 1}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, checkpoint_path)
            print(f"[SAVED] Checkpoint: {checkpoint_path}")

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)

    # Save final model
    final_model_path = os.path.join(CHECKPOINT_DIR, "final_model.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"\n[SAVED] Final model: {final_model_path}")

    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
    }
    np.save(os.path.join(CHECKPOINT_DIR, "training_history.npy"), history)
    print(f"[SAVED] Training history saved")

    print(f"\nBest validation loss: {best_val_loss:.4f}")
