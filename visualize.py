import matplotlib.pyplot as plt
import numpy as np
import os


def plot_training_history():
    """Plot training and validation loss"""
    history_path = "checkpoints/training_history.npy"

    if not os.path.exists(history_path):
        print(f"History file not found: {history_path}")
        return

    history = np.load(history_path, allow_pickle=True).item()
    train_losses = history['train_losses']
    val_losses = history['val_losses']

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('3D U-Net Training Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    print("✓ Saved training_history.png")
    plt.show()


def visualize_segmentation(pred_path, y_path, slice_idx=None):
    """Visualize predictions vs ground truth"""
    predictions = np.load(pred_path)
    ground_truth = np.load(y_path)

    # Take first sample if not specified
    if predictions.ndim == 4:
        predictions = predictions[0]
        ground_truth = ground_truth[0]

    # Middle slice if not specified
    if slice_idx is None:
        slice_idx = predictions.shape[0] // 2

    pred_slice = predictions[slice_idx]
    gt_slice = ground_truth[slice_idx]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Prediction
    im1 = axes[0].imshow(pred_slice, cmap='jet')
    axes[0].set_title(f'Prediction (Slice {slice_idx})')
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0])

    # Ground Truth
    im2 = axes[1].imshow(gt_slice, cmap='jet')
    axes[1].set_title(f'Ground Truth (Slice {slice_idx})')
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1])

    plt.tight_layout()
    plt.savefig('segmentation_comparison.png', dpi=150)
    print("✓ Saved segmentation_comparison.png")
    plt.show()


if __name__ == "__main__":
    print("Generating training history plot...")
    plot_training_history()

    print("\nGenerating segmentation visualization...")
    # Uncomment after running inference.py
    # visualize_segmentation("predictions/predictions.npy", "y_train.npy")
