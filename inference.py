import torch
import numpy as np
from unet3d_model import UNet3D
import os


def load_model(checkpoint_path, in_channels=2, out_channels=4, device="cuda"):
    """Load trained model from checkpoint"""
    model = UNet3D(in_channels=in_channels, out_channels=out_channels, features=32)

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle both full checkpoint and state_dict only
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()
    return model


def predict(model, X, device="cuda", batch_size=1):
    """
    Make predictions on medical images

    Args:
        model: UNet3D model
        X: Input array (N, C, D, H, W) in PyTorch format
        device: torch device
        batch_size: Inference batch size

    Returns:
        predictions: (N, D, H, W) array with class predictions
    """
    predictions = []
    X = torch.from_numpy(X).float()

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = X[i:i+batch_size].to(device)
            output = model(batch)
            pred = torch.argmax(output, dim=1)  # (B, D, H, W)
            predictions.append(pred.cpu().numpy())

    return np.concatenate(predictions, axis=0)


def main():
    # Configuration
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CHECKPOINT_PATH = "checkpoints/best_model_epoch50.pt"  # Update with your best model

    # Load model
    print(f"Loading model from {CHECKPOINT_PATH}...")
    model = load_model(CHECKPOINT_PATH, device=DEVICE)
    print("✓ Model loaded successfully!")

    # Load validation data
    print("\nLoading validation data...")
    X_full = np.load("X_train.npy")  # Shape: (N, H, W, D, C)
    y_full = np.load("y_train.npy")  # Shape: (N, H, W, D)

    # Convert to PyTorch format
    X_full = torch.from_numpy(X_full).float()
    X_full = X_full.permute(0, 4, 3, 1, 2)  # (N, C, D, H, W)

    # Take subset for inference (first 5 samples)
    X_test = X_full[:5].numpy()
    y_test = y_full[:5]

    print(f"Inference on {len(X_test)} samples...")
    predictions = predict(model, X_test, device=DEVICE, batch_size=1)

    print(f"\nPrediction shape: {predictions.shape}")
    print(f"Ground truth shape: {y_test.shape}")
    print(f"\nPredicted classes: {np.unique(predictions)}")
    print(f"Ground truth classes: {np.unique(y_test)}")

    # Save predictions
    output_dir = "predictions"
    os.makedirs(output_dir, exist_ok=True)

    np.save(os.path.join(output_dir, "predictions.npy"), predictions)
    print(f"\n✓ Predictions saved to {output_dir}/predictions.npy")


if __name__ == "__main__":
    main()
