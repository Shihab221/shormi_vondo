import numpy as np
import torch
from sklearn.metrics import confusion_matrix, jaccard_score


def dice_coefficient(y_true, y_pred, class_id=None, smooth=1e-5):
    """
    Calculate Dice Coefficient (F1 score for segmentation)

    Args:
        y_true: Ground truth labels (numpy array or tensor)
        y_pred: Predicted labels (numpy array or tensor)
        class_id: Specific class to calculate Dice for. If None, calculate for all classes
        smooth: Laplace smoothing constant

    Returns:
        Dice score (0-1, higher is better)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()

    if class_id is None:
        # Calculate mean Dice across all classes
        scores = []
        for cls in np.unique(np.concatenate([y_true, y_pred])):
            dice = dice_coefficient(y_true, y_pred, class_id=cls, smooth=smooth)
            scores.append(dice)
        return np.mean(scores)

    # Binary Dice for specific class
    y_true_binary = (y_true == class_id).astype(np.float32)
    y_pred_binary = (y_pred == class_id).astype(np.float32)

    intersection = np.sum(y_true_binary * y_pred_binary)
    union = np.sum(y_true_binary) + np.sum(y_pred_binary)

    dice = (2 * intersection + smooth) / (union + smooth)
    return dice


def iou_score(y_true, y_pred, class_id=None):
    """
    Calculate Intersection over Union (IoU / Jaccard Index)

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_id: Specific class. If None, calculate mean IoU

    Returns:
        IoU score (0-1, higher is better)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()

    # Flatten for sklearn
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()

    if class_id is None:
        # Mean IoU across all classes
        return jaccard_score(y_true_flat, y_pred_flat, average='weighted')
    else:
        # Binary IoU for specific class
        y_true_binary = (y_true_flat == class_id).astype(np.int32)
        y_pred_binary = (y_pred_flat == class_id).astype(np.int32)
        return jaccard_score(y_true_binary, y_pred_binary)


def sensitivity_specificity(y_true, y_pred, class_id=1):
    """
    Calculate Sensitivity (Recall) and Specificity

    Args:
        y_true: Ground truth
        y_pred: Predictions
        class_id: Foreground class (default: 1)

    Returns:
        sensitivity, specificity
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()

    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()

    y_true_binary = (y_true_flat == class_id)
    y_pred_binary = (y_pred_flat == class_id)

    tp = np.sum(y_true_binary & y_pred_binary)
    fn = np.sum(y_true_binary & ~y_pred_binary)
    tn = np.sum(~y_true_binary & ~y_pred_binary)
    fp = np.sum(~y_true_binary & y_pred_binary)

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    return sensitivity, specificity


def evaluate_segmentation(y_true, y_pred):
    """
    Comprehensive evaluation of segmentation results

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels

    Returns:
        Dictionary with various metrics
    """
    results = {
        'dice_overall': dice_coefficient(y_true, y_pred),
        'iou_overall': iou_score(y_true, y_pred),
    }

    # Per-class metrics
    unique_classes = np.unique(np.concatenate([y_true, y_pred]))
    for cls in sorted(unique_classes):
        if cls == 0:  # Background
            continue
        results[f'dice_class{cls}'] = dice_coefficient(y_true, y_pred, class_id=cls)
        results[f'iou_class{cls}'] = iou_score(y_true, y_pred, class_id=cls)
        sens, spec = sensitivity_specificity(y_true, y_pred, class_id=cls)
        results[f'sensitivity_class{cls}'] = sens
        results[f'specificity_class{cls}'] = spec

    return results


def print_evaluation(metrics_dict):
    """Pretty print evaluation metrics"""
    print("\n" + "=" * 60)
    print("SEGMENTATION EVALUATION METRICS")
    print("=" * 60)
    for key, value in metrics_dict.items():
        print(f"{key:.<40} {value:.4f}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # Example usage
    from inference import load_model, predict
    import os

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = "checkpoints"

    # Find best model
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.startswith("best_model")]
    if not checkpoint_files:
        print("No best model found. Run training first.")
        exit(1)

    best_model_path = os.path.join(checkpoint_dir, checkpoint_files[0])
    print(f"Loading model: {best_model_path}")

    # Load data
    X_full = np.load("X_train.npy")
    y_full = np.load("y_train.npy")

    # Convert to PyTorch format
    X_full_pt = torch.from_numpy(X_full).float()
    X_full_pt = X_full_pt.permute(0, 4, 3, 1, 2)

    # Validation split
    n_samples = len(X_full)
    n_train = int(n_samples * 0.8)
    X_val = X_full_pt[n_train:].numpy()

    # Load model and predict
    model = load_model(best_model_path, device=DEVICE)
    predictions = predict(model, X_val, device=DEVICE)

    # Evaluate on first 5 samples
    for i in range(min(5, len(predictions))):
        print(f"\nSample {i + 1}:")
        metrics = evaluate_segmentation(y_full[n_train + i], predictions[i])
        print_evaluation(metrics)
