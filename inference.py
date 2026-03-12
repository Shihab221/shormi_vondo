import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
from unet3d_simple import UNet3DSimple

# ========== CONFIGURATION ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "checkpoints/best_model_epoch16.pt"
PATCH_SIZE = (80, 80, 80)
STRIDE = (40, 40, 40)  # Overlap thakle prediction smooth hoy

# ========== SLIDING WINDOW INFERENCE ==========
def sliding_window_inference(model, volume, patch_size, stride, num_classes):
    """
    volume shape: (C, D, H, W)
    """
    c, d, h, w = volume.shape
    
    # Empty tensors to store predictions and weight counts
    # Weight count dorkar hoy karon overlap area te average nite hoy
    full_pred = torch.zeros((num_classes, d, h, w)).to(DEVICE)
    count_map = torch.zeros((1, d, h, w)).to(DEVICE)

    # Z-score Normalization
    volume = (volume - volume.mean()) / (volume.std() + 1e-8)
    volume_tensor = torch.from_numpy(volume).float().unsqueeze(0).to(DEVICE) # (1, C, D, H, W)

    # Sliding loops
    for z in range(0, d - patch_size[0] + 1, stride[0]):
        for y in range(0, h - patch_size[1] + 1, stride[1]):
            for x in range(0, w - patch_size[2] + 1, stride[2]):
                
                # Extract patch
                patch = volume_tensor[:, :, z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]]
                
                with torch.no_grad():
                    output = model(patch) # Output: (1, num_classes, 80, 80, 80)
                    # Softmax apply kora bhalo probability average korar jonno
                    output = F.softmax(output, dim=1)
                
                # Accumulate
                full_pred[:, z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += output[0]
                count_map[:, z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += 1

    # Average and get final class
    final_output = full_pred / (count_map + 1e-8)
    return torch.argmax(final_output, dim=0).cpu().numpy()

# ========== VISUALIZATION ==========
def overlay_visualization(mri_vol, gt_vol, pred_vol, save_path):
    # Sob cheye beshi tumor area thaka slice khuje ber kora
    # Sudhu middle slice nile tumor bad pore jete pare
    slice_idx = np.argmax(np.sum(gt_vol, axis=(0, 1))) 
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    mri_slice = mri_vol[:, :, slice_idx, 0] # Flair/T1 channel
    gt_slice = gt_vol[:, :, slice_idx]
    pred_slice = pred_vol[slice_idx, :, :] # Pred is (D, H, W)

    # MRI
    axes[0].imshow(mri_slice, cmap='gray')
    axes[0].set_title(f"Original MRI (Slice {slice_idx})")
    axes[0].axis("off")

    # GT Overlay
    axes[1].imshow(mri_slice, cmap='gray')
    masked_gt = np.ma.masked_where(gt_slice == 0, gt_slice)
    axes[1].imshow(masked_gt, cmap='jet', alpha=0.7)
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis("off")

    # Prediction Overlay
    axes[2].imshow(mri_slice, cmap='gray')
    masked_pred = np.ma.masked_where(pred_slice == 0, pred_slice)
    axes[2].imshow(masked_pred, cmap='jet', alpha=0.7)
    axes[2].set_title("3D UNet Prediction")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✓ Figure saved: {save_path}")
    plt.show()

# ========== MAIN RUNNER ==========
def main():
    print("Loading Model...")
    model = UNet3DSimple(in_channels=2, out_channels=4, base_filters=16).to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print("Loading Data...")
    X = np.load("X_train.npy", mmap_mode='r')
    y = np.load("y_train.npy", mmap_mode='r')

    # Test on Patient 0
    X_vol = X[0] # (H, W, D, C)
    y_vol = y[0] # (H, W, D)

    # Input format: (C, D, H, W)
    X_input = np.transpose(X_vol, (3, 2, 0, 1))

    print("Running Sliding Window Inference (This may take a minute)...")
    prediction = sliding_window_inference(model, X_input, PATCH_SIZE, STRIDE, num_classes=4)

    os.makedirs("visualizations", exist_ok=True)
    overlay_visualization(X_vol, y_vol, prediction, "visualizations/final_inference.png")

if __name__ == "__main__":
    main()


# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# import os
# from unet3d_simple import UNet3DSimple
# from patch_utils import PatchSampler3D

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# CHECKPOINT_PATH = "checkpoints/best_model_epoch16.pt"
# PATCH_SIZE = (80, 80, 80)


# # ------------------------
# # Load Model
# # ------------------------
# def load_model():
#     model = UNet3DSimple(in_channels=2, out_channels=4, base_filters=16).to(DEVICE)
#     checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
#     model.load_state_dict(checkpoint['model_state_dict'])
#     model.eval()
#     return model


# # ------------------------
# # Patch-based inference
# # ------------------------
# def predict_single_volume(model, X_vol):
#     """
#     X_vol shape: (H, W, D, C)
#     """

#     X_vol = np.transpose(X_vol, (3, 2, 0, 1))  # (C, D, H, W)

#     patcher = PatchSampler3D(patch_size=PATCH_SIZE)

#     X_tensor = torch.from_numpy(X_vol.copy()).float()
#     y_dummy = torch.zeros((X_tensor.shape[1], X_tensor.shape[2], X_tensor.shape[3])).long()

#     patch, _ = patcher.extract_patch(X_tensor, y_dummy)

#     patch = patch.unsqueeze(0).to(DEVICE)

#     with torch.no_grad():
#         output = model(patch)
#         pred = torch.argmax(output, dim=1)

#     return pred.cpu().numpy()[0]


# # ------------------------
# # Overlay Visualization
# # ------------------------
# def overlay_visualization(mri_slice, gt_slice, pred_slice, save_path):

#     fig, axes = plt.subplots(1, 3, figsize=(15, 5))

#     # MRI
#     axes[0].imshow(mri_slice, cmap='gray')
#     axes[0].set_title("MRI")
#     axes[0].axis("off")

#     # Ground Truth Overlay
#     axes[1].imshow(mri_slice, cmap='gray')
#     axes[1].imshow(gt_slice, cmap='jet', alpha=0.5)
#     axes[1].set_title("Ground Truth Overlay")
#     axes[1].axis("off")

#     # Prediction Overlay
#     axes[2].imshow(mri_slice, cmap='gray')
#     axes[2].imshow(pred_slice, cmap='jet', alpha=0.5)
#     axes[2].set_title("Prediction Overlay")
#     axes[2].axis("off")

#     plt.tight_layout()
#     plt.savefig(save_path, dpi=200)
#     plt.show()


# # ------------------------
# # Main
# # ------------------------
# def main():

#     print("Loading model...")
#     model = load_model()
#     print("✓ Model loaded")

#     X = np.load("X_train.npy")
#     y = np.load("y_train.npy")

#     # Take first patient
#     X_vol = X[0]
#     y_vol = y[0]

#     print("Running inference...")
#     prediction = predict_single_volume(model, X_vol)

#     # Take middle slice
#     slice_idx = prediction.shape[0] // 2

#     mri_slice = X_vol[:, :, slice_idx, 0]  # first channel
#     gt_slice = y_vol[:, :, slice_idx]
#     pred_slice = prediction[slice_idx]

#     os.makedirs("visualizations", exist_ok=True)
#     save_path = "visualizations/overlay_result.png"

#     overlay_visualization(mri_slice, gt_slice, pred_slice, save_path)

#     print(f"✓ Saved overlay figure to {save_path}")


# if __name__ == "__main__":
#     main()