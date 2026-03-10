import torch
import numpy as np


class PatchSampler3D:
    """Extract random 3D patches from volumetric data for memory-efficient training"""

    def __init__(self, patch_size=(64, 64, 64)):
        """
        Args:
            patch_size: Tuple of (depth, height, width) for patches
        """
        self.patch_size = patch_size

    def extract_patch(self, volume, label, patch_idx=None):
        """
        Extract a single patch from volume and corresponding label.
        Works with both torch tensors and numpy arrays.

        Args:
            volume: Tensor/array of shape (C, D, H, W)
            label: Tensor/array of shape (D, H, W)
            patch_idx: If None, sample random patch. Otherwise use specific index.

        Returns:
            patch_vol: Tensor of shape (C, Pd, Ph, Pw)
            patch_label: Tensor of shape (Pd, Ph, Pw)
        """
        d, h, w = volume.shape[1], volume.shape[2], volume.shape[3]
        pd, ph, pw = self.patch_size

        # Ensure patch size doesn't exceed volume
        pd = min(pd, d)
        ph = min(ph, h)
        pw = min(pw, w)

        if patch_idx is None:
            # Random patch extraction
            d_start = np.random.randint(0, max(1, d - pd + 1))
            h_start = np.random.randint(0, max(1, h - ph + 1))
            w_start = np.random.randint(0, max(1, w - pw + 1))
        else:
            # Grid-based indexing for deterministic patches
            patches_per_dim_d = max(1, (d - pd) // pd + 1)
            patches_per_dim_h = max(1, (h - ph) // ph + 1)

            idx_d = (patch_idx // (patches_per_dim_h * patches_per_dim_h)) % patches_per_dim_d
            idx_h = (patch_idx // patches_per_dim_h) % patches_per_dim_h
            idx_w = patch_idx % patches_per_dim_h

            d_start = min(idx_d * pd, max(0, d - pd))
            h_start = min(idx_h * ph, max(0, h - ph))
            w_start = min(idx_w * pw, max(0, w - pw))

        d_end = min(d_start + pd, d)
        h_end = min(h_start + ph, h)
        w_end = min(w_start + pw, w)

        # Extract patch as numpy, then convert to torch
        patch_vol_np = np.asarray(volume[:, d_start:d_end, h_start:h_end, w_start:w_end])
        patch_label_np = np.asarray(label[d_start:d_end, h_start:h_end, w_start:w_end])

        # Convert to torch
        patch_vol = torch.from_numpy(patch_vol_np.copy()).float()
        patch_label = torch.from_numpy(patch_label_np.copy()).long()

        # Pad if needed
        if patch_vol.shape[1] < pd or patch_vol.shape[2] < ph or patch_vol.shape[3] < pw:
            pad_d = pd - patch_vol.shape[1]
            pad_h = ph - patch_vol.shape[2]
            pad_w = pw - patch_vol.shape[3]

            patch_vol = torch.nn.functional.pad(patch_vol,
                                               (0, pad_w, 0, pad_h, 0, pad_d),
                                               mode='constant', value=0)
            patch_label = torch.nn.functional.pad(patch_label,
                                                 (0, pad_w, 0, pad_h, 0, pad_d),
                                                 mode='constant', value=0)

        return patch_vol, patch_label

