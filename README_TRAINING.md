# 3D U-Net Medical Image Segmentation Training

This project implements a 3D U-Net model for medical image segmentation with GPU acceleration.

## Project Overview

**Goal**: Segment 3D medical images (likely brain tumor segmentation using T1c and T2F MRI modalities)

**Architecture**: 3D U-Net (encoder-decoder with skip connections)

**Data Format**:
- Input: 3D MRI volumes with 2 modalities (channels)
- Output: 3D segmentation maps with multiple classes
- Format: .npy files (NumPy arrays)

---

## Workflow

### 1. **Data Loading** (`dataload.py`)
- Loads NIfTI files from dataset
- Normalizes MRI images using StandardScaler
- Stacks modalities (T1c + T2F)
- Saves as `X_train.npy` and `y_train.npy`

```bash
python dataload.py
```

**Output**:
- `X_train.npy` - Shape: (N, H, W, D, 2) - Input volumes
- `y_train.npy` - Shape: (N, H, W, D) - Segmentation labels

---

### 2. **Model Architecture** (`unet3d_model.py`)
- **3D U-Net** with 4 encoding levels
- Encoder: Double convolutions + max pooling
- Bottleneck: Feature extraction
- Decoder: Transposed convolutions + skip connections
- Final output: Per-voxel class prediction

**Key Features**:
- Batch normalization for stable training
- Skip connections for gradient flow
- Adaptive padding for size mismatches
- GPU-friendly architecture

```bash
python unet3d_model.py  # Test model
```

---

### 3. **Training** (`train_unet3d.py`) ⭐ **START HERE**

This is the main training script with GPU optimization.

```bash
python train_unet3d.py
```

**Features**:
- ✅ Automatic GPU detection and usage
- ✅ Train-validation split (80-20)
- ✅ Batch processing with configurable batch size
- ✅ Learning rate scheduling (ReduceLROnPlateau)
- ✅ Model checkpointing (saves best model + periodic checkpoints)
- ✅ Training history tracking

**Configuration** (edit in script):
```python
BATCH_SIZE = 4              # Adjust based on GPU memory
LEARNING_RATE = 0.001
EPOCHS = 50
VALIDATION_SPLIT = 0.2      # 80% train, 20% validation
```

**Output**:
- `checkpoints/best_model_epoch*.pt` - Best model weights
- `checkpoints/checkpoint_epoch*.pt` - Periodic checkpoints
- `checkpoints/final_model.pt` - Final model
- `checkpoints/training_history.npy` - Loss curves

**GPU Memory Tips**:
- If OOM (out of memory): reduce `BATCH_SIZE` to 2 or 1
- Monitor GPU: `nvidia-smi` or `GPU-Z`

---

### 4. **Inference** (`inference.py`)

Make predictions on new data using the trained model.

```bash
python inference.py
```

**Configuration**:
```python
CHECKPOINT_PATH = "checkpoints/best_model_epoch50.pt"  # Update with your best model
```

**Output**:
- `predictions/predictions.npy` - Model predictions for test samples

---

### 5. **Visualization** (`visualize.py`)

Visualize training progress and segmentation results.

```bash
python visualize.py
```

**Generates**:
- `training_history.png` - Train/validation loss curves
- `segmentation_comparison.png` - Prediction vs ground truth slices

---

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/Scripts/activate  # Windows
# or: source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

## GPU Setup

### Check GPU Availability
```bash
python gpu_test.py
```

### For NVIDIA GPUs:
1. Install CUDA Toolkit (compatible with PyTorch version)
2. Install cuDNN
3. Verify: `nvidia-smi`

### For AMD GPUs:
- Use `torch-rocm` instead
- Install with: `pip install torch-rocm`

---

## Quick Start

```bash
# 1. Load and preprocess data
python dataload.py

# 2. Train the model (GPU)
python train_unet3d.py

# 3. Run inference on validation data
python inference.py

# 4. Visualize results
python visualize.py
```

---

## File Structure

```
.
├── dataload.py              # Data loading and preprocessing
├── unet3d_model.py          # 3D U-Net architecture
├── train_unet3d.py          # Main training script (USE THIS)
├── inference.py             # Make predictions
├── visualize.py             # Plot results
├── requirements.txt         # Dependencies
├── checkpoints/             # Saved models
│   ├── best_model_epoch*.pt
│   ├── final_model.pt
│   └── training_history.npy
└── predictions/             # Inference outputs
    └── predictions.npy
```

---

## Key Parameters

### Training (`train_unet3d.py`)
| Parameter | Value | Description |
|-----------|-------|-------------|
| `BATCH_SIZE` | 4 | Samples per batch (↓ if OOM) |
| `LEARNING_RATE` | 0.001 | Adam optimizer LR |
| `EPOCHS` | 50 | Training iterations |
| `VALIDATION_SPLIT` | 0.2 | 20% validation data |

### Model (`unet3d_model.py`)
| Parameter | Value | Description |
|-----------|-------|-------------|
| `features` | 32 | Base feature channels |
| `in_channels` | 2 | Input modalities (T1c, T2F) |
| `out_channels` | 4 | Segmentation classes |

---

## Performance Tips

1. **GPU Memory**: Monitor with `nvidia-smi` or `watch -n 1 nvidia-smi`
2. **Batch Size**: Larger = faster but more GPU memory. Start with 4, adjust as needed
3. **Learning Rate**: High LR → fast training but unstable. Low LR → slower but stable
4. **Epochs**: Start with 50, increase if loss still decreasing at end
5. **Data Augmentation**: Consider adding random rotations/flips for better generalization

---

## Troubleshooting

### CUDA Not Available
```
Solution: Install PyTorch with CUDA support:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory (OOM)
```
Solutions:
1. Reduce BATCH_SIZE (4 → 2 → 1)
2. Use smaller input patches
3. Reduce model size (features parameter)
```

### Data Files Not Found
```
Solution: Run dataload.py first to generate X_train.npy and y_train.npy
```

### Slow Training
```
Solutions:
1. Verify GPU is being used (check nvidia-smi during training)
2. Increase BATCH_SIZE if GPU memory available
3. Use mixed precision training (torch.cuda.amp)
```

---

## Next Steps

1. **Train the model**: `python train_unet3d.py`
2. **Monitor training**: Check `checkpoints/training_history.npy` for convergence
3. **Fine-tune hyperparameters** based on validation loss
4. **Evaluate on test set** using `inference.py`
5. **Calculate metrics** (Dice, Intersection-over-Union, etc.)

---

## References

- U-Net: https://arxiv.org/abs/1505.04597
- 3D U-Net: https://arxiv.org/abs/1606.06650
- PyTorch Documentation: https://pytorch.org/docs/stable/index.html

---

## Notes

- Medical imaging task (likely brain tumor segmentation)
- Uses PyTorch for deep learning
- GPU acceleration for 10-100x faster training
- Modular design: easy to extend with callbacks, metrics, etc.
