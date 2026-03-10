import os
import nibabel as nib
import numpy as np
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# --- Set your dataset path ---
DATASET_PATH = r"E:\shormi vondo\dataset_filtered"

# --- Lists to store data ---
t1c_list = []
t2f_list = []
seg_list = []

# --- Loop through patients ---
for patient in tqdm(os.listdir(DATASET_PATH), desc="Patients"):
    patient_path = os.path.join(DATASET_PATH, patient)
    if not os.path.isdir(patient_path):
        continue

    # Collect file paths
    t1c_file = t2f_file = seg_file = None
    for f in os.listdir(patient_path):
        if f.endswith("-t1c.nii"):
            t1c_file = os.path.join(patient_path, f)
        elif f.endswith("-t2f.nii"):
            t2f_file = os.path.join(patient_path, f)
        elif f.endswith("-seg.nii"):
            seg_file = os.path.join(patient_path, f)
    
    if None in [t1c_file, t2f_file, seg_file]:
        print(f"Skipping {patient}, missing some files")
        continue

    # Load NIfTI files
    t1c_img = nib.load(t1c_file).get_fdata()
    t2f_img = nib.load(t2f_file).get_fdata()
    seg_img = nib.load(seg_file).get_fdata()

    # Normalize MRI images (zero mean, unit variance)
    scaler = StandardScaler()
    t1c_norm = scaler.fit_transform(t1c_img.reshape(-1, 1)).reshape(t1c_img.shape)
    t2f_norm = scaler.fit_transform(t2f_img.reshape(-1, 1)).reshape(t2f_img.shape)

    # Append to list
    t1c_list.append(t1c_norm)
    t2f_list.append(t2f_norm)
    seg_list.append(seg_img)

# --- Convert lists to arrays ---
t1c_array = np.array(t1c_list, dtype=np.float32)
t2f_array = np.array(t2f_list, dtype=np.float32)
seg_array = np.array(seg_list, dtype=np.uint8)  # segmentation usually integer labels

# --- Stack MRI modalities into one input (channels last) ---
X = np.stack([t1c_array, t2f_array], axis=-1)  # shape: (patients, H, W, D, channels)
y = seg_array  # shape: (patients, H, W, D)

print(f"Input shape: {X.shape}, Label shape: {y.shape}")

# --- Save ready-to-use dataset ---
np.save("X_train.npy", X)
np.save("y_train.npy", y)
print("Saved X_train.npy and y_train.npy")