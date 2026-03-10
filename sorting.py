import os
import shutil

source_dir = r"E:\shormi vondo\dataset\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData (1)"        # original dataset
dest_dir = r"E:\shormi vondo\dataset_filtered" # new dataset

# create destination folder
os.makedirs(dest_dir, exist_ok=True)

# file types we want
required = ["seg", "t1c", "t2f"]

for folder in os.listdir(source_dir):

    folder_path = os.path.join(source_dir, folder)

    if os.path.isdir(folder_path):

        new_folder = os.path.join(dest_dir, folder)
        os.makedirs(new_folder, exist_ok=True)

        for file in os.listdir(folder_path):

            for r in required:
                if f"-{r}.nii" in file:

                    src = os.path.join(folder_path, file)
                    dst = os.path.join(new_folder, file)

                    shutil.copy(src, dst)