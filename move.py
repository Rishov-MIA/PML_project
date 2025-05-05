import os
import shutil
import numpy as np

# Define the path to the oasis-dataset
dataset_dir = 'oasis-redefined'

# Define the subfolders
subfolders = ['train', 'val', 'test']

# Create subfolders if they don't exist
for subfolder in subfolders:
    subfolder_path = os.path.join(dataset_dir, subfolder)
    if not os.path.exists(subfolder_path):
        os.makedirs(subfolder_path)

# Get all .npy files in the dataset directory
npy_files = [f for f in os.listdir(dataset_dir) if f.endswith('.npy')]

# Shuffle the files to randomize the selection
np.random.shuffle(npy_files)

# Calculate the split sizes
total_files = len(npy_files)
train_size = int(0.7 * total_files)
val_size = int(0.1 * total_files)
test_size = total_files - train_size - val_size  # Remaining files go to test

# Split the files into train, val, and test
train_files = npy_files[:train_size]
val_files = npy_files[train_size:train_size + val_size]
test_files = npy_files[train_size + val_size:]

# Move files to their respective subfolders
for file in train_files:
    shutil.move(os.path.join(dataset_dir, file), os.path.join(dataset_dir, 'train', file))

for file in val_files:
    shutil.move(os.path.join(dataset_dir, file), os.path.join(dataset_dir, 'val', file))

for file in test_files:
    shutil.move(os.path.join(dataset_dir, file), os.path.join(dataset_dir, 'test', file))

print(f"Files moved to 'train', 'val', and 'test' subfolders.")
