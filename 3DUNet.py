import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from monai.networks.nets import UNETR, UNet
import segmentation_models_pytorch as smp
import monai.transforms as transforms
import numpy as np
import cv2
import os
from glob import glob
from tqdm import tqdm
from datasets_natops import NATOPS, NATOPS_test
from torch.utils import data

# # Define dataset class for cine CMR
# class CineCMRDataset(Dataset):
#     def __init__(self, image_paths, mask_paths, transform=None):
#         self.image_paths = image_paths
#         self.mask_paths = mask_paths
#         self.transform = transform

#     def __len__(self):
#         return len(self.image_paths)

#     def __getitem__(self, idx):
#         image = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)  # Read as grayscale
#         mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)  # Read as grayscale

#         # Ensure images and masks are 64x64
#         image = cv2.resize(image, (64, 64))
#         mask = cv2.resize(mask, (64, 64))

#         # Normalize images (0-1) and convert to tensor
#         image = image.astype(np.float32) / 255.0
#         mask = mask.astype(np.float32) / 255.0

#         # Add channel dimension
#         image = np.expand_dims(image, axis=0)  # Shape: (1, 64, 64)
#         mask = np.expand_dims(mask, axis=0)    # Shape: (1, 64, 64)

#         return torch.tensor(image, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)

# # Load dataset
# image_paths = sorted(glob("path_to_images/*.png"))
# mask_paths = sorted(glob("path_to_masks/*.png"))

data_dir = 'contrast_normalized_ventricles_1' #"cropped_ventricles"
mask_dir = "cropped_masks_1"
mask_dir_dense = 'cropped_masks_dense_1'
displacement_dir = 'cropped_displacement_1'   #'displacement_dense'
dense_dir = 'synthetic_images'    #'sampled_images_v1'   #'synthesis_images'  'sampled_images_v1'   'cropped_dense'   #replaced dense images with generated high quality dense

INPUT_SIZE = 64   #48
#N_FRAMES = 40
N_FRAMES = 10
LEARNING_RATE = 1e-5   #1e-5
frame_sampling = "very_random"
MEAN = (0.0, 0.0, 0.0)
batch_size = 1
num_workers = 4

all_train_ids = []
for folder_name in os.listdir(data_dir):
    if os.path.isdir(os.path.join(data_dir, folder_name)):
        # Extract the numeric ID from folder name (assuming format like 'A01_P1', 'A01_P2', etc.)
        try:
            folder_id = int(folder_name.split('_P')[-1])
            if folder_id > 104:   # first 104 samples are repeated twice, so ignore the first 104 samples
                all_train_ids.append(folder_id)
        except (ValueError, IndexError):
            print(f"Skipping folder {folder_name} - does not match expected format")

# Sort IDs for consistency
all_train_ids.sort()


# Create train/val split (80/20 of training data)
#all_train_ids = [i for i in range(377)]  # Based on your original range
np.random.seed(42)  # For reproducibility
np.random.shuffle(all_train_ids)
train_size = int(0.8 * len(all_train_ids))
train_ids = all_train_ids[:train_size]
val_ids = all_train_ids[train_size:]

# train_loader = data.DataLoader(NATOPS(data_dir=data_dir,
#                                        mask_dir=mask_dir,
#                                        image_size=INPUT_SIZE,
#                                        num_frames=N_FRAMES,
#                                        color_jitter=True,
#                                        sampling=frame_sampling,
#                                        mean=MEAN),
#                                 batch_size=batch_size,
#                                 shuffle=True, num_workers=num_workers,
#                                 prefetch_factor=2, persistent_workers=True,
#                                 pin_memory=True)

train_loader = data.DataLoader(NATOPS(data_dir=data_dir,
                                    mask_dir=mask_dir,
                                    image_size=INPUT_SIZE,
                                    num_frames=N_FRAMES,
                                    color_jitter=True,
                                    sampling=frame_sampling,
                                    mean=MEAN,
                                    train_ids=train_ids),  # Add this parameter to NATOPS class
                             batch_size=batch_size,
                             shuffle=True,
                             num_workers=num_workers,
                             prefetch_factor=2,
                             persistent_workers=True,
                             pin_memory=True)


# Validation dataloader
val_loader = data.DataLoader(NATOPS(data_dir=data_dir,
                                  mask_dir=mask_dir,
                                  image_size=INPUT_SIZE,
                                  num_frames=N_FRAMES,
                                  color_jitter=False,  # No augmentation for validation
                                  sampling="uniform",  # Use uniform sampling for validation
                                  mean=MEAN,
                                  train_ids=val_ids),  # Add this parameter to NATOPS class
                           batch_size=batch_size,
                           shuffle=False,  # No shuffling for validation
                           num_workers=num_workers,
                           pin_memory=True)


test_loader = data.DataLoader(NATOPS_test(data_dir=data_dir,
                                       mask_dir=mask_dir_dense,
                                       displacement_dir=displacement_dir,
                                       dense_dir=dense_dir,
                                       cine_mask_dir=mask_dir,
                                       image_size=INPUT_SIZE,
                                       num_frames=N_FRAMES,
                                       color_jitter=True,
                                       mean=MEAN),
                                       batch_size=1,
                                       shuffle=True, 
                                       num_workers=num_workers,
                                       pin_memory=True)

# train_dataset = CineCMRDataset(image_paths, mask_paths)
# train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

# Load pretrained UNet model (ResNet encoder)
model = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    channels=(32, 64, 128, 256),
    strides=((1,2,2), (1,2,2), (1,2,2)),  # Don't downsample temporal dimension as much
    num_res_units=2
)

# Define loss function and optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Dice Loss function
def dice_loss(pred, target, smooth=1e-6):
    pred = (torch.sigmoid(pred) > 0.5).int()  # Convert logits to probabilities
    pred = pred.view(-1)
    target = target.view(-1)
    
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return dice, 1 - dice  # Return Dice Loss (1 - Dice Coefficient)

def test_model(model, test_loader, device):
    model.eval()
    total_dice_acc = 0
    num_batches = 0
    dice_dict = {}
    pred_base_dir = 'predicted_contour'
    if not os.path.exists(pred_base_dir):
        os.makedirs(pred_base_dir)
    
    with torch.no_grad():
        for images, masks, dense_displacement, real_dense, cine_mask, ref_texts, real_names in tqdm(test_loader):
            images, masks = real_dense.to(device), masks.to(device)
            #images = images.squeeze()
            #images = images.unsqueeze(1)
            #masks = masks.squeeze()
            #masks = masks.unsqueeze(1)

            outputs = model(images)

            # # Convert predictions to binary masks
            # pred_masks = torch.sigmoid(outputs) > 0.5

            #  # Save predictions
            # for batch_idx, real_name in enumerate(real_names):
            #     # Create directory for this sequence
            #     seq_dir = os.path.join(pred_base_dir, real_name)
            #     if not os.path.exists(seq_dir):
            #         os.makedirs(seq_dir)
                
            #     # Convert prediction to numpy and scale to 0-255
            #     #pred_mask = pred_masks[batch_idx].cpu().numpy().squeeze()
            #     pred_mask = pred_masks.cpu().numpy()
                
            #     # Save each frame
            #     for frame_idx in range(pred_mask.shape[0]):
            #         # Extract single frame and remove channel dimension
            #         frame = pred_mask[frame_idx, 0]  # Shape: (64,64)
            #         # Convert to uint8 (0-255)
            #         frame = (frame * 255).astype(np.uint8)
            #         # Save frame
            #         save_path = os.path.join(seq_dir, f'{frame_idx}.png')
            #         cv2.imwrite(save_path, frame)

            # Compute Dice Loss
            #d_loss = 1-dice_loss(outputs, masks)
            d_acc, d_loss = dice_loss(outputs, masks)

            total_dice_acc += d_acc.item()
            num_batches += 1
            
            for idx, name in enumerate(real_names):
                dice_dict[name] = d_acc.item()

    avg_dice_acc = total_dice_acc / num_batches
    print(f"Test Dice Accuracy: {avg_dice_acc:.4f}")

# Training loop
num_epochs = 50
for epoch in range(num_epochs):
    model.train()
    train_epoch_loss = 0
    train_dice_epoch_loss = 0
    train_dice_epoch_acc = 0
    for images, masks, ref_texts, real_names in tqdm(train_loader):
        images, masks = images.to(device), masks.to(device)
        #images = images.squeeze()
        #images = images.unsqueeze(1)
        #masks = masks.squeeze()
        #masks = masks.unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(images)
        bce_loss = criterion(outputs, masks)
        #d_loss = dice_loss(outputs, masks)
        d_acc, d_loss = dice_loss(outputs, masks)
        #d_acc = 1 - dice_loss(outputs, masks)
        loss = d_loss + bce_loss
        loss.backward()
        optimizer.step()

        train_epoch_loss += bce_loss.item()
        train_dice_epoch_loss += d_loss.item()
        train_dice_epoch_acc += d_acc.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], BCE Loss: {train_epoch_loss/len(train_loader):.4f}, Dice Loss: {train_dice_epoch_loss/len(train_loader):.4f}, Dice Acc: {train_dice_epoch_acc/len(train_loader):.4f}")

    # Validation phase
    model.eval()
    val_dice_acc = 0
    val_bce_loss = 0
    n_val_batches = 0

    with torch.no_grad():
        for images, masks, ref_texts, real_names in tqdm(val_loader, desc="Validation"):
            images, masks = images.to(device), masks.to(device)
            #images = images.squeeze().unsqueeze(1)
            #masks = masks.squeeze().unsqueeze(1)
            
            outputs = model(images)
            bce_loss = criterion(outputs, masks)
            #d_acc = 1 - dice_loss(outputs, masks)
            d_acc, d_loss = dice_loss(outputs, masks)
            
            val_bce_loss += bce_loss.item()
            val_dice_acc += d_acc.item()
            n_val_batches += 1

    # Calculate average metrics
    avg_train_bce = train_epoch_loss / len(train_loader)
    avg_train_dice_loss = train_dice_epoch_loss / len(train_loader)
    avg_train_dice_acc = train_dice_epoch_acc / len(train_loader)
    avg_val_bce = val_bce_loss / n_val_batches
    avg_val_dice = val_dice_acc / n_val_batches

    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"Train - BCE Loss: {avg_train_bce:.4f}, Dice Loss: {avg_train_dice_loss:.4f}, Dice Acc: {avg_train_dice_acc:.4f}")
    print(f"Val - BCE Loss: {avg_val_bce:.4f}, Dice Acc: {avg_val_dice:.4f}")

    # Save best model based on validation Dice score
    # if avg_val_dice > best_val_dice:
    #     best_val_dice = avg_val_dice
    #     torch.save(model.state_dict(), "best_unet_cine_cmr_64x64.pth")
    #     print(f"Saved new best model with validation Dice accuracy: {best_val_dice:.4f}")

    #print(f"Epoch [{epoch+1}/{num_epochs}], BCE Loss: {epoch_loss/len(train_loader):.4f}, Dice Loss: {dice_epoch_loss/len(train_loader):.4f}, Dice Acc: {dice_epoch_acc/len(train_loader):.4f}")
    # Run evaluation
    test_model(model, test_loader, device)

# Save model
torch.save(model.state_dict(), "unet_cine_cmr_64x64.pth")

# Run evaluation
test_model(model, test_loader, device)
