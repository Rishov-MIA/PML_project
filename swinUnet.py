import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils import data
from monai.networks.nets import SwinUNETR  # Import SwinUNETR
import numpy as np
import os
from tqdm import tqdm
from datasets_natops import NATOPS, NATOPS_test
import torch.nn.functional as F

# Define Paths and Hyperparameters
data_dir = 'contrast_normalized_ventricles_1'
mask_dir = "cropped_masks_1"
mask_dir_dense = 'cropped_masks_dense_1'
displacement_dir = 'cropped_displacement_1'
dense_dir = 'synthetic_images'

INPUT_SIZE = 64
N_FRAMES = 10
LEARNING_RATE = 1e-5
frame_sampling = "very_random"
MEAN = (0.0, 0.0, 0.0)
batch_size = 1
num_workers = 4

# Create train/val split (80/20)
all_train_ids = []
for folder_name in os.listdir(data_dir):
    if os.path.isdir(os.path.join(data_dir, folder_name)):
        try:
            folder_id = int(folder_name.split('_P')[-1])
            if folder_id > 104:
                all_train_ids.append(folder_id)
        except (ValueError, IndexError):
            print(f"Skipping folder {folder_name} - does not match expected format")

np.random.seed(42)
np.random.shuffle(all_train_ids)
# train_size = int(0.8 * len(all_train_ids))
# train_ids = all_train_ids[:train_size]
# val_ids = all_train_ids[train_size:]
total_samples = len(all_train_ids)
train_size = int(0.7 * total_samples)
val_size = int(0.1 * total_samples)

train_ids = all_train_ids[:train_size]
val1_ids = all_train_ids[train_size:train_size + val_size]
val2_ids = all_train_ids[train_size + val_size:]

# Data Loaders
train_loader = data.DataLoader(NATOPS(data_dir=data_dir, mask_dir=mask_dir, image_size=INPUT_SIZE,
                                      num_frames=N_FRAMES, color_jitter=True, sampling=frame_sampling,
                                      mean=MEAN, train_ids=train_ids),
                               batch_size=batch_size, shuffle=True, num_workers=num_workers,
                               prefetch_factor=2, persistent_workers=True, pin_memory=True)

# val_loader = data.DataLoader(NATOPS(data_dir=data_dir, mask_dir=mask_dir, image_size=INPUT_SIZE,
#                                     num_frames=N_FRAMES, color_jitter=False, sampling="uniform",
#                                     mean=MEAN, train_ids=val_ids),
#                              batch_size=batch_size, shuffle=False, num_workers=num_workers,
#                              pin_memory=True)

val1_loader = data.DataLoader(
    NATOPS(data_dir=data_dir, mask_dir=mask_dir, image_size=INPUT_SIZE,
           num_frames=N_FRAMES, color_jitter=False, sampling="uniform",
           mean=MEAN, train_ids=val1_ids),
    batch_size=batch_size, shuffle=False, num_workers=num_workers,
    pin_memory=True
)

val2_loader = data.DataLoader(
    NATOPS(data_dir=data_dir, mask_dir=mask_dir, image_size=INPUT_SIZE,
           num_frames=N_FRAMES, color_jitter=False, sampling="uniform",
           mean=MEAN, train_ids=val2_ids),
    batch_size=batch_size, shuffle=False, num_workers=num_workers,
    pin_memory=True
)

test_loader = data.DataLoader(NATOPS_test(data_dir=data_dir, mask_dir=mask_dir_dense, displacement_dir=displacement_dir,
                                          dense_dir=dense_dir, cine_mask_dir=mask_dir, image_size=INPUT_SIZE,
                                          num_frames=N_FRAMES, color_jitter=True, mean=MEAN),
                              batch_size=1, shuffle=True, num_workers=num_workers, pin_memory=True)

# **Replace 3D UNet with SwinUNETR**
model = SwinUNETR(
    img_size=(32, INPUT_SIZE, INPUT_SIZE),  # 3D input size (T, H, W)
    in_channels=1,  # Grayscale input
    out_channels=1,  # Single-channel output
    feature_size=48,  # Number of feature maps, adjust if needed
    depths=[2, 2, 2, 2],  # Depths per stage
    num_heads=[3, 6, 12, 24],  # Attention heads
    drop_rate=0.0,
    attn_drop_rate=0.0,
    dropout_path_rate=0.1,
    normalize=True,
    spatial_dims=3  # 3D Swin UNet
)

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Loss Function and Optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4)

def repeat_temporal_dimension(images, required_frames=32):
    """
    Repeat temporal frames to make the shape divisible by 32.
    Supports both 4D and 5D tensors.
    
    Args:
        images (torch.Tensor): Input tensor of shape (B, C, T, H, W) or (B, T, H, W)
        required_frames (int): The target number of frames
    
    Returns:
        torch.Tensor: Adjusted tensor with repeated frames
    """
    current_dim = len(images.shape)
    
    if current_dim == 4:  # Shape: (B, T, H, W)
        current_frames = images.shape[1]  
        if current_frames < required_frames:
            repeat_factor = (required_frames // current_frames) + 1
            images = images.repeat(1, repeat_factor, 1, 1)[:, :required_frames, :, :]
    
    elif current_dim == 5:  # Shape: (B, C, T, H, W)
        current_frames = images.shape[2]  
        if current_frames < required_frames:
            repeat_factor = (required_frames // current_frames) + 1
            images = images.repeat(1, 1, repeat_factor, 1, 1)[:, :, :required_frames, :, :]
    
    return images


# **Dice Loss function**
def dice_loss(pred, target, smooth=1e-6):
    pred = (torch.sigmoid(pred) > 0.5).int()
    pred = pred.view(-1)
    target = target.view(-1)
    
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return dice, 1 - dice

# **Test Model Function**
def test_model(model, test_loader, device):
    model.eval()
    total_dice_acc = 0
    num_batches = 0
    dice_dict = {}

    with torch.no_grad():
        for images, masks, dense_displacement, real_dense, cine_mask, ref_texts, real_names in tqdm(test_loader):
            images, masks = real_dense.to(device), masks.to(device)
            images = repeat_temporal_dimension(images, required_frames=32)
            masks = repeat_temporal_dimension(masks, required_frames=32)
            outputs = model(images)
            d_acc, d_loss = dice_loss(outputs, masks)

            total_dice_acc += d_acc.item()
            num_batches += 1
            
            for idx, name in enumerate(real_names):
                dice_dict[name] = d_acc.item()

    avg_dice_acc = total_dice_acc / num_batches
    print(f"Test Dice Accuracy: {avg_dice_acc:.4f}")

# **Training Loop**
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    train_epoch_loss = 0
    train_dice_epoch_loss = 0
    train_dice_epoch_acc = 0
    best_val_dice = 0

    for images, masks, ref_texts, real_names in tqdm(train_loader):
        images, masks = images.to(device), masks.to(device)
        images = repeat_temporal_dimension(images, required_frames=32)
        masks = repeat_temporal_dimension(masks, required_frames=32)
        optimizer.zero_grad()
        outputs = model(images)

        bce_loss = criterion(outputs, masks)
        d_acc, d_loss = dice_loss(outputs, masks)
        loss = d_loss + bce_loss
        loss.backward()
        optimizer.step()

        train_epoch_loss += bce_loss.item()
        train_dice_epoch_loss += d_loss.item()
        train_dice_epoch_acc += d_acc.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], BCE Loss: {train_epoch_loss/len(train_loader):.4f}, Dice Loss: {train_dice_epoch_loss/len(train_loader):.4f}, Dice Acc: {train_dice_epoch_acc/len(train_loader):.4f}")

    # **Validation Phase**
    model.eval()
    val_dice_acc = 0
    val_bce_loss = 0
    n_val_batches = 0

    with torch.no_grad():
        for images, masks, ref_texts, real_names in tqdm(val1_loader, desc="Validation"):
            images, masks = images.to(device), masks.to(device)
            images = repeat_temporal_dimension(images, required_frames=32)
            masks = repeat_temporal_dimension(masks, required_frames=32)

            outputs = model(images)

            bce_loss = criterion(outputs, masks)
            d_acc, d_loss = dice_loss(outputs, masks)
            
            val_bce_loss += bce_loss.item()
            val_dice_acc += d_acc.item()
            n_val_batches += 1

    # **Compute Metrics**
    avg_train_bce = train_epoch_loss / len(train_loader)
    avg_train_dice_loss = train_dice_epoch_loss / len(train_loader)
    avg_train_dice_acc = train_dice_epoch_acc / len(train_loader)
    avg_val_bce = val_bce_loss / n_val_batches
    avg_val_dice = val_dice_acc / n_val_batches

    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"Train - BCE Loss: {avg_train_bce:.4f}, Dice Loss: {avg_train_dice_loss:.4f}, Dice Acc: {avg_train_dice_acc:.4f}")
    print(f"Val - BCE Loss: {avg_val_bce:.4f}, Dice Acc: {avg_val_dice:.4f}")

    # Save best model based on validation dice accuracy
    if avg_val_dice > best_val_dice:
        best_val_dice = avg_val_dice
        torch.save(model.state_dict(), "best_model.pth")
        print(f"New best model saved with validation dice accuracy: {best_val_dice:.4f}")

    # **Test the model**
    #test_model(model, test_loader, device)

# **Save Model**
#torch.save(model.state_dict(), "swinunetr_cine_cmr_64x64.pth")
print("\nEvaluating best model on second validation set...")
model.load_state_dict(torch.load("best_model.pth"))

model.eval()

val2_metrics = {'bce': 0, 'dice_acc': 0}
n_val2_batches = 0

with torch.no_grad():
    for images, masks, ref_texts, real_names in tqdm(val2_loader, desc="Val2 Evaluation"):
        images, masks = images.to(device), masks.to(device)
        images = repeat_temporal_dimension(images)
        masks = repeat_temporal_dimension(masks)
        
        outputs = model(images)
        bce_loss = criterion(outputs, masks)
        d_acc, d_loss = dice_loss(outputs, masks)
        
        val2_metrics['bce'] += bce_loss.item()
        val2_metrics['dice_acc'] += d_acc.item()
        n_val2_batches += 1

for k in val2_metrics:
    val2_metrics[k] /= n_val2_batches

print(f"\nFinal Results on Val2 Set:")
print(f"BCE Loss: {val2_metrics['bce']:.4f}")
print(f"Dice Accuracy: {val2_metrics['dice_acc']:.4f}")

# **Run Final Evaluation**
test_model(model, test_loader, device)
