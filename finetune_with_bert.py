import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import segmentation_models_pytorch as smp
import monai.transforms as transforms
from monai.networks.nets import UNETR, UNet
import numpy as np
import cv2
import os
from glob import glob
from tqdm import tqdm
from data_loader import OASISDataset
from torch.utils import data
import requests
from tqdm import tqdm
# NEW: replace the FastText imports
from transformers import AutoTokenizer, AutoModel
import imageio
import matplotlib.pyplot as plt
import re

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Path to the main data directory (e.g., 'oasis-dataset')
data_dir = 'oasis-redefined'

# Specify the batch size for each split
batch_size = 1

# Create the datasets for each split
train_dataset = OASISDataset(data_dir, 'train')
val_dataset = OASISDataset(data_dir, 'val')
test_dataset = OASISDataset(data_dir, 'test')

# Create the DataLoader for each dataset
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


class TextGuidedCrossAttention(nn.Module):
    def __init__(self, feat_dim, text_dim, proj_dim):
        super().__init__()
        self.query_proj = nn.Linear(text_dim, proj_dim)
        self.key_proj = nn.Conv2d(feat_dim, proj_dim, kernel_size=1)
        self.value_proj = nn.Conv2d(feat_dim, proj_dim, kernel_size=1)
        self.out_proj = nn.Linear(proj_dim, feat_dim)
        self.scale = proj_dim ** 0.5

    def forward(self, feature_map, text_emb):
        """
        Args:
            feature_map: Tensor of shape [B, C, H, W]
            text_emb: Tensor of shape [B, L, D]
        Returns:
            attended_text: [B, L, D] — text-guided representation with visual grounding
            fused_feat: [B, C, H, W] — optionally fused back to spatial map
        """
        B, C, H, W = feature_map.shape
        L, D = text_emb.shape[1], text_emb.shape[2]

        # Projections
        queries = self.query_proj(text_emb)                     # [B, L, P]
        keys = self.key_proj(feature_map).flatten(2)            # [B, P, HW]
        values = self.value_proj(feature_map).flatten(2)        # [B, P, HW]
        keys = keys.transpose(1, 2)                              # [B, HW, P]
        values = values.transpose(1, 2)                          # [B, HW, P]

        # Attention scores: [B, L, HW]
        attn_scores = torch.bmm(queries, keys.transpose(1, 2)) / self.scale
        attn_weights = torch.softmax(attn_scores, dim=-1)

        # Aggregate visual values
        attended = torch.bmm(attn_weights, values)              # [B, L, P]
        attended = self.out_proj(attended)                      # [B, L, D]

        # Optionally: project back to spatial domain (only if needed)
        # Here we pool the attended text and reshape to spatial feature to blend
        fused_feat = torch.mean(attended, dim=1)                # [B, D]
        fused_feat = fused_feat.unsqueeze(-1).unsqueeze(-1).expand(-1, C, H, W)  # [B, C, H, W]

        return fused_feat

class VisualGuidedCrossAttention(nn.Module):
    def __init__(self, feat_dim, text_dim, proj_dim):
        super().__init__()
        self.query_proj = nn.Conv2d(feat_dim, proj_dim, kernel_size=1)
        self.key_proj = nn.Linear(text_dim, proj_dim)
        self.value_proj = nn.Linear(text_dim, proj_dim)
        self.out_proj = nn.Conv2d(proj_dim, feat_dim, kernel_size=1)
        self.scale = proj_dim ** 0.5

    def forward(self, feature_map, text_emb):
        """
        Args:
            feature_map: Tensor of shape [B, C, H, W]
            text_emb: Tensor of shape [B, L, D]
        Returns:
            attended_feat: [B, C, H, W] — visual features with text-guided attention
        """
        B, C, H, W = feature_map.shape
        L, D = text_emb.shape[1], text_emb.shape[2]

        # Projections
        queries = self.query_proj(feature_map).flatten(2)       # [B, P, HW]
        keys = self.key_proj(text_emb)                          # [B, L, P]
        values = self.value_proj(text_emb)                      # [B, L, P]
        
        # Reshape queries for matrix multiplication
        queries = queries.transpose(1, 2)                        # [B, HW, P]

        # Attention scores: [B, HW, L]
        attn_scores = torch.bmm(queries, keys.transpose(1, 2)) / self.scale
        attn_weights = torch.softmax(attn_scores, dim=-1)

        # Aggregate text values for each spatial position
        attended = torch.bmm(attn_weights, values)              # [B, HW, P]
        
        # Reshape back to spatial domain
        attended = attended.transpose(1, 2)                      # [B, P, HW]
        attended = attended.reshape(B, -1, H, W)                # [B, P, H, W]
        
        # Project back to feature dimension
        attended_feat = self.out_proj(attended)                 # [B, C, H, W]

        return attended_feat


def save_prediction_vs_mask_gif(images, outputs, masks, save_path="prediction_vs_mask.gif", vmin=0, vmax=1):
    """
    Creates a GIF showing input image, predicted binary mask, and ground truth mask side by side.

    Args:
        images (torch.Tensor): [T, 1, H, W] input grayscale images
        outputs (torch.Tensor): [T, 1, H, W] predicted logits
        masks (torch.Tensor): [T, 1, H, W] ground truth binary masks
        save_path (str): Path to save the GIF
    """
    # Ensure correct format
    images = images.squeeze(1).detach().cpu().numpy()         # [T, H, W]
    outputs = (torch.sigmoid(outputs) > 0.5).float()
    outputs = outputs.squeeze(1).detach().cpu().numpy()       # [T, H, W]
    masks = masks.squeeze(1).detach().cpu().numpy()           # [T, H, W]

    frames = []
    for t in range(images.shape[0]):
        fig, axs = plt.subplots(1, 3, figsize=(9, 3))

        axs[0].imshow(images[t], cmap='gray')
        axs[0].set_title("Image")
        axs[0].axis('off')

        axs[1].imshow(outputs[t])
        axs[1].set_title("Prediction")
        axs[1].axis('off')

        axs[2].imshow(masks[t])
        axs[2].set_title("Ground Truth")
        axs[2].axis('off')

        fig.tight_layout()
        fig.canvas.draw()
        
        # Fix for the 'tostring_rgb' issue
        # Get the RGBA buffer from the figure canvas and convert to an array
        w, h = fig.canvas.get_width_height()
        
        # Use the correct method based on what's available
        try:
            # Try newer method first
            buf = fig.canvas.buffer_rgba()
            frame = np.asarray(buf).reshape(h, w, 4)
            frame = frame[:, :, :3]  # Drop alpha channel
        except AttributeError:
            try:
                # Try alternative method
                buf = fig.canvas.tostring_argb()
                frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
                # ARGB to RGB: skip alpha channel and reorder
                frame = frame[:, :, 1:4]
            except AttributeError:
                # Fallback
                buf = fig.canvas.renderer.buffer_rgba()
                frame = np.asarray(buf)[:, :, :3]
        
        frames.append(frame)
        plt.close(fig)

    imageio.mimsave(save_path, frames, fps=5, loop=0)
    print(f"GIF saved to {save_path}")

MODEL_NAME = "dmis-lab/biobert-base-cased-v1.1"

tokenizer   = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model  = AutoModel.from_pretrained(MODEL_NAME).to(device)
bert_model.eval()                 # we’ll keep BERT frozen
for p in bert_model.parameters(): # (optional) explicit freezing
    p.requires_grad = False

SEQ_LEN   = 10     # or whatever limit you like
TEXT_DIM  = 768    # hidden size of BERT‑base
EMBED_DIM = TEXT_DIM

@torch.no_grad()          # inference only → no grads
def embed_text_batch(text_list):
    """
    Args:
        text_list (List[str]): e.g. ['cine_mri', 'left ventricle']
    Returns:
        Tensor [B, SEQ_LEN, 768] – last‑layer token embeddings
    """
    enc = tokenizer(
        text_list,
        padding="max_length",
        truncation=True,
        max_length=SEQ_LEN,
        return_tensors="pt"
    )
    input_ids = enc["input_ids" ].to(device)
    attention_mask = enc["attention_mask"].to(device)

    outputs = bert_model(input_ids=input_ids,
                         attention_mask=attention_mask)
    # last_hidden_state: [B, SEQ_LEN, 768]
    return outputs.last_hidden_state.detach()

# Load pretrained UNet model (ResNet encoder)
model = smp.Unet(
    encoder_name="resnet34",  # Use ResNet-34 as the encoder
    encoder_weights="imagenet",  # Pretrained on ImageNet
    in_channels=1,  # Since cine CMR images are grayscale
    classes=1,  # Binary segmentation (background vs. structure)
)

# Load pretrained UNet model (ResNet encoder)
net = smp.Unet(
    encoder_name="resnet34",  # Use ResNet-34 as the encoder
    encoder_weights="imagenet",  # Pretrained on ImageNet
    in_channels=1,  # Since cine CMR images are grayscale
    classes=1,  # Binary segmentation (background vs. structure)
)


# Freeze encoder weights
for param in model.encoder.parameters():
    param.requires_grad = False

# Define loss function and optimizer
criterion = nn.BCEWithLogitsLoss()

# Move model to GPU if available
model.to(device)
net.to(device)

## Cross attention 
encoded_dim = 512   # as before
cross_attn = VisualGuidedCrossAttention(
    feat_dim=encoded_dim,
    text_dim=TEXT_DIM,
    proj_dim=128
).to(device)

def dice_loss(pred, target, smooth=1e-6):
    # Convert logits to binary predictions
    pred = (torch.sigmoid(pred) > 0.5).float()
    # pred = (pred > 0.5).fl
    
    # Make tensors contiguous and flatten them
    pred = pred.contiguous().reshape(-1)
    target = target.contiguous().reshape(-1)
    
    # Calculate intersection and union
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    return dice, 1 - dice  # Return Dice Coefficient and Dice Loss


def reshape_tensor(tensor):
    # Get original dimensions
    batch_size, dim1, dim2, dim3 = tensor.shape
    
    # Step 1: Swap dim1 and dim2 using permute
    tensor_permuted = tensor.permute(0, 2, 1, 3)
    
    # Step 2: Reshape to [batch_size*dim2, 1, dim1, dim3]
    tensor_reshaped = tensor_permuted.reshape(batch_size*dim2, 1, dim1, dim3)
    
    return tensor_reshaped

# Function to find the latest checkpoint
def get_latest_checkpoint(checkpoint_dir="checkpoints"):
    # Make sure the checkpoints directory exists
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
        print(f"Created checkpoint directory at {checkpoint_dir}")
        return None, 0
    
    # Get all checkpoint files
    checkpoint_files = glob(os.path.join(checkpoint_dir, "unet_decoder_only_*.pth"))
    
    if not checkpoint_files:
        print("No checkpoints found. Starting from scratch.")
        return None, 0
    
    # Extract epoch numbers from filenames
    epoch_nums = []
    for file in checkpoint_files:
        # Extract the epoch number using regex
        match = re.search(r'unet_decoder_only_(\d+)\.pth', os.path.basename(file))
        if match:
            epoch_nums.append(int(match.group(1)))
    
    if not epoch_nums:
        print("No valid checkpoints found. Starting from scratch.")
        return None, 0
    
    # Find the maximum epoch number
    latest_epoch = max(epoch_nums)
    latest_file = os.path.join(checkpoint_dir, f"unet_decoder_only_{latest_epoch}.pth")
    
    print(f"Found latest checkpoint at epoch {latest_epoch}: {latest_file}")
    return latest_file, latest_epoch

# Find the latest checkpoint
latest_checkpoint, start_epoch = get_latest_checkpoint()

# Load the model weights if a checkpoint was found
if latest_checkpoint:
    print(f"Loading model from checkpoint: {latest_checkpoint}")
    model.load_state_dict(torch.load(latest_checkpoint, map_location=device))
    print(f"Resuming training from epoch {start_epoch + 1}")
else:
    start_epoch = 0
    print("No checkpoint found. Starting training from scratch.")

# Make sure visuals directories exist
os.makedirs("visuals/train", exist_ok=True)
os.makedirs("visuals/val", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

# Only optimize decoder and segmentation head
decoder_params = list(model.decoder.parameters()) + list(model.segmentation_head.parameters())
optimizer = optim.Adam(decoder_params, lr=1e-4)

# Training loop
num_epochs = 500
for epoch in range(start_epoch + 1, num_epochs):  # Continue from the next epoch
    model.train()
    train_epoch_loss = 0
    train_dice_epoch_loss = 0
    train_dice_epoch_acc = 0
    print(f"Epoch: {epoch}")
    for images, masks, ref_texts in tqdm(train_loader, desc="Training"):
        images, masks = images.to(device), masks.to(device)
        images = reshape_tensor(images)
        masks = reshape_tensor(masks)

        # text encoding
        embedded_text = embed_text_batch(ref_texts).to(device)
        
        optimizer.zero_grad()

        # Forward through frozen encoder
        # with torch.no_grad():
        features = model.encoder(images)

        # cross attention layer  
        embedded_text = embedded_text.expand(features[-1].shape[0], -1, -1)    # all samples share the same text
        cross_feat = cross_attn(features[-1], embedded_text)   # feature[-1] is the last layer of the encoder, apply cross attention in the last layer
        features[-1] = cross_feat  # Replace deep visual feature with text-guided one
        # for i in range(len(features)):
        #     cross_feat = cross_attn(features[i], embedded_text)   # feature[-1] is the last layer of the encoder, apply cross attention in the last layer
        #     features[i] = cross_feat  # Replace deep visual feature with text-guided one
        
        # Forward through decoder and segmentation head
        decoder_output = model.decoder(features)
        outputs = model.segmentation_head(decoder_output)

        # Compute loss
        bce_loss = criterion(outputs, masks)
        
        d_acc, d_loss = dice_loss(outputs, masks)
        loss = bce_loss
        # loss = bce_loss + d_loss
        loss.backward()
        optimizer.step()

        train_epoch_loss += bce_loss.item()
        train_dice_epoch_loss += d_loss.item()
        train_dice_epoch_acc += d_acc.item()

    print(f"Epoch [{epoch}/{num_epochs}], BCE Loss: {train_epoch_loss/len(train_loader):.4f}, Dice Loss: {train_dice_epoch_loss/len(train_loader):.4f}, Dice Acc: {train_dice_epoch_acc/len(train_loader):.4f}")

    if epoch % 1 == 0:
        # Validation
        model.eval()
        val_dice_acc = 0
        val_bce_loss = 0
        n_val_batches = 0

        with torch.no_grad():
            print(f"Epoch: {epoch}")
            count = 0
            for images, masks, ref_texts in tqdm(val_loader, desc="Validation"):
                count += 1
                images, masks = images.to(device), masks.to(device)
                images = reshape_tensor(images)
                masks = reshape_tensor(masks)

                # Text encoding
                embedded_text = embed_text_batch(ref_texts).to(device)
                
                # Forward through encoder
                features = model.encoder(images)
                
                # Apply cross-attention
                embedded_text = embedded_text.expand(features[-1].shape[0], -1, -1)
                cross_feat = cross_attn(features[-1], embedded_text)
                features[-1] = cross_feat
                
                # Forward through decoder and segmentation head
                decoder_output = model.decoder(features)
                outputs = model.segmentation_head(decoder_output)

                bce_loss = criterion(outputs, masks)
                if count % 40 == 0 or count % 41 == 0:
                    save_prediction_vs_mask_gif(images, outputs, masks, save_path=f"visuals/val/sample_{count}_prediction_epoch_{epoch}.gif")
                d_acc, d_loss = dice_loss(outputs, masks)

                val_bce_loss += bce_loss.item()
                val_dice_acc += d_acc.item()
                n_val_batches += 1

        # Log metrics
        avg_train_bce = train_epoch_loss / len(train_loader)
        avg_train_dice_loss = train_dice_epoch_loss / len(train_loader)
        avg_train_dice_acc = train_dice_epoch_acc / len(train_loader)
        avg_val_bce = val_bce_loss / n_val_batches
        avg_val_dice = val_dice_acc / n_val_batches

        print(f"Epoch [{epoch}/{num_epochs}]")
        print(f"Train - BCE Loss: {avg_train_bce:.4f}, Dice Loss: {avg_train_dice_loss:.4f}, Dice Acc: {avg_train_dice_acc:.4f}")
        print(f"Val   - BCE Loss: {avg_val_bce:.4f}, Dice Acc: {avg_val_dice:.4f}")
        torch.save(model.state_dict(), f"checkpoints/unet_decoder_only_{epoch}.pth")

    if epoch % 1 == 0:
        # Validation
        latest_checkpoint, start_epoch = get_latest_checkpoint()
        net.load_state_dict(torch.load(latest_checkpoint, map_location=device))
        net.eval()
        val_dice_acc = 0
        val_bce_loss = 0
        n_val_batches = 0

        with torch.no_grad():
            print(f"Epoch: {epoch}")
            count = 0
            for images, masks, ref_texts in tqdm(val_loader, desc="Validation"):
                count += 1
                images, masks = images.to(device), masks.to(device)
                images = reshape_tensor(images)
                masks = reshape_tensor(masks)

                # Text encoding
                embedded_text = embed_text_batch(ref_texts).to(device)
                
                # Forward through encoder
                features = net.encoder(images)
                
                # Apply cross-attention
                embedded_text = embedded_text.expand(features[-1].shape[0], -1, -1)
                cross_feat = cross_attn(features[-1], embedded_text)
                features[-1] = cross_feat
                
                # Forward through decoder and segmentation head
                decoder_output = net.decoder(features)
                outputs = net.segmentation_head(decoder_output)

                bce_loss = criterion(outputs, masks)
                if count % 40 == 0 or count % 41 == 0:
                    save_prediction_vs_mask_gif(images, outputs, masks, save_path=f"visuals/val/sample_{count}_prediction_epoch_{epoch}.gif")
                d_acc, d_loss = dice_loss(outputs, masks)

                val_bce_loss += bce_loss.item()
                val_dice_acc += d_acc.item()
                n_val_batches += 1

        # Log metrics
        avg_train_bce = train_epoch_loss / len(train_loader)
        avg_train_dice_loss = train_dice_epoch_loss / len(train_loader)
        avg_train_dice_acc = train_dice_epoch_acc / len(train_loader)
        avg_val_bce = val_bce_loss / n_val_batches
        avg_val_dice = val_dice_acc / n_val_batches

        print(f"Epoch after load [{epoch}/{num_epochs}]")
        print(f"Train - BCE Loss: {avg_train_bce:.4f}, Dice Loss: {avg_train_dice_loss:.4f}, Dice Acc: {avg_train_dice_acc:.4f}")
        print(f"Val   - BCE Loss: {avg_val_bce:.4f}, Dice Acc: {avg_val_dice:.4f}")
        # torch.save(model.state_dict(), f"checkpoints/unet_decoder_only_{epoch}.pth")
# Save final model
# torch.save(model.state_dict(), "checkpoints/unet_decoder_only_final.pth")
print("Training completed. Final model saved.")