import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from tqdm import tqdm
import os
import re
from glob import glob
import numpy as np
import matplotlib.pyplot as plt
import imageio
from gensim.models.fasttext import load_facebook_model

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Constants
EMBED_DIM = 300
TEXT_DIM = 300
SEQ_LEN = 10

# Cross-attention module definitions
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

# Utility functions
def embed_text_batch(text_list, ft_model, seq_len=SEQ_LEN, embed_dim=EMBED_DIM):
    """
    Args:
        text_list: List[str], e.g., ['cine_mri']
    Returns:
        Tensor of shape [B, SEQ_LEN, EMBED_DIM]
    """
    batch_embeddings = []

    for text in text_list:
        tokens = text.lower().split()[:seq_len]  # Basic tokenizer
        vecs = []

        for tok in tokens:
            if tok in ft_model.wv:
                vecs.append(torch.tensor(ft_model.wv[tok]))
            else:
                vecs.append(torch.zeros(embed_dim))  # OOV

        # Pad to seq_len
        while len(vecs) < seq_len:
            vecs.append(torch.zeros(embed_dim))

        vec_tensor = torch.stack(vecs)  # [SEQ_LEN, EMBED_DIM]
        batch_embeddings.append(vec_tensor)

    return torch.stack(batch_embeddings)  # [B, SEQ_LEN, EMBED_DIM]

def dice_loss(pred, target, smooth=1e-6):
    # Convert logits to binary predictions
    pred = (torch.sigmoid(pred) > 0.5).float()
    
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

# Model setup function
def setup_model_with_cross_attention():
    # Load pretrained UNet model (ResNet encoder)
    model = smp.Unet(
        encoder_name="resnet34",  # Use ResNet-34 as the encoder
        encoder_weights="imagenet",  # Pretrained on ImageNet
        in_channels=1,  # Since cine CMR images are grayscale
        classes=1,  # Binary segmentation (background vs. structure)
    )
    
    # Freeze encoder weights
    for param in model.encoder.parameters():
        param.requires_grad = False
    
    # Move model to GPU if available
    model.to(device)
    
    # ResNet encoder feature dimensions for ResNet34
    encoder_dims = [64, 64, 128, 256, 512]
    
    # Create cross-attention modules for each encoder layer
    cross_attns = []
    for dim in encoder_dims:
        cross_attn_layer = VisualGuidedCrossAttention(
            feat_dim=dim,
            text_dim=TEXT_DIM,
            proj_dim=128
        ).to(device)
        cross_attns.append(cross_attn_layer)
    
    return model, cross_attns

# Training function with cross-attention in each encoder layer
def train_model_with_cross_attention(model, cross_attns, train_loader, val_loader, ft_model, num_epochs=500, start_epoch=0):
    # Define loss function
    criterion = nn.BCEWithLogitsLoss()
    
    # Only optimize decoder, segmentation head, and cross-attention modules
    optimizer_params = list(model.decoder.parameters()) + list(model.segmentation_head.parameters())
    for cross_attn in cross_attns:
        optimizer_params += list(cross_attn.parameters())
    
    optimizer = optim.Adam(optimizer_params, lr=1e-4)
    
    # Make sure visuals directories exist
    os.makedirs("visuals/train", exist_ok=True)
    os.makedirs("visuals/val", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    
    # Training loop
    for epoch in range(start_epoch + 1, num_epochs):
        model.train()
        train_epoch_loss = 0
        train_dice_epoch_loss = 0
        train_dice_epoch_acc = 0
        print(f"Epoch: {epoch}")
        
        for images, masks, ref_texts in tqdm(train_loader, desc="Training"):
            images, masks = images.to(device), masks.to(device)
            images = reshape_tensor(images)
            masks = reshape_tensor(masks)
            
            # Text encoding
            embedded_text = embed_text_batch(ref_texts, ft_model).to(device)
            
            optimizer.zero_grad()
            
            # Forward through frozen encoder
            with torch.no_grad():
                features = model.encoder(images)
            
            # Apply cross-attention to each feature level
            embedded_text = embedded_text.expand(features[0].shape[0], -1, -1)  # all samples share the same text
            for i in range(len(features)):
                features[i] = cross_attns[i](features[i], embedded_text)  # Apply corresponding cross-attention module
            
            # Forward through decoder and segmentation head
            decoder_output = model.decoder(features)
            outputs = model.segmentation_head(decoder_output)
            
            # Compute loss
            bce_loss = criterion(outputs, masks)
            d_acc, d_loss = dice_loss(outputs, masks)
            
            # Combined loss
            loss = bce_loss + d_loss
            loss.backward()
            optimizer.step()
            
            train_epoch_loss += bce_loss.item()
            train_dice_epoch_loss += d_loss.item()
            train_dice_epoch_acc += d_acc.item()
        
        print(f"Epoch [{epoch}/{num_epochs}], BCE Loss: {train_epoch_loss/len(train_loader):.4f}, "
              f"Dice Loss: {train_dice_epoch_loss/len(train_loader):.4f}, "
              f"Dice Acc: {train_dice_epoch_acc/len(train_loader):.4f}")
        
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
                    embedded_text = embed_text_batch(ref_texts, ft_model).to(device)
                    
                    # Forward through encoder
                    features = model.encoder(images)
                    
                    # Apply cross-attention to each feature level
                    embedded_text = embedded_text.expand(features[0].shape[0], -1, -1)
                    for i in range(len(features)):
                        features[i] = cross_attns[i](features[i], embedded_text)
                    
                    # Forward through decoder and segmentation head
                    decoder_output = model.decoder(features)
                    outputs = model.segmentation_head(decoder_output)
                    
                    bce_loss = criterion(outputs, masks)
                    if count % 15 == 0:
                        save_prediction_vs_mask_gif(images, outputs, masks, 
                                                  save_path=f"visuals/val/sample_prediction_{count}_epoch_{epoch}.gif")
                    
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
            
            # Save model and cross-attention modules
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'cross_attn_state_dicts': [attn.state_dict() for attn in cross_attns],
                'epoch': epoch
            }
            torch.save(checkpoint, f"checkpoints/unet_all_layers_cross_attn_{epoch}.pth")
    
    # Save final model
    final_checkpoint = {
        'model_state_dict': model.state_dict(),
        'cross_attn_state_dicts': [attn.state_dict() for attn in cross_attns],
        'epoch': num_epochs
    }
    torch.save(final_checkpoint, "checkpoints/unet_all_layers_cross_attn_final.pth")
    print("Training completed. Final model saved.")

# Main function to set up and run the training
def main():
    # Load FastText model
    fasttext_path = "cc.en.300.bin"  # Assuming it's already downloaded
    ft = load_facebook_model(fasttext_path)
    
    # Set up data loaders (assuming OASISDataset is defined elsewhere)
    from data_loader import OASISDataset
    data_dir = 'oasis-redefined'
    batch_size = 1
    
    train_dataset = OASISDataset(data_dir, 'train')
    val_dataset = OASISDataset(data_dir, 'val')
    test_dataset = OASISDataset(data_dir, 'test')
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Set up model with cross-attention for each encoder layer
    model, cross_attns = setup_model_with_cross_attention()
    
    # Check for previous checkpoints
    checkpoint_path, start_epoch = get_latest_checkpoint("checkpoints")
    
    if checkpoint_path and "all_layers_cross_attn" in checkpoint_path:
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        for i, attn_state_dict in enumerate(checkpoint['cross_attn_state_dicts']):
            cross_attns[i].load_state_dict(attn_state_dict)
        
        start_epoch = checkpoint['epoch']
        print(f"Resuming from epoch {start_epoch}")
    
    # Train the model
    train_model_with_cross_attention(
        model=model,
        cross_attns=cross_attns,
        train_loader=train_loader,
        val_loader=val_loader,
        ft_model=ft,
        num_epochs=500,
        start_epoch=start_epoch
    )

if __name__ == "__main__":
    main()