import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoImageProcessor
from PIL import Image
import numpy as np


class ViTPositionalExtractor:
    """
    Extracts patch tokens and positional embeddings from a frozen DINOv2 ViT.

    Key structural property: ViT adds learned positional embeddings to each
    patch token BEFORE the transformer layers. These encode spatial location
    and are fully separable from content. We can:
    1. Extract them independently
    2. Swap them between images
    3. Feed the hybrid (Image A's content + Image B's positions) through
       the transformer to observe how spatial reasoning changes.

    This is model surgery on the transformer's internal coordinate system.
    """

    def __init__(self, model_name="facebook/dinov2-small"):
        print(f"Loading DINOv2: {model_name}")

        if torch.backends.mps.is_available():
            self.device = torch.device('mps')
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        print(f"Using device: {self.device}")

        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        for param in self.model.parameters():
            param.requires_grad_(False)

        self.patch_size = self.model.config.patch_size          # 14 for DINOv2
        self.hidden_dim = self.model.config.hidden_size         # 384 for dinov2-small
        self.num_heads = self.model.config.num_attention_heads  # 6 for dinov2-small

        print(f"  Patch size: {self.patch_size}")
        print(f"  Hidden dim: {self.hidden_dim}")
        print(f"  Attention heads: {self.num_heads}")

    def load_image(self, image_path):
        """Load and preprocess image, ensuring dimensions are multiples of patch_size."""
        img = Image.open(image_path).convert('RGB')
        w, h = img.size
        new_w = w - (w % self.patch_size)
        new_h = h - (h % self.patch_size)
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        inputs = self.processor(
            images=img, return_tensors="pt",
            do_resize=False, do_center_crop=False
        )
        pixel_values = inputs['pixel_values'].to(self.device)

        grid_h = new_h // self.patch_size
        grid_w = new_w // self.patch_size

        return img, pixel_values, (grid_h, grid_w)

    def extract_patch_tokens(self, pixel_values):
        """
        Extract raw patch tokens (content only, before positional embedding).

        Returns:
            patch_tokens: (1, num_patches, hidden_dim) — content only
        """
        embeddings = self.model.embeddings

        # Patch embedding: Conv2d projects image patches to hidden_dim
        patch_embeds = embeddings.patch_embeddings(pixel_values)  # (1, N, hidden_dim)

        return patch_embeds

    def get_positional_embeddings(self, num_patches):
        """
        Get the learned positional embeddings for the given number of patches.

        Returns:
            pos_embed: (1, num_patches+1, hidden_dim) — includes CLS position
        """
        embeddings = self.model.embeddings
        pos_embed = embeddings.position_embeddings  # (1, max_patches+1, hidden_dim)

        # DINOv2 may interpolate positional embeddings for non-standard sizes
        # For standard 518x518 input: 37x37 = 1369 patches
        if num_patches + 1 > pos_embed.shape[1]:
            return self._interpolate_pos_embed(pos_embed, num_patches + 1).detach()
        else:
            return pos_embed[:, :num_patches + 1, :].detach()

    def forward_with_custom_positions(self, pixel_values, positional_embeddings,
                                       grid_size, output_attentions=True):
        """
        Run the transformer layers with custom positional embeddings.

        This is the core surgical operation: we inject arbitrary positions
        into the transformer's spatial coordinate system by temporarily monkey-patching
        the DINOv2 positional embedding logic.
        """
        # Save original states
        orig_pos = self.model.embeddings.position_embeddings
        orig_interp = self.model.embeddings.interpolate_pos_encoding

        try:
            # Overwrite the base tensor
            self.model.embeddings.position_embeddings = torch.nn.Parameter(positional_embeddings)
            
            # Monkey-patch the interpolation function so it blindly returns our transplanted tensor,
            # bypassing any resize logic that would erase the transplant.
            self.model.embeddings.interpolate_pos_encoding = lambda emb, h, w: positional_embeddings
            
            # Run the standard forward pass through the monkey-patched model.
            # This legally triggers all Hugging Face attention hooks.
            result = self.standard_forward(pixel_values, output_attentions=output_attentions)
            
        finally:
            # Safely restore original engine state
            self.model.embeddings.position_embeddings = orig_pos
            self.model.embeddings.interpolate_pos_encoding = orig_interp

        result['grid_size'] = grid_size
        return result

    def standard_forward(self, pixel_values, output_attentions=True):
        """Normal forward pass (no surgery), returns features + attention maps."""
        with torch.no_grad():
            outputs = self.model(
                pixel_values,
                output_attentions=output_attentions
            )

        attentions = []
        if output_attentions and outputs.attentions:
            attentions = [a.detach().cpu() for a in outputs.attentions]

        return {
            'last_hidden_state': outputs.last_hidden_state.detach().cpu(),
            'cls_token': outputs.last_hidden_state[:, 0, :].detach().cpu(),
            'patch_features': outputs.last_hidden_state[:, 1:, :].detach().cpu(),
            'attentions': attentions,
        }

    def _interpolate_pos_embed(self, pos_embed, target_len):
        """Interpolate positional embeddings to match target sequence length."""
        cls_pos = pos_embed[:, :1, :]
        patch_pos = pos_embed[:, 1:, :]

        current_len = patch_pos.shape[1]
        if current_len == target_len - 1:
            return pos_embed

        # Simple linear interpolation along the sequence dimension
        patch_pos = patch_pos.permute(0, 2, 1)  # (1, hidden_dim, N)
        patch_pos = F.interpolate(
            patch_pos, size=target_len - 1, mode='linear', align_corners=False
        )
        patch_pos = patch_pos.permute(0, 2, 1)  # (1, target_len-1, hidden_dim)

        return torch.cat([cls_pos, patch_pos], dim=1)


if __name__ == "__main__":
    extractor = ViTPositionalExtractor()
    print("\nViT positional extractor initialized successfully.")
