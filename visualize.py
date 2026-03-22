import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import os


class TransplantVisualizer:
    """Generates deliverables for the positional embedding transplant project."""

    def __init__(self, output_dir="results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_correspondence_map(self, result, save_name="01_correspondences.png"):
        """
        Side-by-side images with colored lines connecting matched patches.
        """
        img_a = np.array(result['image_a'].resize((224, 224)))
        img_b = np.array(result['image_b'].resize((224, 224)))
        grid_a = result['grid_a']
        grid_b = result['grid_b']
        matches = result['matches']
        sims = result['match_similarities']

        fig, ax = plt.subplots(1, 1, figsize=(14, 7))

        # Place images side by side
        combined = np.zeros((224, 224 * 2 + 20, 3), dtype=np.uint8)
        combined[:img_a.shape[0], :img_a.shape[1]] = img_a[:224, :224]
        combined[:img_b.shape[0], 224 + 20:224 + 20 + img_b.shape[1]] = img_b[:224, :224]

        ax.imshow(combined)

        # Draw correspondence lines for top matches (by similarity)
        n_show = min(25, len(matches))
        sorted_matches = sorted(zip(matches, sims), key=lambda x: -x[1])

        cmap = plt.cm.viridis
        for rank, ((idx_a, idx_b), sim) in enumerate(sorted_matches[:n_show]):
            # Patch center coordinates
            row_a, col_a = divmod(idx_a, grid_a[1])
            row_b, col_b = divmod(idx_b, grid_b[1])

            # Scale to 224x224
            ya = (row_a + 0.5) * (224 / grid_a[0])
            xa = (col_a + 0.5) * (224 / grid_a[1])
            yb = (row_b + 0.5) * (224 / grid_b[0])
            xb = (col_b + 0.5) * (224 / grid_b[1]) + 224 + 20

            color = cmap(sim)
            ax.plot([xa, xb], [ya, yb], '-', color=color, linewidth=1.2, alpha=0.7)
            ax.plot(xa, ya, 'o', color=color, markersize=4)
            ax.plot(xb, yb, 'o', color=color, markersize=4)

        ax.set_title(f"Patch Correspondences (top {n_show} by similarity)", fontsize=12)
        ax.axis('off')

        # Colorbar for similarity
        sm = plt.cm.ScalarMappable(
            cmap=cmap,
            norm=plt.Normalize(vmin=min(sims), vmax=max(sims))
        )
        plt.colorbar(sm, ax=ax, fraction=0.02, pad=0.02, label="Cosine Similarity")

        plt.tight_layout()
        return self._save(fig, save_name)

    def plot_similarity_matrix(self, result, save_name="02_similarity_matrix.png"):
        """Heatmap of the full patch-to-patch similarity matrix."""
        fig, ax = plt.subplots(1, 1, figsize=(8, 7))

        im = ax.imshow(result['sim_matrix'], cmap='viridis', aspect='auto')
        ax.set_xlabel("Image B patches", fontsize=11)
        ax.set_ylabel("Image A patches", fontsize=11)
        ax.set_title("Patch-to-Patch Cosine Similarity Matrix", fontsize=12)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.tight_layout()
        return self._save(fig, save_name)

    def plot_attention_comparison(self, result, layer_idx=-1,
                                  save_name="03_attention_comparison.png"):
        """
        Compare attention maps: normal Image A vs transplanted (A content + B positions).

        This is the key deliverable — showing how spatial reasoning changes
        when we alter the positional coordinate system.
        """
        normal_attn = result['normal_a']['attentions']
        transplanted_attn = result['transplanted']['attentions']

        if not normal_attn or not transplanted_attn:
            print("  Warning: no attention maps available.")
            return None

        # Use the specified layer (default: last)
        n_attn = normal_attn[layer_idx].squeeze(0)       # (num_heads, N+1, N+1)
        t_attn = transplanted_attn[layer_idx].squeeze(0)

        num_heads = n_attn.shape[0]
        grid_h, grid_w = result['grid_a']

        # Show mean attention from CLS token to all patches (spatial attention map)
        # CLS is at position 0, patches are 1:
        n_cls_attn = n_attn[:, 0, 1:].numpy()  # (num_heads, N_patches)
        t_cls_attn = t_attn[:, 0, 1:].numpy()

        # Average across heads
        n_mean = n_cls_attn.mean(axis=0).reshape(grid_h, grid_w)
        t_mean = t_cls_attn.mean(axis=0).reshape(grid_h, grid_w)
        diff = t_mean - n_mean

        fig, axes = plt.subplots(1, 4, figsize=(22, 5))

        axes[0].imshow(np.array(result['image_a'].resize((224, 224))))
        axes[0].set_title("Image A (original)", fontsize=11)

        im1 = axes[1].imshow(n_mean, cmap='hot', interpolation='bilinear')
        axes[1].set_title("Normal CLS Attention\n(where A looks)", fontsize=10)
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        im2 = axes[2].imshow(t_mean, cmap='hot', interpolation='bilinear')
        axes[2].set_title("Transplanted CLS Attention\n(A content + B positions)", fontsize=10)
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        im3 = axes[3].imshow(diff, cmap='RdBu_r', interpolation='bilinear')
        axes[3].set_title("Attention Shift\n(transplanted − normal)", fontsize=10)
        plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

        for ax in axes:
            ax.axis('off')

        layer_name = f"Layer {len(normal_attn) + layer_idx}" if layer_idx < 0 else f"Layer {layer_idx}"
        plt.suptitle(
            f"How Positional Transplant Changes Spatial Attention ({layer_name})",
            fontsize=13, fontweight='bold'
        )
        plt.tight_layout()
        return self._save(fig, save_name)

    def plot_per_head_attention(self, result, layer_idx=-1,
                                 save_name="04_per_head_attention.png"):
        """Per-head attention maps: normal vs transplanted, for each head."""
        normal_attn = result['normal_a']['attentions']
        transplanted_attn = result['transplanted']['attentions']

        if not normal_attn or not transplanted_attn:
            return None

        n_attn = normal_attn[layer_idx].squeeze(0)
        t_attn = transplanted_attn[layer_idx].squeeze(0)
        num_heads = n_attn.shape[0]
        grid_h, grid_w = result['grid_a']

        fig, axes = plt.subplots(2, num_heads, figsize=(3.5 * num_heads, 7))
        if num_heads == 1:
            axes = axes.reshape(2, 1)

        for h in range(num_heads):
            n_map = n_attn[h, 0, 1:].numpy().reshape(grid_h, grid_w)
            t_map = t_attn[h, 0, 1:].numpy().reshape(grid_h, grid_w)

            axes[0, h].imshow(n_map, cmap='hot', interpolation='bilinear')
            axes[0, h].set_title(f"Head {h}", fontsize=9)
            axes[0, h].axis('off')

            axes[1, h].imshow(t_map, cmap='hot', interpolation='bilinear')
            axes[1, h].axis('off')

        axes[0, 0].set_ylabel("Normal", fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel("Transplanted", fontsize=11, fontweight='bold')

        plt.suptitle("Per-Head CLS Attention: Normal vs Transplanted", fontsize=13, fontweight='bold')
        plt.tight_layout()
        return self._save(fig, save_name)

    def plot_feature_shift(self, result, shift_data, save_name="05_feature_shift.png"):
        """Visualize how much each patch's features changed after transplant."""
        grid_h, grid_w = result['grid_a']
        shift_map = shift_data['feature_shift'].reshape(grid_h, grid_w)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        axes[0].imshow(np.array(result['image_a'].resize((224, 224))))
        axes[0].set_title("Image A", fontsize=11)
        axes[0].axis('off')

        im = axes[1].imshow(shift_map, cmap='magma', interpolation='bilinear')
        axes[1].set_title(
            f"Feature Shift per Patch\n(mean={shift_data['mean_shift']:.4f}, "
            f"max={shift_data['max_shift']:.4f})",
            fontsize=10
        )
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(np.array(result['image_b'].resize((224, 224))))
        axes[2].set_title("Image B (position source)", fontsize=11)
        axes[2].axis('off')

        plt.suptitle(
            "How Much Does Position Transplant Change Each Patch's Features?",
            fontsize=13, fontweight='bold'
        )
        plt.tight_layout()
        return self._save(fig, save_name)

    def generate_all(self, result, shift_data):
        """Generate all deliverables."""
        print("\nGenerating deliverables...")
        paths = [
            self.plot_correspondence_map(result),
            self.plot_similarity_matrix(result),
            self.plot_attention_comparison(result),
            self.plot_per_head_attention(result),
            self.plot_feature_shift(result, shift_data),
        ]
        paths = [p for p in paths if p is not None]
        print(f"\nAll deliverables saved to: {self.output_dir}/")
        return paths

    def _save(self, fig, name):
        path = os.path.join(self.output_dir, name)
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {path}")
        return path
