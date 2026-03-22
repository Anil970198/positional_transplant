"""
Image Correspondence via Positional Embedding Transplant in ViT
================================================================

Exploits the separability of positional embeddings in Vision Transformers.
By transplanting Image B's positional embeddings onto Image A's content
tokens, we make the transformer "believe" that Image A has Image B's
spatial geometry — revealing how the model's spatial reasoning is
governed by its internal coordinate system.

Usage:
    python main.py <image_a> <image_b> [--output_dir results]

Example:
    python main.py dog1.jpg dog2.jpg --output_dir results

Notes:
    - Both images should be of the same object category for meaningful
      correspondences (e.g., two dogs, two chairs, two faces)
    - Uses DINOv2-small (free, ~85MB download from HuggingFace)
    - No training, no fine-tuning — purely structural intervention
"""

import argparse
from PIL import Image

from extractor import ViTPositionalExtractor
from analysis import CorrespondenceAnalyzer
from visualize import TransplantVisualizer


def main():
    parser = argparse.ArgumentParser(
        description="Positional embedding transplant between two images"
    )
    parser.add_argument("image_a", type=str, help="Path to Image A (content source)")
    parser.add_argument("image_b", type=str, help="Path to Image B (position source)")
    parser.add_argument(
        "--output_dir", type=str, default="results",
        help="Directory for output visualizations (default: results)"
    )
    args = parser.parse_args()

    # --- Step 1: Load model ---
    print("=" * 60)
    print("  ViT Positional Embedding Transplant")
    print("=" * 60)
    extractor = ViTPositionalExtractor()

    # --- Step 2: Run transplant experiment ---
    print(f"\nImage A (content): {args.image_a}")
    print(f"Image B (positions): {args.image_b}")

    analyzer = CorrespondenceAnalyzer(extractor)
    print("\nRunning positional transplant experiment...")
    result = analyzer.transplant_positions(args.image_a, args.image_b)

    # --- Step 3: Quantify feature shift ---
    print("\nQuantifying feature shift...")
    shift_data = analyzer.compute_feature_shift(result)
    print(f"  Mean feature shift: {shift_data['mean_shift']:.4f}")
    print(f"  Max feature shift:  {shift_data['max_shift']:.4f}")

    # --- Step 4: Generate deliverables ---
    viz = TransplantVisualizer(output_dir=args.output_dir)
    viz.generate_all(result, shift_data)

    print("\nDone.")


if __name__ == "__main__":
    main()
