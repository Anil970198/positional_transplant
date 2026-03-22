import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


class CorrespondenceAnalyzer:
    """
    Finds correspondences between two images using patch token similarity,
    then performs positional embedding transplant to observe how the ViT's
    spatial reasoning changes.

    The core insight: ViT positional embeddings are a separable spatial
    coordinate system. By transplanting Image B's positions onto Image A's
    content, we make the transformer "believe" that Image A has Image B's
    geometry — revealing how much the model relies on positional vs content
    information.
    """

    def __init__(self, extractor):
        self.extractor = extractor

    def compute_correspondence(self, features_a, features_b, method='hungarian'):
        """
        Find patch-level correspondences between two images.

        Args:
            features_a: (N, D) patch features from Image A
            features_b: (M, D) patch features from Image B
            method: 'hungarian' for optimal 1-to-1 matching,
                    'greedy' for simple argmax matching

        Returns:
            matches: list of (idx_a, idx_b) pairs
            cost_matrix: (N, M) cosine similarity matrix
        """
        # Normalize features
        fa = features_a / np.linalg.norm(features_a, axis=1, keepdims=True)
        fb = features_b / np.linalg.norm(features_b, axis=1, keepdims=True)

        # Cosine similarity matrix
        sim_matrix = fa @ fb.T  # (N, M)

        if method == 'hungarian':
            # Hungarian algorithm for optimal 1-to-1 assignment
            # It minimizes cost, so we negate similarity
            cost = -sim_matrix
            row_ind, col_ind = linear_sum_assignment(cost)
            matches = list(zip(row_ind.tolist(), col_ind.tolist()))
        else:
            # Greedy: each patch in A matches its most similar patch in B
            col_ind = np.argmax(sim_matrix, axis=1)
            matches = [(i, int(col_ind[i])) for i in range(len(col_ind))]

        return matches, sim_matrix

    def transplant_positions(self, image_path_a, image_path_b):
        """
        The core experiment:
        1. Extract content tokens from Image A
        2. Extract positional embeddings from Image B (based on correspondences)
        3. Run the transformer with A's content + B's transplanted positions
        4. Compare attention maps: normal vs transplanted

        Returns:
            dict with all intermediate and final results
        """
        ext = self.extractor

        # --- Extract from both images ---
        print("  Extracting features from Image A...")
        img_a, pv_a, grid_a = ext.load_image(image_path_a)
        content_a = ext.extract_patch_tokens(pv_a)       # (1, N_a, D)
        normal_a = ext.standard_forward(pv_a)              # normal forward

        print("  Extracting features from Image B...")
        img_b, pv_b, grid_b = ext.load_image(image_path_b)
        content_b = ext.extract_patch_tokens(pv_b)
        normal_b = ext.standard_forward(pv_b)

        # --- For correspondence, we need both images at the same resolution ---
        # Use the normal forward's patch features (post-transformer, richer)
        feat_a = normal_a['patch_features'].squeeze(0).numpy()  # (N_a, D)
        feat_b = normal_b['patch_features'].squeeze(0).numpy()  # (N_b, D)

        # If patch counts differ, resize Image B to match Image A's grid
        n_a = feat_a.shape[0]
        n_b = feat_b.shape[0]

        print(f"  Image A patches: {n_a} ({grid_a[0]}x{grid_a[1]})")
        print(f"  Image B patches: {n_b} ({grid_b[0]}x{grid_b[1]})")

        # --- Compute correspondences ---
        print("  Computing patch correspondences (Hungarian algorithm)...")
        if n_a == n_b:
            matches, sim_matrix = self.compute_correspondence(feat_a, feat_b, method='hungarian')
        else:
            # Greedy matching when patch counts differ
            matches, sim_matrix = self.compute_correspondence(feat_a, feat_b, method='greedy')

        print(f"  Found {len(matches)} correspondences")
        match_sims = [sim_matrix[a, b] for a, b in matches]
        print(f"  Mean match similarity: {np.mean(match_sims):.4f}")

        # --- Build transplanted positional embeddings ---
        print("  Performing positional embedding transplant...")
        pos_a = ext.get_positional_embeddings(n_a).to(ext.device)  # (1, N_a+1, D)
        pos_b = ext.get_positional_embeddings(n_b).to(ext.device)  # (1, N_b+1, D)

        # Create new positional embeddings:
        # CLS position stays from A, but each patch position comes from
        # the corresponding patch's position in B
        transplanted_pos = pos_a.clone()
        for idx_a, idx_b in matches:
            # +1 because position 0 is CLS token
            if idx_b + 1 < pos_b.shape[1]:
                transplanted_pos[0, idx_a + 1, :] = pos_b[0, idx_b + 1, :]

        print("  Forward pass with transplanted positions...")
        transplanted_result = ext.forward_with_custom_positions(
            pv_a, transplanted_pos, grid_a
        )

        return {
            'image_a': img_a,
            'image_b': img_b,
            'grid_a': grid_a,
            'grid_b': grid_b,
            'matches': matches,
            'sim_matrix': sim_matrix,
            'normal_a': normal_a,
            'normal_b': normal_b,
            'transplanted': transplanted_result,
            'match_similarities': match_sims,
        }

    def compute_feature_shift(self, result):
        """
        Quantify how much the transplant changed the features.

        Compares:
        - Normal Image A features vs Transplanted features
        - Measures the cosine distance shift per patch
        """
        normal_feats = result['normal_a']['patch_features'].squeeze(0).numpy()
        transplanted_feats = result['transplanted']['patch_features'].squeeze(0).numpy()

        # Per-patch cosine similarity between normal and transplanted
        n_norm = normal_feats / (np.linalg.norm(normal_feats, axis=1, keepdims=True) + 1e-8)
        t_norm = transplanted_feats / (np.linalg.norm(transplanted_feats, axis=1, keepdims=True) + 1e-8)

        per_patch_sim = np.sum(n_norm * t_norm, axis=1)  # (N,)

        # Feature shift = 1 - cosine_similarity (0 = no change, 1 = max change)
        feature_shift = 1.0 - per_patch_sim

        return {
            'per_patch_similarity': per_patch_sim,
            'feature_shift': feature_shift,
            'mean_shift': float(np.mean(feature_shift)),
            'max_shift': float(np.max(feature_shift)),
        }
