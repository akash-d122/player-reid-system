import logging
from typing import List, Dict, Any, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import yaml
from pathlib import Path
from src.utils.setup_logging import setup_logging

class PlayerMatcher:
    """
    Hierarchical multi-stage matcher for player correspondence across two frames/cameras.
    Stage 1: Coarse spatial-temporal filtering
    Stage 2: Fine visual+texture+pose matching
    Stage 3: Consistency verification
    """
    def __init__(self, config_path: str = 'configs/config.yaml') -> None:
        setup_logging()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = self._load_config(config_path)
        self.spatial_weight = self.config['features'].get('spatial_weight', 0.2)
        self.visual_weight = self.config['features'].get('visual_weight', 0.4)
        self.texture_weight = self.config['features'].get('texture_weight', 0.2)
        self.pose_weight = self.config['features'].get('pose_weight', 0.2)
        self.max_distance = self.config['matching'].get('max_distance', 0.7)
        self.coarse_distance = self.config['matching'].get('coarse_distance', 100)

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def match_players(self, players_cam1: List[Dict[str, Any]], players_cam2: List[Dict[str, Any]]) -> List[Tuple[int, int, float]]:
        if not players_cam1 or not players_cam2:
            return []
        # === Stage 1: Coarse spatial-temporal filtering ===
        centers1 = np.array([p['center'] for p in players_cam1])
        centers2 = np.array([p['center'] for p in players_cam2])
        spatial_dists = cdist(centers1, centers2, metric='euclidean')
        # Temporal: velocity vector difference
        vels1 = np.array([p.get('velocity', (0, 0)) for p in players_cam1])
        vels2 = np.array([p.get('velocity', (0, 0)) for p in players_cam2])
        temporal_dists = cdist(vels1, vels2, metric='euclidean')
        # Coarse mask: spatial and temporal
        coarse_mask = (spatial_dists < self.coarse_distance) & (temporal_dists < self.coarse_distance)
        self.logger.debug(f"Stage 1: spatial_dists\n{spatial_dists}\ntemporal_dists\n{temporal_dists}\ncoarse_mask\n{coarse_mask}")
        # === Stage 2: Fine visual+texture+pose matching ===
        # Log feature shapes for debugging
        try:
            emb1_list = [p['embedding'] for p in players_cam1]
            emb2_list = [p['embedding'] for p in players_cam2]
            lbp1_list = [p['lbp_hist'] for p in players_cam1]
            lbp2_list = [p['lbp_hist'] for p in players_cam2]
            hog1_list = [p['hog'] for p in players_cam1]
            hog2_list = [p['hog'] for p in players_cam2]
            pose1_list = [p['pose_keypoints'].flatten() for p in players_cam1]
            pose2_list = [p['pose_keypoints'].flatten() for p in players_cam2]
            self.logger.info(f"emb1 shape: {[np.shape(e) for e in emb1_list]}, emb2 shape: {[np.shape(e) for e in emb2_list]}")
            self.logger.info(f"lbp1 shape: {[np.shape(l) for l in lbp1_list]}, lbp2 shape: {[np.shape(l) for l in lbp2_list]}")
            self.logger.info(f"hog1 shape: {[np.shape(h) for h in hog1_list]}, hog2 shape: {[np.shape(h) for h in hog2_list]}")
            self.logger.info(f"pose1 shape: {[np.shape(p) for p in pose1_list]}, pose2 shape: {[np.shape(p) for p in pose2_list]}")
            # Check for empty or mismatched shapes
            feature_lengths = [len(emb1_list), len(emb2_list), len(lbp1_list), len(lbp2_list), len(hog1_list), len(hog2_list), len(pose1_list), len(pose2_list)]
            if any(l == 0 for l in feature_lengths):
                self.logger.error(f"One or more feature lists are empty: {feature_lengths}")
                return []
            # Check for shape mismatches
            emb1_shapes = set([np.shape(e) for e in emb1_list])
            emb2_shapes = set([np.shape(e) for e in emb2_list])
            lbp1_shapes = set([np.shape(l) for l in lbp1_list])
            lbp2_shapes = set([np.shape(l) for l in lbp2_list])
            hog1_shapes = set([np.shape(h) for h in hog1_list])
            hog2_shapes = set([np.shape(h) for h in hog2_list])
            pose1_shapes = set([np.shape(p) for p in pose1_list])
            pose2_shapes = set([np.shape(p) for p in pose2_list])
            if len(emb1_shapes) > 1 or len(emb2_shapes) > 1 or len(lbp1_shapes) > 1 or len(lbp2_shapes) > 1 or len(hog1_shapes) > 1 or len(hog2_shapes) > 1 or len(pose1_shapes) > 1 or len(pose2_shapes) > 1:
                self.logger.error(f"Feature shape mismatch: emb1 {emb1_shapes}, emb2 {emb2_shapes}, lbp1 {lbp1_shapes}, lbp2 {lbp2_shapes}, hog1 {hog1_shapes}, hog2 {hog2_shapes}, pose1 {pose1_shapes}, pose2 {pose2_shapes}")
                return []
            # Proceed with stacking
            emb1 = np.stack(emb1_list)
            emb2 = np.stack(emb2_list)
            emb1_norm = emb1 / (np.linalg.norm(emb1, axis=1, keepdims=True) + 1e-8)
            emb2_norm = emb2 / (np.linalg.norm(emb2, axis=1, keepdims=True) + 1e-8)
            visual_dists = 1 - np.dot(emb1_norm, emb2_norm.T)
            # LBP
            lbp1 = np.stack(lbp1_list)
            lbp2 = np.stack(lbp2_list)
            lbp_dists = cdist(lbp1, lbp2, metric='chi2') if hasattr(cdist, 'chi2') else cdist(lbp1, lbp2)
            # HOG
            hog1 = np.stack(hog1_list)
            hog2 = np.stack(hog2_list)
            hog_dists = cdist(hog1, hog2)
            # Pose
            pose1 = np.stack(pose1_list)
            pose2 = np.stack(pose2_list)
            pose_dists = cdist(pose1, pose2)
        except Exception as e:
            self.logger.error(f"Exception during feature stacking or distance computation: {e}")
            return []
        # Combine texture
        texture_dists = 0.5 * lbp_dists + 0.5 * hog_dists
        # Combine all fine distances
        cost_matrix = (
            self.spatial_weight * spatial_dists +
            self.visual_weight * visual_dists +
            self.texture_weight * texture_dists +
            self.pose_weight * pose_dists
        )
        # Mask out coarse-filtered pairs
        cost_matrix[~coarse_mask] = 1e6
        self.logger.info(f"Stage 2: Combined cost matrix\n{cost_matrix}")
        # === Stage 3: Consistency verification ===
        # Normalize cost matrix for confidence scoring
        min_cost = np.min(cost_matrix)
        max_cost = np.max(cost_matrix[cost_matrix < 1e6]) if np.any(cost_matrix < 1e6) else 1.0
        norm_cost_matrix = (cost_matrix - min_cost) / (max_cost - min_cost + 1e-8)
        # Adaptive threshold: mean + std of valid costs
        valid_costs = cost_matrix[cost_matrix < 1e6]
        adaptive_thresh = np.mean(valid_costs) + 0.5 * np.std(valid_costs)
        self.logger.info(f"Adaptive match threshold: {adaptive_thresh:.3f}")
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches = []
        for i, j in zip(row_ind, col_ind):
            cost = cost_matrix[i, j]
            confidence = 1.0 - norm_cost_matrix[i, j]
            if cost < adaptive_thresh:
                # Mutual best check
                if np.argmin(cost_matrix[:, j]) == i and np.argmin(cost_matrix[i, :]) == j:
                    matches.append((i, j, float(confidence)))
        self.logger.info(f"Stage 3: Final matches: {matches}")
        # After matches are computed, convert all indices and scores to native types
        safe_matches = []
        for m in matches:
            try:
                idx1 = int(m[0])
                idx2 = int(m[1])
                score = float(m[2])
                safe_matches.append((idx1, idx2, score))
            except Exception as e:
                self.logger.error(f"Failed to convert match tuple {m}: {e}. Skipping.")
        return safe_matches 