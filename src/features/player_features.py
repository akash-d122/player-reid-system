import logging
from typing import Dict, Any, List, Tuple
import numpy as np
import cv2
import torch
import torchvision.transforms as T
from torchvision.models import resnet18
from src.utils.setup_logging import setup_logging
from skimage.feature import hog
import mediapipe as mp

class PlayerFeatureExtractor:
    """
    Extracts multi-modal features (visual, spatial, temporal, pose, texture) for player re-identification.
    Visual: color histogram (HSV/LAB), deep CNN embedding (ResNet18, 512D)
    Texture: LBP, HOG
    Pose: 17 keypoints (mediapipe)
    Spatial: bbox center, area, aspect ratio
    Temporal: velocity vector, motion magnitude
    """
    def __init__(self, device: str = 'cpu') -> None:
        setup_logging()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.device = device
        self.cnn = resnet18(pretrained=True)
        self.cnn.fc = torch.nn.Identity()  # Remove final classification layer
        self.cnn.eval()
        self.cnn.to(self.device)
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((128, 64)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.mp_pose = mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.3)

    def extract_visual_features(self, cropped_image: np.ndarray) -> Dict[str, Any]:
        """
        Extract color histogram and deep CNN embedding from cropped player image.
        Args:
            cropped_image (np.ndarray): Cropped player image (BGR)
        Returns:
            Dict[str, Any]: {'histogram': np.ndarray, 'embedding': np.ndarray}
        """
        # Color histogram (HSV)
        hsv = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        # Deep embedding
        img_tensor = self.transform(cropped_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self.cnn(img_tensor).cpu().numpy().flatten()
        self.logger.debug(f"Visual features: hist shape {hist.shape}, embedding shape {embedding.shape}")
        return {'histogram': hist, 'embedding': embedding}

    def extract_texture_features(self, cropped_image: np.ndarray) -> Dict[str, Any]:
        # Upscale if too small for HOG/LBP
        min_size = 16
        h, w = cropped_image.shape[:2]
        if h < min_size or w < min_size:
            self.logger.warning(f"Upscaling crop from {w}x{h} to {min_size}x{min_size} for texture features.")
            cropped_image = cv2.resize(cropped_image, (max(w, min_size), max(h, min_size)), interpolation=cv2.INTER_LINEAR)
        # LBP
        gray = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)
        lbp = self._lbp(gray)
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(257), density=True)
        # HOG: always resize to fixed size for consistent feature length
        hog_size = (64, 128)
        if cropped_image.shape[1] != hog_size[0] or cropped_image.shape[0] != hog_size[1]:
            self.logger.info(f"Resizing crop from {cropped_image.shape[1]}x{cropped_image.shape[0]} to {hog_size[0]}x{hog_size[1]} for HOG features.")
            hog_img = cv2.resize(cropped_image, hog_size, interpolation=cv2.INTER_LINEAR)
        else:
            hog_img = cropped_image
        hog_feat = hog(
            cv2.cvtColor(hog_img, cv2.COLOR_BGR2GRAY),
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            feature_vector=True
        )
        return {
            'lbp_hist': lbp_hist,
            'hog': hog_feat
        }

    def _lbp(self, img: np.ndarray) -> np.ndarray:
        # Basic LBP implementation
        lbp = np.zeros_like(img)
        for i in range(1, img.shape[0] - 1):
            for j in range(1, img.shape[1] - 1):
                center = img[i, j]
                code = 0
                code |= (img[i-1, j-1] > center) << 7
                code |= (img[i-1, j  ] > center) << 6
                code |= (img[i-1, j+1] > center) << 5
                code |= (img[i,   j+1] > center) << 4
                code |= (img[i+1, j+1] > center) << 3
                code |= (img[i+1, j  ] > center) << 2
                code |= (img[i+1, j-1] > center) << 1
                code |= (img[i,   j-1] > center) << 0
                lbp[i, j] = code
        return lbp

    def extract_pose_features(self, cropped_image: np.ndarray) -> Dict[str, Any]:
        # Use mediapipe to extract 17 keypoints (COCO order)
        img_rgb = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)
        results = self.mp_pose.process(img_rgb)
        keypoints = np.zeros((17, 2), dtype=np.float32)
        if results.pose_landmarks:
            for idx, lm in enumerate(results.pose_landmarks.landmark[:17]):
                keypoints[idx] = [lm.x, lm.y]
        self.logger.debug(f"Pose features: keypoints shape {keypoints.shape}")
        return {'pose_keypoints': keypoints}

    def extract_spatial_features(self, bbox: List[int], frame_metadata: Dict) -> Dict[str, Any]:
        """
        Compute spatial features from bbox and frame metadata.
        Args:
            bbox (List[int]): [x1, y1, x2, y2]
            frame_metadata (Dict): Frame info (e.g., width, height)
        Returns:
            Dict[str, Any]: {'center': (x, y), 'area': float, 'aspect_ratio': float}
        """
        x1, y1, x2, y2 = bbox
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        area = (x2 - x1) * (y2 - y1)
        aspect_ratio = (x2 - x1) / max((y2 - y1), 1)
        self.logger.debug(f"Spatial features: center {center}, area {area}, aspect_ratio {aspect_ratio}")
        return {'center': center, 'area': area, 'aspect_ratio': aspect_ratio}

    def extract_temporal_features(self, previous_positions: List[Tuple[int, int]]) -> Dict[str, Any]:
        """
        Compute velocity vector and motion magnitude from previous positions.
        Args:
            previous_positions (List[Tuple[int, int]]): List of (x, y) positions
        Returns:
            Dict[str, Any]: {'velocity': (vx, vy), 'motion_magnitude': float}
        """
        if len(previous_positions) < 2:
            velocity = (0.0, 0.0)
            magnitude = 0.0
        else:
            dx = previous_positions[-1][0] - previous_positions[-2][0]
            dy = previous_positions[-1][1] - previous_positions[-2][1]
            velocity = (dx, dy)
            magnitude = float(np.hypot(dx, dy))
        self.logger.debug(f"Temporal features: velocity {velocity}, magnitude {magnitude}")
        return {'velocity': velocity, 'motion_magnitude': magnitude}

    def extract_features(self, player_crop: np.ndarray, bbox: List[int], metadata: Dict) -> Dict[str, Any]:
        """
        Extract and merge all features for a player.
        Args:
            player_crop (np.ndarray): Cropped player image (BGR)
            bbox (List[int]): [x1, y1, x2, y2]
            metadata (Dict): Frame and temporal info
        Returns:
            Dict[str, Any]: All features merged
        """
        # Log crop size
        h, w = player_crop.shape[:2]
        self.logger.info(f"Player crop size: width={w}, height={h}, bbox={bbox}")
        features = {}
        features.update(self.extract_visual_features(player_crop))
        features.update(self.extract_texture_features(player_crop))
        features.update(self.extract_pose_features(player_crop))
        features.update(self.extract_spatial_features(bbox, metadata.get('frame', {})))
        # Ensure 'center' is always a numpy array of dtype float32
        if 'center' in features:
            features['center'] = np.array(features['center'], dtype=np.float32)
        features.update(self.extract_temporal_features(metadata.get('previous_positions', [])))
        self.logger.info(f"Extracted features for player: {list(features.keys())}")
        return features

    def extract_features_batch(self, player_crops: List[np.ndarray], bboxes: List[List[int]], metadatas: List[Dict]) -> List[Dict[str, Any]]:
        """
        Batch extract features for a list of player crops.
        Args:
            player_crops (List[np.ndarray]): List of cropped player images (BGR)
            bboxes (List[List[int]]): List of bounding boxes
            metadatas (List[Dict]): List of metadata dicts
        Returns:
            List[Dict[str, Any]]: List of feature dicts
        """
        # Log crop sizes for all players in batch
        for idx, crop in enumerate(player_crops):
            h, w = crop.shape[:2]
            self.logger.info(f"Batch player {idx} crop size: width={w}, height={h}, bbox={bboxes[idx]}")
        # Visual features (CNN) batched
        img_tensors = [self.transform(crop) for crop in player_crops]
        img_batch = torch.stack(img_tensors).to(self.device)
        with torch.no_grad():
            embeddings = self.cnn(img_batch).cpu().numpy()
        features_list = []
        for i, crop in enumerate(player_crops):
            features = {}
            # Visual features
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            features['histogram'] = hist
            features['embedding'] = embeddings[i]
            # Texture
            features.update(self.extract_texture_features(crop))
            # Pose
            features.update(self.extract_pose_features(crop))
            # Spatial
            features.update(self.extract_spatial_features(bboxes[i], metadatas[i].get('frame', {})))
            # Ensure 'center' is always a numpy array of dtype float32
            if 'center' in features:
                features['center'] = np.array(features['center'], dtype=np.float32)
            # Temporal
            features.update(self.extract_temporal_features(metadatas[i].get('previous_positions', [])))
            features_list.append(features)
        self.logger.info(f"Batch extracted features for {len(features_list)} players.")
        return features_list 