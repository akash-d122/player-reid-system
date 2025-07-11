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

    def _validate_numeric_array(self, arr: np.ndarray, expected_dtype: np.dtype) -> np.ndarray:
        """Validate and convert array to expected numeric dtype."""
        if not isinstance(arr, np.ndarray):
            arr = np.array(arr, dtype=expected_dtype)
        elif arr.dtype != expected_dtype:
            arr = arr.astype(expected_dtype)
        return arr

    def extract_spatial_features(self, bbox: List[int], frame_metadata: Dict) -> Dict[str, Any]:
        """
        Compute spatial features from bbox and frame metadata.
        Args:
            bbox (List[int]): [x1, y1, x2, y2]
            frame_metadata (Dict): Frame info (e.g., width, height)
        Returns:
            Dict[str, Any]: {'center': np.ndarray(x, y), 'area': float, 'aspect_ratio': float}
        """
        try:
            # Validate bbox input
            if not isinstance(bbox, (list, np.ndarray)) or len(bbox) != 4:
                raise ValueError(f"Invalid bbox format: expected list/array of 4 values, got {type(bbox)} with length {len(bbox) if hasattr(bbox, '__len__') else 'N/A'}")

            # Convert bbox to numpy array with float32 dtype
            try:
                bbox_array = self._validate_numeric_array(bbox, np.float32)
                if not np.all(np.isfinite(bbox_array)):
                    raise ValueError(f"Invalid bbox values: contains non-finite numbers {bbox_array}")
                x1, y1, x2, y2 = bbox_array
            except Exception as e:
                self.logger.error(f"Error validating bbox: {e}")
                raise
            # Calculate center using numpy operations
            center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
            
            # Validate center coordinates
            if not np.all(np.isfinite(center)):
                raise ValueError(f"Invalid center coordinates: {center}")
            
            # Ensure correct shape and dtype
            if center.shape != (2,):
                raise ValueError(f"Invalid center shape: {center.shape}, expected (2,)")
            center = self._validate_numeric_array(center, np.float32)
                
            # Calculate dimensions using numpy operations
            dimensions = np.array([x2 - x1, y2 - y1], dtype=np.float32)
            if np.any(dimensions <= 0):
                raise ValueError(f"Invalid bbox dimensions: width={dimensions[0]}, height={dimensions[1]}")
            
            # Calculate area and aspect ratio using numpy
            area = np.prod(dimensions, dtype=np.float32)
            aspect_ratio = dimensions[0] / np.maximum(dimensions[1], np.float32(1.0))
            
            self.logger.debug(f"Spatial features: center {center}, dtype={center.dtype}, shape={center.shape}, area {area}, aspect_ratio {aspect_ratio}")
            return {'center': center, 'area': area, 'aspect_ratio': aspect_ratio}
        except Exception as e:
            self.logger.error(f"Error in extract_spatial_features: {e}. Using default values.")
            return {
                'center': np.array([0.0, 0.0], dtype=np.float32),
                'area': 0.0,
                'aspect_ratio': 1.0
            }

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
        try:
            # Log crop size
            h, w = player_crop.shape[:2]
            self.logger.info(f"Player crop size: width={w}, height={h}, bbox={bbox}")
            
            features = {}
            
            # Extract all features
            try:
                features.update(self.extract_visual_features(player_crop))
            except Exception as e:
                self.logger.error(f"Error extracting visual features: {e}")
                features['histogram'] = np.zeros(512, dtype=np.float32)
                features['embedding'] = np.zeros(512, dtype=np.float32)
                
            try:
                features.update(self.extract_texture_features(player_crop))
            except Exception as e:
                self.logger.error(f"Error extracting texture features: {e}")
                features['lbp_hist'] = np.zeros(256, dtype=np.float32)
                features['hog'] = np.zeros(3780, dtype=np.float32)
                
            try:
                features.update(self.extract_pose_features(player_crop))
            except Exception as e:
                self.logger.error(f"Error extracting pose features: {e}")
                features['pose_keypoints'] = np.zeros((17, 2), dtype=np.float32)
                
            try:
                spatial_features = self.extract_spatial_features(bbox, metadata.get('frame', {}))
                features.update(spatial_features)
            except Exception as e:
                self.logger.error(f"Error extracting spatial features: {e}")
                features['center'] = np.array([0.0, 0.0], dtype=np.float32)
                features['area'] = 0.0
                features['aspect_ratio'] = 1.0
                
            try:
                features.update(self.extract_temporal_features(metadata.get('previous_positions', [])))
            except Exception as e:
                self.logger.error(f"Error extracting temporal features: {e}")
                features['velocity'] = (0.0, 0.0)
                features['motion_magnitude'] = 0.0
            
            # Double-check center is float32 array with correct shape
            if 'center' in features:
                center = features['center']
                # Check for string type
                if isinstance(center, (str, bytes)):
                    self.logger.error(f"Center is string/bytes: {center} - Replacing with zeros.")
                    center = np.array([0.0, 0.0], dtype=np.float32)
                # Check for string/object dtype
                elif isinstance(center, np.ndarray) and center.dtype.kind in {'U', 'S', 'O'}:
                    self.logger.error(f"Center has string/object dtype: {center} - Replacing with zeros.")
                    center = np.array([0.0, 0.0], dtype=np.float32)
                # Force conversion to float32
                if not isinstance(center, np.ndarray) or center.dtype != np.float32:
                    self.logger.warning(f"Center is not float32 array: {center}, type={type(center)}, dtype={getattr(center, 'dtype', None)} - Converting.")
                    center = np.array(center, dtype=np.float32)
                # Check shape
                if center.shape != (2,):
                    self.logger.error(f"Center has invalid shape: {center.shape} - Replacing with zeros.")
                    center = np.array([0.0, 0.0], dtype=np.float32)
                # Check for NaN/Inf
                if np.any(np.isnan(center)) or np.any(np.isinf(center)):
                    self.logger.error(f"Center contains NaN/Inf: {center} - Replacing with zeros.")
                    center = np.array([0.0, 0.0], dtype=np.float32)
                # Update the features dict with validated center
                features['center'] = center
                self.logger.debug(f"Final center: {center}, dtype={center.dtype}, shape={center.shape}")
            
            self.logger.info(f"Extracted features for player: {list(features.keys())}")
            return features
        except Exception as e:
            self.logger.error(f"Error in extract_features: {e}. Using default values.")
            # Return minimal valid features to avoid breaking the pipeline
            return {
                'center': np.array([0.0, 0.0], dtype=np.float32),
                'histogram': np.zeros(512, dtype=np.float32),
                'embedding': np.zeros(512, dtype=np.float32),
                'area': 0.0,
                'aspect_ratio': 1.0
            }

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
        try:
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
                try:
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
                    spatial_features = self.extract_spatial_features(bboxes[i], metadatas[i].get('frame', {}))
                    features.update(spatial_features)
                    
                    # Double-check center is float32 array with correct shape
                    if 'center' in features:
                        center = features['center']
                        # Check for string type
                        if isinstance(center, (str, bytes)):
                            self.logger.error(f"Player {i} center is string/bytes: {center} - Replacing with zeros.")
                            center = np.array([0.0, 0.0], dtype=np.float32)
                        # Check for string/object dtype
                        elif isinstance(center, np.ndarray) and center.dtype.kind in {'U', 'S', 'O'}:
                            self.logger.error(f"Player {i} center has string/object dtype: {center} - Replacing with zeros.")
                            center = np.array([0.0, 0.0], dtype=np.float32)
                        # Force conversion to float32
                        if not isinstance(center, np.ndarray) or center.dtype != np.float32:
                            self.logger.warning(f"Player {i} center is not float32 array: {center}, type={type(center)}, dtype={getattr(center, 'dtype', None)} - Converting.")
                            center = np.array(center, dtype=np.float32)
                        # Check shape
                        if center.shape != (2,):
                            self.logger.error(f"Player {i} center has invalid shape: {center.shape} - Replacing with zeros.")
                            center = np.array([0.0, 0.0], dtype=np.float32)
                        # Check for NaN/Inf
                        if np.any(np.isnan(center)) or np.any(np.isinf(center)):
                            self.logger.error(f"Player {i} center contains NaN/Inf: {center} - Replacing with zeros.")
                            center = np.array([0.0, 0.0], dtype=np.float32)
                        # Update the features dict with validated center
                        features['center'] = center
                        self.logger.debug(f"Player {i} final center: {center}, dtype={center.dtype}, shape={center.shape}")
                    
                    # Temporal
                    features.update(self.extract_temporal_features(metadatas[i].get('previous_positions', [])))
                    features_list.append(features)
                except Exception as e:
                    self.logger.error(f"Error processing player {i}: {e}. Skipping.")
                    # Add a placeholder with valid center to avoid breaking the pipeline
                    features_list.append({
                        'center': np.array([0.0, 0.0], dtype=np.float32),
                        'histogram': np.zeros(512, dtype=np.float32),
                        'embedding': np.zeros(512, dtype=np.float32)
                    })
            
            self.logger.info(f"Batch extracted features for {len(features_list)} players.")
            return features_list
        except Exception as e:
            self.logger.error(f"Error in extract_features_batch: {e}")
            # Return empty list to avoid breaking the pipeline
            return []