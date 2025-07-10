import logging
from typing import List, Dict, Any, Optional, Union
import cv2
import numpy as np
import yaml
from pathlib import Path
from src.utils.setup_logging import setup_logging
from ultralytics import YOLO

class PlayerDetector:
    """
    PlayerDetector uses YOLOv11 to detect players in video frames.
    Loads model and hyperparameters from config, runs detection, and annotates frames.
    """
    def __init__(self, config_path: Union[str, Path], weights_path: Union[str, Path], device: Optional[str] = None) -> None:
        setup_logging()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = self._load_config(config_path)
        self.device = device or "cpu"
        self.model = self._load_model(weights_path)
        self.class_names = self.config.get('detection', {}).get('class_names', ['player'])
        self.conf_threshold = self.config['detection'].get('confidence_threshold', 0.5)
        self.nms_threshold = self.config['detection'].get('nms_threshold', 0.4)

    def _load_config(self, config_path: Union[str, Path]) -> dict:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config

    def _load_model(self, weights_path: Union[str, Path]):
        try:
            model = YOLO(str(weights_path))
            self.logger.info(f"Loaded YOLOv11 model from {weights_path} on {self.device}.")
            return model
        except Exception as e:
            self.logger.error(f"Failed to load YOLOv11 model: {e}")
            raise

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run detection on a single frame.
        Args:
            frame (np.ndarray): Input image (BGR).
        Returns:
            List[Dict]: List of detection dicts.
        """
        results = self.model(frame[..., ::-1])  # BGR to RGB
        detections = []
        for r in results:
            if not hasattr(r, 'boxes'):
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                class_id = int(box.cls[0]) if hasattr(box, 'cls') else 0
                label = self.class_names[class_id] if class_id < len(self.class_names) else str(class_id)
                if conf < self.conf_threshold:
                    continue
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "class_id": class_id,
                    "label": label
                })
        self.logger.info(f"Detected {len(detections)} player(s) in frame.")
        return detections

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict[str, Any]]]:
        return [self.detect(frame) for frame in frames]

    def annotate(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['label']} {det['confidence']:.2f}"
            color = (0, 255, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        return annotated 