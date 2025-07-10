import cv2
import os
from pathlib import Path
from src.detection import PlayerDetector
from src.utils.setup_logging import setup_logging

import logging

def main():
    """
    Run player detection on a test video and save annotated frames to experiments/.
    """
    setup_logging()
    logger = logging.getLogger("run_detection")
    config_path = Path("configs/config.yaml")
    weights_path = Path("weights/yolov11.pt")  # Update with your actual weights path
    video_path = Path("test_video.mp4")        # Update with your test video path
    output_dir = Path("experiments/annotated_frames")
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = PlayerDetector(config_path, weights_path)

    cap = cv2.VideoCapture(str(video_path))
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.detect(frame)
        annotated = detector.annotate(frame, detections)
        out_path = output_dir / f"frame_{frame_idx:05d}.jpg"
        cv2.imwrite(str(out_path), annotated)
        logger.info(f"Saved annotated frame {out_path}")
        frame_idx += 1
    cap.release()
    logger.info(f"Detection complete. {frame_idx} frames processed.")

if __name__ == "__main__":
    main() 