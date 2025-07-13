import cv2
import numpy as np
from pathlib import Path
import logging
import yaml
from tqdm import tqdm
import torch
import sys
import traceback

# Add the project root to the Python path
sys.path.append(str(Path(__file__).parent.parent))

from src.detection import PlayerDetector
from src.features import PlayerFeatureExtractor
from src.matching import PlayerMatcher
from src.tracking import PlayerTracker
from src.utils.setup_logging import setup_logging
from src.eval.evaluator import Evaluator
from src.eval.ground_truth_loader import GroundTruthLoader
from src.eval.visualization import MOTVisualizer

# === Assignment Option Selection ===
# Set these variables to switch between assignment options:
# Option 1: Cross-Camera Mapping
video_path_cam1 = Path("tacticam.mp4")
video_path_cam2 = Path("broadcast.mp4")
# Option 2: Single-Feed ReID
video_path_single = Path("15sec_input_720p.mp4")
# Set this flag to True for Option 1, False for Option 2
USE_CROSS_CAMERA = True

def annotate_tracks(frame, detections, tracks, color=(0, 255, 0)):
    annotated = frame.copy()
    for det, track in zip(detections, tracks):
        x, y = map(int, det['center'])
        track_id = track['track_id']
        conf = track.get('confidence', 1.0)
        cv2.circle(annotated, (x, y), 8, color, 2)
        cv2.putText(annotated, f"ID:{track_id} ({conf:.2f})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return annotated

def main():
    setup_logging()
    logger = logging.getLogger("run_pipeline")
    config_path = Path("configs/config.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    weights_path = Path("weights/yolov11.pt")
    output_dir = Path("experiments/annotated_pipeline_frames")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    detector = PlayerDetector(config_path, weights_path, device=device)
    extractor = PlayerFeatureExtractor(device=device)
    matcher = PlayerMatcher(config_path)
    tracker = PlayerTracker(config_path)
    evaluator = Evaluator()
    
    # Initialize ground truth loader
    gt_loader = GroundTruthLoader("annotations/comprehensive_ground_truth.txt", format_type="auto")

    if USE_CROSS_CAMERA:
        cap1 = cv2.VideoCapture(str(video_path_cam1))
        cap2 = cv2.VideoCapture(str(video_path_cam2))
        for _ in range(5):
            cap2.read()
        total_frames = int(min(cap1.get(cv2.CAP_PROP_FRAME_COUNT), cap2.get(cv2.CAP_PROP_FRAME_COUNT)))
    else:
        cap1 = cv2.VideoCapture(str(video_path_single))
        cap2 = None
        total_frames = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_idx = 0
    with tqdm(total=total_frames, desc="Processing frames") as pbar:
        while True:
            ret1, frame1 = cap1.read()
            if not ret1:
                break
            if USE_CROSS_CAMERA:
                ret2, frame2 = cap2.read()
                if not ret2:
                    break
            else:
                frame2 = None
            # Detection
            try:
                dets1 = detector.detect(frame1)
            except Exception as e:
                logger.error(f"Detection failed on cam1 frame {frame_idx}: {e}")
                dets1 = []
            logger.info(f"Frame {frame_idx}: {len(dets1)} detections cam1")
            # Batch feature extraction
            crops1 = [frame1[d['bbox'][1]:d['bbox'][3], d['bbox'][0]:d['bbox'][2]] for d in dets1]
            bboxes1 = [d['bbox'] for d in dets1]
            metas1 = [{'frame': {'width': frame1.shape[1], 'height': frame1.shape[0]}, 'previous_positions': []} for _ in dets1]
            try:
                feats1 = extractor.extract_features_batch(crops1, bboxes1, metas1) if crops1 else []
            except Exception as e:
                logger.error(f"Feature extraction failed on cam1 frame {frame_idx}: {e}")
                feats1 = []
            if USE_CROSS_CAMERA:
                try:
                    dets2 = detector.detect(frame2)
                except Exception as e:
                    logger.error(f"Detection failed on cam2 frame {frame_idx}: {e}")
                    dets2 = []
                logger.info(f"Frame {frame_idx}: {len(dets2)} detections cam2")
                crops2 = [frame2[d['bbox'][1]:d['bbox'][3], d['bbox'][0]:d['bbox'][2]] for d in dets2]
                bboxes2 = [d['bbox'] for d in dets2]
                metas2 = [{'frame': {'width': frame2.shape[1], 'height': frame2.shape[0]}, 'previous_positions': []} for _ in dets2]
                try:
                    feats2 = extractor.extract_features_batch(crops2, bboxes2, metas2) if crops2 else []
                except Exception as e:
                    logger.error(f"Feature extraction failed on cam2 frame {frame_idx}: {e}")
                    feats2 = []
                logger.info(f"Frame {frame_idx}: Extracted features cam1={len(feats1)}, cam2={len(feats2)}")
                try:
                    matches = matcher.match_players(feats1, feats2)
                except Exception as e:
                    logger.error(f"Matching failed on frame {frame_idx}: {e}")
                    matches = []
                logger.info(f"Frame {frame_idx}: Matches: {matches}")
            else:
                feats2 = []
                matches = []
            # Tracking (use cam1 detections)
            # Debug log all features before tracking
            logger.info(f"Frame {frame_idx}: About to update tracker with {len(feats1)} features")
            for i, feat in enumerate(feats1):
                if 'center' in feat:
                    center_val = feat['center']
                    logger.info(f"Frame {frame_idx}, Feature {i} center: {center_val}")
                    # Check if center is a string or has string dtype
                    if isinstance(center_val, str) or (hasattr(center_val, 'dtype') and center_val.dtype.kind == 'U'):
                        logger.error(f"Frame {frame_idx}, Feature {i} has string center: {center_val}. Converting to float32 array.")
                        # Fix the center value before passing to tracker
                        try:
                            # Try to convert string to float array
                            if isinstance(center_val, str):
                                # Parse string representation of array
                                if '[' in center_val and ']' in center_val:
                                    # Try to extract values from string like '[x y]'
                                    vals = center_val.strip('[]').split()
                                    if len(vals) == 2:
                                        feat['center'] = np.array([float(vals[0]), float(vals[1])], dtype=np.float32)
                                    else:
                                        feat['center'] = np.array([0.0, 0.0], dtype=np.float32)
                                else:
                                    feat['center'] = np.array([0.0, 0.0], dtype=np.float32)
                            elif hasattr(center_val, 'dtype') and center_val.dtype.kind == 'U':
                                # Convert string array to float32
                                feat['center'] = np.array([0.0, 0.0], dtype=np.float32)
                        except Exception as e:
                            logger.error(f"Frame {frame_idx}, Failed to convert string center: {e}")
                            feat['center'] = np.array([0.0, 0.0], dtype=np.float32)
                        logger.info(f"Frame {frame_idx}, Feature {i} center after conversion: {feat['center']}, dtype={feat['center'].dtype}")
                else:
                    logger.warning(f"Frame {frame_idx}, Feature {i} has no 'center' field")
            
            try:
                tracks = tracker.update(feats1)
            except Exception as e:
                logger.error(f"Tracking failed on frame {frame_idx}: {e}")
                traceback.print_exc()
                tracks = []
            logger.info(f"Frame {frame_idx}: Active tracks: {[t['track_id'] for t in tracks]}")
            # Get ground truth for this frame
            gt_tracks = gt_loader.get_annotations_for_frame(frame_idx)
            # Evaluation
            evaluator.update(frame_idx, tracks, gt_tracks)
            # Annotate and save
            annotated1 = annotate_tracks(frame1, feats1, tracks, color=(0, 255, 0))
            out_path1 = output_dir / f"cam1_{frame_idx:05d}.jpg"
            cv2.imwrite(str(out_path1), annotated1)
            if USE_CROSS_CAMERA and frame2 is not None:
                annotated2 = frame2.copy()
                for i, (idx1, idx2, conf) in enumerate(matches):
                    c2 = feats2[idx2]['center']
                    cv2.circle(annotated2, (int(c2[0]), int(c2[1])), 8, (255, 0, 0), 2)
                    cv2.putText(annotated2, f"M{i} ({conf:.2f})", (int(c2[0]), int(c2[1])-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                out_path2 = output_dir / f"cam2_{frame_idx:05d}.jpg"
                cv2.imwrite(str(out_path2), annotated2)
            frame_idx += 1
            pbar.update(1)
    cap1.release()
    if cap2:
        cap2.release()
    logger.info(f"Pipeline complete. {frame_idx} frames processed.")
    # Evaluation summary and save
    summary = evaluator.summarize()
    evaluator.save()
    
    # Print comprehensive MOT metrics
    evaluator.print_mot_summary()
    
    # Create visualizations
    visualizer = MOTVisualizer("experiments")
    mot_metrics = evaluator.get_mot_metrics()
    visualizer.create_comprehensive_report(
        frame_metrics=evaluator.metrics,
        summary_metrics=mot_metrics,
        tracks=evaluator.mot_metrics.tracks
    )
    
    logger.info(f"Final evaluation summary: {summary}")

if __name__ == "__main__":
    main()