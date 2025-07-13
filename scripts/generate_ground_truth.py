#!/usr/bin/env python3
"""
Script to generate comprehensive ground truth data for player re-identification evaluation.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.eval.ground_truth_loader import GroundTruthLoader
import logging

def main():
    """Generate comprehensive ground truth data."""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Create annotations directory
    annotations_dir = Path("annotations")
    annotations_dir.mkdir(exist_ok=True)
    
    # Generate synthetic ground truth
    logger.info("Generating synthetic ground truth data...")
    gt_loader = GroundTruthLoader("nonexistent_file.txt", format_type="auto")
    
    # Save the synthetic ground truth
    gt_loader.save_synthetic_ground_truth("annotations/comprehensive_ground_truth.txt")
    
    # Print statistics
    annotations = gt_loader.get_all_annotations()
    frame_range = gt_loader.get_frame_range()
    track_ids = gt_loader.get_track_ids()
    
    logger.info(f"Generated ground truth statistics:")
    logger.info(f"  - Total annotations: {len(annotations)}")
    logger.info(f"  - Frame range: {frame_range[0]} to {frame_range[1]}")
    logger.info(f"  - Unique track IDs: {len(track_ids)}")
    logger.info(f"  - Average annotations per frame: {len(annotations) / (frame_range[1] - frame_range[0] + 1):.1f}")
    
    # Test loading the generated file
    logger.info("Testing ground truth loading...")
    test_loader = GroundTruthLoader("annotations/comprehensive_ground_truth.txt", format_type="mot")
    test_annotations = test_loader.get_all_annotations()
    logger.info(f"Successfully loaded {len(test_annotations)} annotations from generated file")
    
    # Show sample annotations for first few frames
    logger.info("Sample annotations:")
    for frame_id in range(min(3, frame_range[1] + 1)):
        frame_annotations = gt_loader.get_annotations_for_frame(frame_id)
        logger.info(f"  Frame {frame_id}: {len(frame_annotations)} annotations")
        if frame_annotations:
            sample = frame_annotations[0]
            logger.info(f"    Sample: track_id={sample['track_id']}, bbox={sample['bbox']}")

if __name__ == "__main__":
    main() 