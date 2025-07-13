import logging
import time
import csv
from typing import List, Dict, Any, Optional
from collections import defaultdict
from .mot_metrics import MOTMetrics

class Evaluator:
    """
    Evaluates player re-identification performance: ID accuracy, switches, FPs, FPS, etc.
    Logs and saves metrics to CSV. Now includes comprehensive MOT metrics.
    """
    def __init__(self, output_csv: str = "experiments/metrics.csv"):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.output_csv = output_csv
        self.metrics = []
        self.start_time = time.time()
        self.frame_times = []
        self.prev_id_assignments = {}
        self.id_switches = 0
        self.total_tracks = 0
        self.false_positives = 0
        self.false_negatives = 0
        
        # Initialize comprehensive MOT metrics
        self.mot_metrics = MOTMetrics("experiments")

    def update(self, frame_idx: int, tracks: List[Dict[str, Any]], gt_tracks: Optional[List[Dict[str, Any]]] = None):
        """
        Update metrics for a frame.
        Args:
            frame_idx (int): Frame number
            tracks (List[Dict]): List of track dicts (must include 'track_id')
            gt_tracks (Optional[List[Dict]]): List of ground-truth track dicts (if available)
        """
        t0 = time.time()
        track_ids = [t['track_id'] for t in tracks]
        
        # ID switches (if ground truth provided)
        id_switch = 0
        if gt_tracks is not None:
            gt_ids = [gt['track_id'] for gt in gt_tracks]
            for tid, gid in zip(track_ids, gt_ids):
                if tid in self.prev_id_assignments and self.prev_id_assignments[tid] != gid:
                    id_switch += 1
                self.prev_id_assignments[tid] = gid
        self.id_switches += id_switch
        self.total_tracks += len(track_ids)
        
        # False positives/negatives (if ground truth provided)
        fp = max(0, len(track_ids) - (len(gt_tracks) if gt_tracks else 0))
        fn = max(0, (len(gt_tracks) if gt_tracks else 0) - len(track_ids))
        self.false_positives += fp
        self.false_negatives += fn
        
        t1 = time.time()
        self.frame_times.append(t1 - t0)
        self.metrics.append({
            'frame': frame_idx,
            'num_tracks': len(track_ids),
            'id_switches': id_switch,
            'false_positives': fp,
            'false_negatives': fn,
            'frame_time': t1 - t0
        })
        
        # Update MOT metrics with ground truth
        self.mot_metrics.update_from_tracks(frame_idx, tracks, gt_tracks)
        
        self.logger.info(f"Frame {frame_idx}: tracks={len(track_ids)}, gt={len(gt_tracks) if gt_tracks else 0}, id_switches={id_switch}, fp={fp}, fn={fn}, time={t1-t0:.3f}s")

    def summarize(self):
        total_frames = len(self.metrics)
        avg_tracks = sum(m['num_tracks'] for m in self.metrics) / total_frames if total_frames else 0
        avg_fps = total_frames / (sum(self.frame_times) + 1e-8)
        summary = {
            'total_frames': total_frames,
            'avg_tracks': avg_tracks,
            'total_id_switches': self.id_switches,
            'total_false_positives': self.false_positives,
            'total_false_negatives': self.false_negatives,
            'avg_fps': avg_fps
        }
        self.logger.info(f"Evaluation summary: {summary}")
        return summary

    def save(self):
        keys = ['frame', 'num_tracks', 'id_switches', 'false_positives', 'false_negatives', 'frame_time']
        with open(self.output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for m in self.metrics:
                writer.writerow(m)
        self.logger.info(f"Saved metrics to {self.output_csv}")
        
        # Save comprehensive MOT metrics
        mot_summary = self.mot_metrics.save_metrics("comprehensive_mot_metrics.csv")
        self.logger.info(f"Saved comprehensive MOT metrics")
        
    def get_mot_metrics(self) -> Dict[str, float]:
        """Get comprehensive MOT metrics."""
        return self.mot_metrics.calculate_metrics()
        
    def print_mot_summary(self):
        """Print comprehensive MOT metrics summary."""
        self.mot_metrics.print_summary() 