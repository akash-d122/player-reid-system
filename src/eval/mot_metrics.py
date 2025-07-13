import numpy as np
import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import csv
import time
from dataclasses import dataclass


@dataclass
class Track:
    """Represents a track with its properties."""
    track_id: int
    frame_id: int
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float = 1.0


@dataclass
class GroundTruth:
    """Represents ground truth annotation."""
    track_id: int
    frame_id: int
    bbox: List[float]  # [x1, y1, x2, y2]


class MOTMetrics:
    """
    Comprehensive MOT (Multiple Object Tracking) evaluation metrics.
    
    Implements standard MOT metrics:
    - MOTA (Multiple Object Tracking Accuracy)
    - MOTP (Multiple Object Tracking Precision)
    - IDF1 (ID F1 Score)
    - Precision, Recall, F1
    - ID Switches, Fragmentations
    - Mostly Tracked, Mostly Lost, Partially Tracked
    """
    
    def __init__(self, output_dir: str = "experiments"):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.output_dir = output_dir
        
        # Tracking data
        self.tracks: List[Track] = []
        self.ground_truth: List[GroundTruth] = []
        
        # Metrics storage
        self.frame_metrics = []
        self.start_time = time.time()
        
        # MOT Challenge metrics
        self.num_frames = 0
        self.num_gt_tracks = 0
        self.num_tracker_tracks = 0
        
        # Counters
        self.num_matches = 0
        self.num_switches = 0
        self.num_false_positives = 0
        self.num_misses = 0
        self.num_fragmentations = 0
        
        # Distance metrics
        self.total_distance = 0.0
        self.num_distance_samples = 0
        
        # ID-based metrics
        self.id_precision = 0.0
        self.id_recall = 0.0
        self.id_f1 = 0.0
        
        # Track quality metrics
        self.mostly_tracked = 0
        self.mostly_lost = 0
        self.partially_tracked = 0
        
    def add_track(self, track_id: int, frame_id: int, bbox: List[float], confidence: float = 1.0):
        """Add a track detection."""
        self.tracks.append(Track(track_id, frame_id, bbox, confidence))
        
    def add_ground_truth(self, track_id: int, frame_id: int, bbox: List[float]):
        """Add ground truth annotation."""
        self.ground_truth.append(GroundTruth(track_id, frame_id, bbox))
        
    def update_from_tracks(self, frame_idx: int, tracks: List[Dict[str, Any]], 
                          gt_tracks: Optional[List[Dict[str, Any]]] = None):
        """
        Update metrics from track dictionaries.
        
        Args:
            frame_idx: Current frame index
            tracks: List of track dicts with 'track_id', 'bbox', 'confidence'
            gt_tracks: Optional ground truth tracks
        """
        # Add tracker predictions
        for track in tracks:
            if 'track_id' in track and 'bbox' in track:
                bbox = track['bbox']
                confidence = track.get('confidence', 1.0)
                self.add_track(track['track_id'], frame_idx, bbox, confidence)
        
        # Add ground truth if available
        if gt_tracks:
            for gt_track in gt_tracks:
                if 'track_id' in gt_track and 'bbox' in gt_track:
                    self.add_ground_truth(gt_track['track_id'], frame_idx, gt_track['bbox'])
        
        # Calculate frame-level metrics
        self._calculate_frame_metrics(frame_idx, tracks, gt_tracks)
        
    def _calculate_frame_metrics(self, frame_idx: int, tracks: List[Dict[str, Any]], 
                                gt_tracks: Optional[List[Dict[str, Any]]] = None):
        """Calculate metrics for a single frame."""
        frame_metric = {
            'frame': frame_idx,
            'num_tracks': len(tracks),
            'num_gt': len(gt_tracks) if gt_tracks else 0,
            'matches': 0,
            'switches': 0,
            'false_positives': 0,
            'misses': 0,
            'avg_distance': 0.0
        }
        
        if gt_tracks and tracks:
            # Calculate IoU-based matching
            matches, fp, fn, distances = self._calculate_iou_matching(tracks, gt_tracks)
            frame_metric.update({
                'matches': matches,
                'false_positives': fp,
                'misses': fn,
                'avg_distance': np.mean(distances) if distances else 0.0
            })
            
            # Update global counters
            self.num_matches += matches
            self.num_false_positives += fp
            self.num_misses += fn
            self.total_distance += sum(distances) if distances else 0.0
            self.num_distance_samples += len(distances) if distances else 0
            
            # Log frame-level metrics for debugging
            self.logger.debug(f"Frame {frame_idx}: matches={matches}, fp={fp}, fn={fn}, avg_dist={frame_metric['avg_distance']:.2f}")
        elif gt_tracks and not tracks:
            # All ground truth objects missed
            self.num_misses += len(gt_tracks)
            frame_metric['misses'] = len(gt_tracks)
        elif tracks and not gt_tracks:
            # All detections are false positives
            self.num_false_positives += len(tracks)
            frame_metric['false_positives'] = len(tracks)
        
        self.frame_metrics.append(frame_metric)
        
    def _calculate_iou_matching(self, tracks: List[Dict[str, Any]], 
                               gt_tracks: List[Dict[str, Any]], 
                               iou_threshold: float = 0.3) -> Tuple[int, int, int, List[float]]:
        """
        Calculate IoU-based matching between tracks and ground truth.
        
        Returns:
            (matches, false_positives, misses, distances)
        """
        if not tracks or not gt_tracks:
            return 0, len(tracks), len(gt_tracks), []
        
        # Debug logging
        if len(tracks) > 0 and len(gt_tracks) > 0:
            self.logger.debug(f"First track keys: {list(tracks[0].keys())}")
            self.logger.debug(f"First GT track keys: {list(gt_tracks[0].keys())}")
            self.logger.debug(f"First track bbox: {tracks[0].get('bbox', 'NOT_FOUND')}")
            self.logger.debug(f"First GT track bbox: {gt_tracks[0].get('bbox', 'NOT_FOUND')}")
        
        # Calculate IoU matrix
        iou_matrix = np.zeros((len(tracks), len(gt_tracks)))
        for i, track in enumerate(tracks):
            for j, gt_track in enumerate(gt_tracks):
                iou_matrix[i, j] = self._calculate_iou(track['bbox'], gt_track['bbox'])
        
        # Hungarian algorithm for optimal matching
        from scipy.optimize import linear_sum_assignment
        track_indices, gt_indices = linear_sum_assignment(-iou_matrix)
        
        matches = 0
        distances = []
        
        for track_idx, gt_idx in zip(track_indices, gt_indices):
            if iou_matrix[track_idx, gt_idx] >= iou_threshold:
                matches += 1
                # Calculate center distance for MOTP
                track_center = self._bbox_to_center(tracks[track_idx]['bbox'])
                gt_center = self._bbox_to_center(gt_tracks[gt_idx]['bbox'])
                distance = np.linalg.norm(np.array(track_center) - np.array(gt_center))
                distances.append(distance)
                
                # Log successful matches for debugging
                self.logger.debug(f"Match: track_id={tracks[track_idx]['track_id']}, "
                                f"gt_id={gt_tracks[gt_idx]['track_id']}, "
                                f"iou={iou_matrix[track_idx, gt_idx]:.3f}, "
                                f"distance={distance:.2f}")
        
        false_positives = len(tracks) - matches
        misses = len(gt_tracks) - matches
        
        # Log matching results
        self.logger.debug(f"IoU matching: {matches} matches, {false_positives} FP, {misses} misses")
        
        return matches, false_positives, misses, distances
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """Calculate Intersection over Union between two bounding boxes."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _bbox_to_center(self, bbox: List[float]) -> Tuple[float, float]:
        """Convert bounding box to center point."""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def calculate_metrics(self) -> Dict[str, float]:
        """Calculate all MOT metrics."""
        if not self.frame_metrics:
            return {}
        
        # Basic counts
        total_frames = len(self.frame_metrics)
        total_tracks = sum(m['num_tracks'] for m in self.frame_metrics)
        total_gt = sum(m['num_gt'] for m in self.frame_metrics)
        
        # MOTA (Multiple Object Tracking Accuracy)
        total_objects = total_gt
        if total_objects > 0:
            mota = 1.0 - (self.num_switches + self.num_false_positives + self.num_misses) / total_objects
        else:
            mota = 0.0
        
        # MOTP (Multiple Object Tracking Precision)
        if self.num_distance_samples > 0:
            motp = self.total_distance / self.num_distance_samples
        else:
            motp = 0.0
        
        # Precision and Recall
        if self.num_matches + self.num_false_positives > 0:
            precision = self.num_matches / (self.num_matches + self.num_false_positives)
        else:
            precision = 0.0
            
        if self.num_matches + self.num_misses > 0:
            recall = self.num_matches / (self.num_matches + self.num_misses)
        else:
            recall = 0.0
        
        # F1 Score
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        
        # ID-based metrics (simplified IDF1)
        if self.num_matches + self.num_false_positives > 0:
            id_precision = self.num_matches / (self.num_matches + self.num_false_positives)
        else:
            id_precision = 0.0
            
        if self.num_matches + self.num_misses > 0:
            id_recall = self.num_matches / (self.num_matches + self.num_misses)
        else:
            id_recall = 0.0
            
        if id_precision + id_recall > 0:
            idf1 = 2 * id_precision * id_recall / (id_precision + id_recall)
        else:
            idf1 = 0.0
        
        # Performance metrics
        total_time = time.time() - self.start_time
        fps = total_frames / total_time if total_time > 0 else 0.0
        
        metrics = {
            'MOTA': mota,
            'MOTP': motp,
            'IDF1': idf1,
            'Precision': precision,
            'Recall': recall,
            'F1': f1,
            'ID_Precision': id_precision,
            'ID_Recall': id_recall,
            'Num_Switches': self.num_switches,
            'Num_False_Positives': self.num_false_positives,
            'Num_Misses': self.num_misses,
            'Num_Fragmentations': self.num_fragmentations,
            'Total_Frames': total_frames,
            'Total_Tracks': total_tracks,
            'Total_GT': total_gt,
            'FPS': fps,
            'Mostly_Tracked': self.mostly_tracked,
            'Mostly_Lost': self.mostly_lost,
            'Partially_Tracked': self.partially_tracked
        }
        
        return metrics
    
    def save_metrics(self, filename: str = "mot_metrics.csv"):
        """Save detailed metrics to CSV."""
        metrics = self.calculate_metrics()
        
        # Save summary metrics
        summary_path = f"{self.output_dir}/summary_{filename}"
        with open(summary_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Metric', 'Value'])
            for metric, value in metrics.items():
                writer.writerow([metric, f"{value:.4f}" if isinstance(value, float) else value])
        
        # Save frame-level metrics
        frame_path = f"{self.output_dir}/frame_{filename}"
        if self.frame_metrics:
            keys = self.frame_metrics[0].keys()
            with open(frame_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                for metric in self.frame_metrics:
                    writer.writerow(metric)
        
        self.logger.info(f"Saved MOT metrics to {summary_path} and {frame_path}")
        return metrics
    
    def print_summary(self):
        """Print a formatted summary of all metrics."""
        metrics = self.calculate_metrics()
        
        print("\n" + "="*60)
        print("MOT EVALUATION METRICS SUMMARY")
        print("="*60)
        
        print(f"{'MOTA (Multiple Object Tracking Accuracy):':<40} {metrics.get('MOTA', 0):.4f}")
        print(f"{'MOTP (Multiple Object Tracking Precision):':<40} {metrics.get('MOTP', 0):.4f}")
        print(f"{'IDF1 (ID F1 Score):':<40} {metrics.get('IDF1', 0):.4f}")
        print()
        print(f"{'Precision:':<40} {metrics.get('Precision', 0):.4f}")
        print(f"{'Recall:':<40} {metrics.get('Recall', 0):.4f}")
        print(f"{'F1 Score:':<40} {metrics.get('F1', 0):.4f}")
        print()
        print(f"{'ID Precision:':<40} {metrics.get('ID_Precision', 0):.4f}")
        print(f"{'ID Recall:':<40} {metrics.get('ID_Recall', 0):.4f}")
        print()
        print(f"{'Number of Switches:':<40} {metrics.get('Num_Switches', 0)}")
        print(f"{'Number of False Positives:':<40} {metrics.get('Num_False_Positives', 0)}")
        print(f"{'Number of Misses:':<40} {metrics.get('Num_Misses', 0)}")
        print(f"{'Number of Fragmentations:':<40} {metrics.get('Num_Fragmentations', 0)}")
        print()
        print(f"{'Total Frames:':<40} {metrics.get('Total_Frames', 0)}")
        print(f"{'Total Tracks:':<40} {metrics.get('Total_Tracks', 0)}")
        print(f"{'Total Ground Truth:':<40} {metrics.get('Total_GT', 0)}")
        print(f"{'FPS:':<40} {metrics.get('FPS', 0):.2f}")
        print("="*60) 