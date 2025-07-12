#!/usr/bin/env python3
"""
Demo script for the comprehensive MOT metrics system.
Shows how to use the new metrics and visualization features.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.eval.mot_metrics import MOTMetrics
from src.eval.visualization import MOTVisualizer
import numpy as np


def create_demo_data():
    """Create demo tracking data for testing metrics."""
    tracks = []
    gt_tracks = []
    
    # Simulate 10 frames with varying number of tracks
    for frame in range(10):
        # Generate some random tracks
        num_tracks = np.random.randint(3, 8)
        for i in range(num_tracks):
            # Random bbox
            x1 = np.random.uniform(100, 500)
            y1 = np.random.uniform(100, 300)
            x2 = x1 + np.random.uniform(50, 150)
            y2 = y1 + np.random.uniform(50, 150)
            
            track = {
                'track_id': i,
                'bbox': [x1, y1, x2, y2],
                'confidence': np.random.uniform(0.7, 0.95)
            }
            tracks.append(track)
            
            # Ground truth (with some noise)
            gt_x1 = x1 + np.random.normal(0, 5)
            gt_y1 = y1 + np.random.normal(0, 5)
            gt_x2 = x2 + np.random.normal(0, 5)
            gt_y2 = y2 + np.random.normal(0, 5)
            
            gt_track = {
                'track_id': i,
                'bbox': [gt_x1, gt_y1, gt_x2, gt_y2]
            }
            gt_tracks.append(gt_track)
    
    return tracks, gt_tracks


def demo_basic_metrics():
    """Demonstrate basic MOT metrics functionality."""
    print("=== MOT Metrics Demo ===")
    
    # Create metrics instance
    metrics = MOTMetrics("experiments")
    
    # Add some demo data
    tracks, gt_tracks = create_demo_data()
    
    # Update metrics frame by frame
    for frame in range(10):
        frame_tracks = [t for t in tracks if t['track_id'] < 5]  # Simulate frame data
        frame_gt = [gt for gt in gt_tracks if gt['track_id'] < 5]
        
        metrics.update_from_tracks(frame, frame_tracks, frame_gt)
    
    # Calculate and display metrics
    results = metrics.calculate_metrics()
    print("\nCalculated MOT Metrics:")
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}" if isinstance(value, float) else f"  {metric}: {value}")
    
    # Save metrics
    metrics.save_metrics("demo_metrics.csv")
    print("\nMetrics saved to experiments/demo_metrics.csv")
    
    return metrics, results


def demo_visualization():
    """Demonstrate visualization capabilities."""
    print("\n=== Visualization Demo ===")
    
    # Create visualizer
    visualizer = MOTVisualizer("experiments")
    
    # Create demo metrics
    metrics, results = demo_basic_metrics()
    
    # Create visualizations
    print("Creating visualizations...")
    visualizer.plot_summary_metrics(results)
    visualizer.plot_metrics_over_time(metrics.frame_metrics)
    visualizer.save_metrics_table(results, "demo_metrics_table.html")
    
    print("Visualizations saved to experiments/")
    print("  - summary_metrics.png")
    print("  - metrics_over_time.png") 
    print("  - demo_metrics_table.html")


def demo_comprehensive_report():
    """Demonstrate comprehensive reporting."""
    print("\n=== Comprehensive Report Demo ===")
    
    # Create demo data
    tracks, gt_tracks = create_demo_data()
    
    # Create metrics and visualizer
    metrics = MOTMetrics("experiments")
    visualizer = MOTVisualizer("experiments")
    
    # Simulate frame-by-frame processing
    for frame in range(10):
        frame_tracks = [t for t in tracks if t['track_id'] < 5]
        frame_gt = [gt for gt in gt_tracks if gt['track_id'] < 5]
        metrics.update_from_tracks(frame, frame_tracks, frame_gt)
    
    # Calculate metrics
    results = metrics.calculate_metrics()
    
    # Create comprehensive report
    print("Creating comprehensive report...")
    visualizer.create_comprehensive_report(
        frame_metrics=metrics.frame_metrics,
        summary_metrics=results,
        tracks=metrics.tracks
    )
    
    print("Comprehensive report created!")
    print("Check the experiments/ directory for all generated files.")


if __name__ == "__main__":
    print("MOT Metrics System Demo")
    print("=" * 50)
    
    try:
        # Run demos
        demo_basic_metrics()
        demo_visualization()
        demo_comprehensive_report()
        
        print("\n" + "=" * 50)
        print("Demo completed successfully!")
        print("Check the experiments/ directory for generated files.")
        
    except Exception as e:
        print(f"Demo failed with error: {e}")
        import traceback
        traceback.print_exc() 