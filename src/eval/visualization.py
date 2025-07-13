import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
import seaborn as sns
from pathlib import Path


class MOTVisualizer:
    """
    Visualization tools for MOT metrics and tracking results.
    """
    
    def __init__(self, output_dir: str = "experiments"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def plot_metrics_over_time(self, frame_metrics: List[Dict[str, Any]], 
                              save_path: Optional[str] = None):
        """
        Plot metrics over time (frames).
        
        Args:
            frame_metrics: List of frame-level metrics
            save_path: Optional path to save the plot
        """
        if not frame_metrics:
            return
            
        df = pd.DataFrame(frame_metrics)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('MOT Metrics Over Time', fontsize=16, fontweight='bold')
        
        # Number of tracks over time
        axes[0, 0].plot(df['frame'], df['num_tracks'], 'b-', linewidth=2)
        axes[0, 0].set_title('Number of Tracks')
        axes[0, 0].set_xlabel('Frame')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].grid(True, alpha=0.3)
        
        # ID switches over time
        if 'id_switches' in df.columns:
            axes[0, 1].plot(df['frame'], df['id_switches'], 'r-', linewidth=2)
            axes[0, 1].set_title('ID Switches')
            axes[0, 1].set_xlabel('Frame')
            axes[0, 1].set_ylabel('Count')
            axes[0, 1].grid(True, alpha=0.3)
        
        # False positives/negatives over time
        if 'false_positives' in df.columns and 'false_negatives' in df.columns:
            axes[1, 0].plot(df['frame'], df['false_positives'], 'orange', linewidth=2, label='False Positives')
            axes[1, 0].plot(df['frame'], df['false_negatives'], 'purple', linewidth=2, label='False Negatives')
            axes[1, 0].set_title('False Positives/Negatives')
            axes[1, 0].set_xlabel('Frame')
            axes[1, 0].set_ylabel('Count')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Frame processing time
        if 'frame_time' in df.columns:
            axes[1, 1].plot(df['frame'], df['frame_time'], 'g-', linewidth=2)
            axes[1, 1].set_title('Frame Processing Time')
            axes[1, 1].set_xlabel('Frame')
            axes[1, 1].set_ylabel('Time (s)')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / 'metrics_over_time.png', dpi=300, bbox_inches='tight')
        
        plt.show()
        
    def plot_summary_metrics(self, metrics: Dict[str, float], 
                           save_path: Optional[str] = None):
        """
        Plot summary metrics as a bar chart.
        
        Args:
            metrics: Dictionary of summary metrics
            save_path: Optional path to save the plot
        """
        # Filter numeric metrics for plotting
        plot_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not key.startswith('Num_') and not key.startswith('Total_'):
                plot_metrics[key] = value
        
        if not plot_metrics:
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('MOT Summary Metrics', fontsize=16, fontweight='bold')
        
        # Main metrics (MOTA, MOTP, IDF1, etc.)
        main_metrics = {k: v for k, v in plot_metrics.items() 
                       if k in ['MOTA', 'MOTP', 'IDF1', 'Precision', 'Recall', 'F1']}
        
        if main_metrics:
            bars1 = ax1.bar(main_metrics.keys(), main_metrics.values(), 
                           color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#8B5A3C', '#6B8E23'])
            ax1.set_title('Main MOT Metrics')
            ax1.set_ylabel('Score')
            ax1.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar in bars1:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Performance metrics
        perf_metrics = {k: v for k, v in plot_metrics.items() 
                       if k in ['FPS', 'ID_Precision', 'ID_Recall']}
        
        if perf_metrics:
            bars2 = ax2.bar(perf_metrics.keys(), perf_metrics.values(),
                           color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
            ax2.set_title('Performance Metrics')
            ax2.set_ylabel('Score')
            
            # Add value labels on bars
            for bar in bars2:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + max(perf_metrics.values()) * 0.01,
                        f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / 'summary_metrics.png', dpi=300, bbox_inches='tight')
        
        plt.show()
        
    def plot_track_lifetimes(self, tracks: List[Dict[str, Any]], 
                           save_path: Optional[str] = None):
        """
        Plot track lifetimes and statistics.
        
        Args:
            tracks: List of track dictionaries
            save_path: Optional path to save the plot
        """
        if not tracks:
            return
            
        # Extract track lifetimes
        track_lifetimes = {}
        for track in tracks:
            track_id = track.get('track_id')
            if track_id is not None:
                if track_id not in track_lifetimes:
                    track_lifetimes[track_id] = {'start': None, 'end': None}
                
                frame = track.get('frame', 0)
                if track_lifetimes[track_id]['start'] is None:
                    track_lifetimes[track_id]['start'] = frame
                track_lifetimes[track_id]['end'] = frame
        
        # Calculate lifetimes
        lifetimes = []
        for track_id, lifetime in track_lifetimes.items():
            if lifetime['start'] is not None and lifetime['end'] is not None:
                lifetime_duration = lifetime['end'] - lifetime['start'] + 1
                lifetimes.append(lifetime_duration)
        
        if not lifetimes:
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Track Lifetime Analysis', fontsize=16, fontweight='bold')
        
        # Histogram of track lifetimes
        ax1.hist(lifetimes, bins=min(20, len(set(lifetimes))), alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_title('Distribution of Track Lifetimes')
        ax1.set_xlabel('Lifetime (frames)')
        ax1.set_ylabel('Number of Tracks')
        ax1.grid(True, alpha=0.3)
        
        # Box plot of track lifetimes
        ax2.boxplot(lifetimes, patch_artist=True, boxprops=dict(facecolor='lightgreen'))
        ax2.set_title('Track Lifetime Statistics')
        ax2.set_ylabel('Lifetime (frames)')
        ax2.grid(True, alpha=0.3)
        
        # Add statistics text
        stats_text = f'Mean: {np.mean(lifetimes):.1f}\nMedian: {np.median(lifetimes):.1f}\nStd: {np.std(lifetimes):.1f}'
        ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / 'track_lifetimes.png', dpi=300, bbox_inches='tight')
        
        plt.show()
        
    def create_comprehensive_report(self, frame_metrics: List[Dict[str, Any]], 
                                  summary_metrics: Dict[str, float],
                                  tracks: Optional[List[Dict[str, Any]]] = None):
        """
        Create a comprehensive visualization report.
        
        Args:
            frame_metrics: Frame-level metrics
            summary_metrics: Summary metrics
            tracks: Optional track data for lifetime analysis
        """
        print("Creating comprehensive MOT visualization report...")
        
        # Create all plots
        self.plot_metrics_over_time(frame_metrics)
        self.plot_summary_metrics(summary_metrics)
        
        if tracks:
            self.plot_track_lifetimes(tracks)
        
        # Create enhanced comprehensive report
        self._create_enhanced_report(frame_metrics, summary_metrics, tracks)
        
        print(f"Visualization report saved to {self.output_dir}")
    
    def _create_enhanced_report(self, frame_metrics: List[Dict], summary_metrics: Dict, tracks: List = None):
        """Create an enhanced comprehensive visualization report."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Player Re-Identification Performance Report', fontsize=16, fontweight='bold')
        
        # 1. Tracks over time with ground truth comparison
        frames = [m['frame'] for m in frame_metrics]
        num_tracks = [m['num_tracks'] for m in frame_metrics]
        num_gt = [m.get('num_gt', 0) for m in frame_metrics]
        
        axes[0, 0].plot(frames, num_tracks, 'b-', linewidth=2, alpha=0.7, label='Detected Tracks')
        if any(num_gt):  # Only plot if we have ground truth
            axes[0, 0].plot(frames, num_gt, 'r--', linewidth=2, alpha=0.7, label='Ground Truth')
        axes[0, 0].set_title('Number of Tracks Over Time')
        axes[0, 0].set_xlabel('Frame')
        axes[0, 0].set_ylabel('Number of Tracks')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Performance metrics with color coding
        metrics_names = ['MOTA', 'MOTP', 'IDF1', 'Precision', 'Recall', 'F1']
        metrics_values = [summary_metrics.get(name, 0) for name in metrics_names]
        
        # Color coding based on performance
        colors = []
        for value in metrics_values:
            if value >= 0.8:
                colors.append('#2E8B57')  # Sea Green (excellent)
            elif value >= 0.6:
                colors.append('#FFD700')  # Gold (good)
            elif value >= 0.4:
                colors.append('#FF8C00')  # Dark Orange (fair)
            else:
                colors.append('#DC143C')  # Crimson (poor)
        
        bars = axes[0, 1].bar(metrics_names, metrics_values, color=colors)
        axes[0, 1].set_title('MOT Metrics Summary')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].set_ylim(0, 1.1)
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Error analysis with improved visualization
        error_metrics = ['Num_Switches', 'Num_False_Positives', 'Num_Misses']
        error_values = [summary_metrics.get(name, 0) for name in error_metrics]
        error_labels = ['ID Switches', 'False Positives', 'Misses']
        
        if sum(error_values) > 0:
            axes[0, 2].pie(error_values, labels=error_labels, autopct='%1.1f%%', startangle=90,
                          colors=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        else:
            axes[0, 2].text(0.5, 0.5, 'No Errors\nDetected', ha='center', va='center', 
                           transform=axes[0, 2].transAxes, fontsize=14, fontweight='bold')
        axes[0, 2].set_title('Error Distribution')
        
        # 4. Frame processing time with moving average
        frame_times = [m.get('frame_time', 0) for m in frame_metrics]
        axes[1, 0].plot(frames, frame_times, 'g-', linewidth=1, alpha=0.5, label='Raw Time')
        
        # Calculate moving average
        window_size = min(10, len(frame_times))
        if window_size > 0:
            moving_avg = np.convolve(frame_times, np.ones(window_size)/window_size, mode='valid')
            axes[1, 0].plot(frames[window_size-1:], moving_avg, 'g-', linewidth=2, label=f'{window_size}-frame Avg')
        
        axes[1, 0].set_title('Frame Processing Time')
        axes[1, 0].set_xlabel('Frame')
        axes[1, 0].set_ylabel('Time (seconds)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Cumulative metrics with improved visualization
        cumulative_matches = np.cumsum([m.get('matches', 0) for m in frame_metrics])
        cumulative_fp = np.cumsum([m.get('false_positives', 0) for m in frame_metrics])
        cumulative_fn = np.cumsum([m.get('misses', 0) for m in frame_metrics])
        
        axes[1, 1].plot(frames, cumulative_matches, 'g-', label='Matches', linewidth=2)
        axes[1, 1].plot(frames, cumulative_fp, 'r-', label='False Positives', linewidth=2)
        axes[1, 1].plot(frames, cumulative_fn, 'b-', label='Misses', linewidth=2)
        axes[1, 1].set_title('Cumulative Metrics Over Time')
        axes[1, 1].set_xlabel('Frame')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Performance summary table with improved formatting
        summary_data = [
            ['Total Frames', f"{summary_metrics.get('Total_Frames', 0):,}"],
            ['Total Tracks', f"{summary_metrics.get('Total_Tracks', 0):,}"],
            ['Total GT', f"{summary_metrics.get('Total_GT', 0):,}"],
            ['FPS', f"{summary_metrics.get('FPS', 0):.2f}"],
            ['Mostly Tracked', f"{summary_metrics.get('Mostly_Tracked', 0):,}"],
            ['Mostly Lost', f"{summary_metrics.get('Mostly_Lost', 0):,}"],
            ['Partially Tracked', f"{summary_metrics.get('Partially_Tracked', 0):,}"]
        ]
        
        table = axes[1, 2].table(cellText=summary_data, colLabels=['Metric', 'Value'], 
                                cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Color code the table cells
        for i in range(len(summary_data)):
            if 'FPS' in summary_data[i][0]:
                fps_val = float(summary_data[i][1])
                if fps_val >= 25:
                    table[(i+1, 0)].set_facecolor('#90EE90')  # Light green
                elif fps_val >= 15:
                    table[(i+1, 0)].set_facecolor('#FFD700')  # Gold
                else:
                    table[(i+1, 0)].set_facecolor('#FFB6C1')  # Light red
        
        axes[1, 2].set_title('Performance Summary')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/enhanced_comprehensive_report.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Enhanced comprehensive report saved to {self.output_dir}/enhanced_comprehensive_report.png")
        
    def save_metrics_table(self, metrics: Dict[str, float], 
                          filename: str = "metrics_table.html"):
        """
        Save metrics as an HTML table for easy viewing.
        
        Args:
            metrics: Dictionary of metrics
            filename: Output filename
        """
        # Create DataFrame
        df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
        
        # Format values
        df['Value'] = df['Value'].apply(lambda x: f"{x:.4f}" if isinstance(x, float) else str(x))
        
        # Create HTML table with styling
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>MOT Metrics Report</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; }
                table { border-collapse: collapse; width: 100%; margin: 20px 0; }
                th, td { border: 1px solid #ddd; padding: 12px; text-align: left; }
                th { background-color: #f2f2f2; font-weight: bold; }
                tr:nth-child(even) { background-color: #f9f9f9; }
                .metric-name { font-weight: bold; color: #333; }
                .metric-value { font-family: monospace; color: #0066cc; }
            </style>
        </head>
        <body>
            <h1>MOT Evaluation Metrics Report</h1>
            <table>
                <tr><th>Metric</th><th>Value</th></tr>
        """
        
        for _, row in df.iterrows():
            html_content += f"""
                <tr>
                    <td class="metric-name">{row['Metric']}</td>
                    <td class="metric-value">{row['Value']}</td>
                </tr>
            """
        
        html_content += """
            </table>
            <p><em>Generated by Player ReID System</em></p>
        </body>
        </html>
        """
        
        output_path = self.output_dir / filename
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        print(f"Metrics table saved to {output_path}") 