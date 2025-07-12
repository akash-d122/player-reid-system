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
        
        print(f"Visualization report saved to {self.output_dir}")
        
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