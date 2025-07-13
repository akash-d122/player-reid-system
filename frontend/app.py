import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import os
import sys
import yaml
from pathlib import Path
import time
from datetime import datetime
import json

# Add the src directory to the path
sys.path.append(str(Path(__file__).parent.parent / "src"))

# Import your existing modules
try:
    from pipeline.player_reid_pipeline import PlayerReIDPipeline
    from utils.config_loader import ConfigLoader
    from utils.logger import setup_logger
except ImportError as e:
    st.error(f"Import error: {e}")
    st.info("Please ensure all source files are in the correct location.")

# Page configuration
st.set_page_config(
    page_title="Player Re-Identification System",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .status-success {
        color: #28a745;
        font-weight: bold;
    }
    .status-error {
        color: #dc3545;
        font-weight: bold;
    }
    .status-warning {
        color: #ffc107;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class PlayerReIDDashboard:
    def __init__(self):
        self.pipeline = None
        self.config = None
        self.logger = None
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging for the dashboard"""
        self.logger = setup_logger("dashboard", "logs/dashboard.log")
        
    def load_config(self, config_path):
        """Load configuration file"""
        try:
            config_loader = ConfigLoader()
            self.config = config_loader.load_config(config_path)
            return True
        except Exception as e:
            st.error(f"Error loading config: {e}")
            return False
            
    def initialize_pipeline(self):
        """Initialize the player re-identification pipeline"""
        try:
            if self.config:
                self.pipeline = PlayerReIDPipeline(self.config)
                return True
            else:
                st.error("Configuration not loaded. Please load a config file first.")
                return False
        except Exception as e:
            st.error(f"Error initializing pipeline: {e}")
            return False

def main():
    # Initialize dashboard
    dashboard = PlayerReIDDashboard()
    
    # Sidebar
    with st.sidebar:
        st.title("⚽ Player Re-ID System")
        st.markdown("---")
        
        # Navigation
        page = st.selectbox(
            "Navigation",
            ["🏠 Dashboard", "📹 Video Processing", "📊 Results Analysis", "⚙️ Configuration", "📈 Metrics"]
        )
        
        st.markdown("---")
        
        # System Status
        st.subheader("System Status")
        if dashboard.pipeline:
            st.success("✅ Pipeline Ready")
        else:
            st.warning("⚠️ Pipeline Not Initialized")
            
        # Quick Stats
        st.subheader("Quick Stats")
        if os.path.exists("experiments/metrics.csv"):
            try:
                df = pd.read_csv("experiments/metrics.csv")
                st.metric("Total Videos Processed", len(df))
                if 'mota' in df.columns:
                    st.metric("Average MOTA", f"{df['mota'].mean():.3f}")
            except:
                st.info("No metrics data available")
        else:
            st.info("No experiments data found")

    # Main content area
    if page == "🏠 Dashboard":
        show_dashboard(dashboard)
    elif page == "📹 Video Processing":
        show_video_processing(dashboard)
    elif page == "📊 Results Analysis":
        show_results_analysis(dashboard)
    elif page == "⚙️ Configuration":
        show_configuration(dashboard)
    elif page == "📈 Metrics":
        show_metrics(dashboard)

def show_dashboard(dashboard):
    """Main dashboard view"""
    st.markdown('<h1 class="main-header">Player Re-Identification System</h1>', unsafe_allow_html=True)
    
    # Welcome message
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.info("🎯 Welcome to the Player Re-Identification System! Upload videos to start tracking players across multiple cameras.")
    
    # Key metrics
    st.subheader("📊 System Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Detection Model", "YOLOv11")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Tracking Algorithm", "Kalman Filter")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Re-ID Features", "Multi-Modal")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Matching Method", "Hungarian")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Recent activity
    st.subheader("🕒 Recent Activity")
    if os.path.exists("experiments/metrics.csv"):
        try:
            df = pd.read_csv("experiments/metrics.csv")
            if not df.empty:
                st.dataframe(df.tail(5), use_container_width=True)
            else:
                st.info("No recent experiments found")
        except:
            st.info("No experiment data available")
    else:
        st.info("Start your first experiment to see activity here")

def show_video_processing(dashboard):
    """Video processing interface"""
    st.title("📹 Video Processing")
    
    # Configuration loading
    st.subheader("1. Load Configuration")
    config_file = st.file_uploader("Upload configuration file (YAML)", type=['yaml', 'yml'])
    
    if config_file:
        # Save uploaded file temporarily
        config_path = "temp_config.yaml"
        with open(config_path, "wb") as f:
            f.write(config_file.getbuffer())
        
        if dashboard.load_config(config_path):
            st.success("✅ Configuration loaded successfully!")
            
            # Initialize pipeline
            if st.button("Initialize Pipeline"):
                with st.spinner("Initializing pipeline..."):
                    if dashboard.initialize_pipeline():
                        st.success("✅ Pipeline initialized successfully!")
                    else:
                        st.error("❌ Failed to initialize pipeline")
    
    # Video upload
    st.subheader("2. Upload Video")
    video_file = st.file_uploader("Upload video file", type=['mp4', 'avi', 'mov', 'mkv'])
    
    if video_file and dashboard.pipeline:
        st.success("✅ Video uploaded successfully!")
        
        # Processing options
        st.subheader("3. Processing Options")
        col1, col2 = st.columns(2)
        
        with col1:
            confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.1)
            max_tracks = st.number_input("Max Tracks", min_value=1, max_value=50, value=20)
        
        with col2:
            save_annotations = st.checkbox("Save Annotations", value=True)
            save_metrics = st.checkbox("Save Metrics", value=True)
        
        # Process button
        if st.button("🚀 Start Processing", type="primary"):
            with st.spinner("Processing video..."):
                try:
                    # Save video temporarily
                    video_path = f"temp_video_{int(time.time())}.mp4"
                    with open(video_path, "wb") as f:
                        f.write(video_file.getbuffer())
                    
                    # Update config with processing options
                    dashboard.config['detection']['confidence_threshold'] = confidence_threshold
                    dashboard.config['tracking']['max_tracks'] = max_tracks
                    dashboard.config['output']['save_annotations'] = save_annotations
                    dashboard.config['output']['save_metrics'] = save_metrics
                    
                    # Process video
                    results = dashboard.pipeline.process_video(video_path)
                    
                    st.success("✅ Processing completed!")
                    
                    # Show results
                    if results:
                        st.subheader("📊 Processing Results")
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Tracks Detected", results.get('num_tracks', 0))
                        with col2:
                            st.metric("Frames Processed", results.get('num_frames', 0))
                        with col3:
                            st.metric("Processing Time", f"{results.get('processing_time', 0):.2f}s")
                    
                    # Cleanup
                    os.remove(video_path)
                    if os.path.exists("temp_config.yaml"):
                        os.remove("temp_config.yaml")
                        
                except Exception as e:
                    st.error(f"❌ Processing failed: {e}")

def show_results_analysis(dashboard):
    """Results analysis and visualization"""
    st.title("📊 Results Analysis")
    
    # Load results
    if os.path.exists("experiments/metrics.csv"):
        df = pd.read_csv("experiments/metrics.csv")
        
        if not df.empty:
            st.subheader("📈 Performance Metrics")
            
            # Metrics overview
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Average MOTA", f"{df['mota'].mean():.3f}")
            with col2:
                st.metric("Average MOTP", f"{df['motp'].mean():.3f}")
            with col3:
                st.metric("Average IDF1", f"{df['idf1'].mean():.3f}")
            with col4:
                st.metric("Average Precision", f"{df['precision'].mean():.3f}")
            
            # Performance trends
            st.subheader("📊 Performance Trends")
            
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                fig = px.line(df, x='timestamp', y=['mota', 'motp', 'idf1'], 
                            title="Performance Metrics Over Time")
                st.plotly_chart(fig, use_container_width=True)
            
            # Correlation matrix
            st.subheader("🔗 Metric Correlations")
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                corr_matrix = df[numeric_cols].corr()
                fig = px.imshow(corr_matrix, 
                              title="Correlation Matrix",
                              color_continuous_scale='RdBu')
                st.plotly_chart(fig, use_container_width=True)
            
            # Detailed results table
            st.subheader("📋 Detailed Results")
            st.dataframe(df, use_container_width=True)
            
        else:
            st.info("No results data available")
    else:
        st.info("No experiment results found. Run a video processing task first.")

def show_configuration(dashboard):
    """Configuration management"""
    st.title("⚙️ Configuration")
    
    # Current configuration
    st.subheader("Current Configuration")
    
    if dashboard.config:
        # Display current config
        st.json(dashboard.config)
        
        # Edit configuration
        st.subheader("Edit Configuration")
        
        # Detection settings
        st.write("**Detection Settings**")
        col1, col2 = st.columns(2)
        
        with col1:
            confidence = st.slider("Confidence Threshold", 0.0, 1.0, 
                                 dashboard.config.get('detection', {}).get('confidence_threshold', 0.5))
            nms_threshold = st.slider("NMS Threshold", 0.0, 1.0, 
                                    dashboard.config.get('detection', {}).get('nms_threshold', 0.4))
        
        with col2:
            model_path = st.text_input("Model Path", 
                                     dashboard.config.get('detection', {}).get('model_path', 'weights/yolov11.pt'))
            input_size = st.number_input("Input Size", min_value=320, max_value=1280, 
                                       value=dashboard.config.get('detection', {}).get('input_size', 640))
        
        # Tracking settings
        st.write("**Tracking Settings**")
        col1, col2 = st.columns(2)
        
        with col1:
            max_tracks = st.number_input("Max Tracks", min_value=1, max_value=100, 
                                       value=dashboard.config.get('tracking', {}).get('max_tracks', 20))
            max_age = st.number_input("Max Age", min_value=1, max_value=100, 
                                    value=dashboard.config.get('tracking', {}).get('max_age', 30))
        
        with col2:
            min_hits = st.number_input("Min Hits", min_value=1, max_value=10, 
                                     value=dashboard.config.get('tracking', {}).get('min_hits', 3))
            iou_threshold = st.slider("IoU Threshold", 0.0, 1.0, 
                                    dashboard.config.get('tracking', {}).get('iou_threshold', 0.3))
        
        # Save configuration
        if st.button("💾 Save Configuration"):
            # Update config
            if 'detection' not in dashboard.config:
                dashboard.config['detection'] = {}
            if 'tracking' not in dashboard.config:
                dashboard.config['tracking'] = {}
            
            dashboard.config['detection'].update({
                'confidence_threshold': confidence,
                'nms_threshold': nms_threshold,
                'model_path': model_path,
                'input_size': input_size
            })
            
            dashboard.config['tracking'].update({
                'max_tracks': max_tracks,
                'max_age': max_age,
                'min_hits': min_hits,
                'iou_threshold': iou_threshold
            })
            
            # Save to file
            config_path = "configs/updated_config.yaml"
            with open(config_path, 'w') as f:
                yaml.dump(dashboard.config, f, default_flow_style=False)
            
            st.success(f"✅ Configuration saved to {config_path}")
    
    else:
        st.info("No configuration loaded. Please load a configuration file first.")

def show_metrics(dashboard):
    """Detailed metrics and analytics"""
    st.title("📈 Detailed Metrics")
    
    # Load comprehensive metrics
    if os.path.exists("experiments/summary_comprehensive_mot_metrics.csv"):
        df = pd.read_csv("experiments/summary_comprehensive_mot_metrics.csv")
        
        if not df.empty:
            st.subheader("🎯 MOT Metrics Summary")
            
            # Key metrics visualization
            metrics_to_plot = ['MOTA', 'MOTP', 'IDF1', 'Precision', 'Recall']
            available_metrics = [m for m in metrics_to_plot if m in df.columns]
            
            if available_metrics:
                fig = make_subplots(rows=1, cols=len(available_metrics), 
                                  subplot_titles=available_metrics)
                
                for i, metric in enumerate(available_metrics, 1):
                    fig.add_trace(
                        go.Bar(x=[metric], y=[df[metric].iloc[0]], name=metric),
                        row=1, col=i
                    )
                
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
            # Detailed metrics table
            st.subheader("📋 Comprehensive Metrics")
            st.dataframe(df, use_container_width=True)
            
            # Performance breakdown
            st.subheader("🔍 Performance Breakdown")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if 'ID_Switches' in df.columns:
                    st.metric("ID Switches", df['ID_Switches'].iloc[0])
                if 'Fragmentations' in df.columns:
                    st.metric("Fragmentations", df['Fragmentations'].iloc[0])
            
            with col2:
                if 'False_Positives' in df.columns:
                    st.metric("False Positives", df['False_Positives'].iloc[0])
                if 'False_Negatives' in df.columns:
                    st.metric("False Negatives", df['False_Negatives'].iloc[0])
            
        else:
            st.info("No comprehensive metrics data available")
    else:
        st.info("No comprehensive metrics found. Run experiments to generate detailed metrics.")

if __name__ == "__main__":
    main() 