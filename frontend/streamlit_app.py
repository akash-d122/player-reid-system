import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import os
import sys
import yaml
from pathlib import Path
import time
from datetime import datetime
import subprocess

# Page configuration
st.set_page_config(
    page_title="Player Re-Identification System",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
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
        margin: 0.5rem 0;
    }
    .status-success { color: #28a745; font-weight: bold; }
    .status-error { color: #dc3545; font-weight: bold; }
    .status-warning { color: #ffc107; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

def main():
    st.markdown('<h1 class="main-header">⚽ Player Re-Identification System</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    with st.sidebar:
        st.title("Navigation")
        page = st.selectbox(
            "Choose a page:",
            ["🏠 Dashboard", "📹 Process Video", "📊 View Results", "⚙️ Settings"]
        )
        
        st.markdown("---")
        st.subheader("System Status")
        
        # Check if required files exist
        if os.path.exists("scripts/run_pipeline.py"):
            st.success("✅ Pipeline script found")
        else:
            st.warning("⚠️ Pipeline script missing")
            
        if os.path.exists("configs/player_reid.yaml"):
            st.success("✅ Config file found")
        else:
            st.warning("⚠️ Config file missing")
    
    # Page routing
    if page == "🏠 Dashboard":
        show_dashboard()
    elif page == "📹 Process Video":
        show_video_processing()
    elif page == "📊 View Results":
        show_results()
    elif page == "⚙️ Settings":
        show_settings()

def show_dashboard():
    """Main dashboard view"""
    st.subheader("🎯 Welcome to Player Re-Identification System")
    
    # System overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Detection Model", "YOLOv11")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Tracking", "Kalman Filter")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Re-ID Features", "Multi-Modal")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Matching", "Hungarian")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Quick start guide
    st.subheader("🚀 Quick Start")
    st.info("""
    1. **Upload a video** in the "Process Video" tab
    2. **Configure settings** if needed
    3. **Run the pipeline** to detect and track players
    4. **View results** in the "View Results" tab
    """)
    
    # Recent activity
    st.subheader("📈 Recent Activity")
    if os.path.exists("experiments/metrics.csv"):
        try:
            df = pd.read_csv("experiments/metrics.csv")
            if not df.empty:
                st.dataframe(df.tail(3), use_container_width=True)
            else:
                st.info("No recent experiments found")
        except:
            st.info("No experiment data available")
    else:
        st.info("Start your first experiment to see activity here")

def show_video_processing():
    """Video processing interface"""
    st.subheader("📹 Video Processing")
    
    # Video upload
    uploaded_file = st.file_uploader(
        "Choose a video file", 
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Upload a video file to process for player detection and tracking"
    )
    
    if uploaded_file:
        st.success(f"✅ Uploaded: {uploaded_file.name}")
        
        # Processing options
        st.subheader("⚙️ Processing Options")
        
        col1, col2 = st.columns(2)
        
        with col1:
            confidence = st.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.1)
            max_tracks = st.number_input("Max Tracks", min_value=1, max_value=50, value=20)
        
        with col2:
            save_annotations = st.checkbox("Save Annotations", value=True)
            save_metrics = st.checkbox("Save Metrics", value=True)
        
        # Process button
        if st.button("🚀 Start Processing", type="primary"):
            with st.spinner("Processing video..."):
                try:
                    # Save uploaded file
                    video_path = f"temp_video_{int(time.time())}.mp4"
                    with open(video_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Run the pipeline
                    cmd = [
                        "python", "scripts/run_pipeline.py",
                        "--video_path", video_path,
                        "--confidence", str(confidence),
                        "--max_tracks", str(max_tracks)
                    ]
                    
                    # Create progress bar
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # Run subprocess
                    process = subprocess.Popen(
                        cmd, 
                        stdout=subprocess.PIPE, 
                        stderr=subprocess.PIPE,
                        text=True
                    )
                    
                    # Monitor progress
                    progress = 0
                    while process.poll() is None:
                        time.sleep(1)
                        progress += 10
                        if progress <= 100:
                            progress_bar.progress(progress)
                            status_text.text(f"Processing... {progress}%")
                    
                    # Get results
                    stdout, stderr = process.communicate()
                    
                    if process.returncode == 0:
                        st.success("✅ Processing completed successfully!")
                        status_text.text("✅ Complete!")
                        progress_bar.progress(100)
                        
                        # Show output
                        if stdout:
                            st.text("Output:")
                            st.code(stdout)
                    else:
                        st.error("❌ Processing failed!")
                        if stderr:
                            st.text("Error:")
                            st.code(stderr)
                    
                    # Cleanup
                    if os.path.exists(video_path):
                        os.remove(video_path)
                        
                except Exception as e:
                    st.error(f"❌ Error during processing: {e}")

def show_results():
    """Results visualization"""
    st.subheader("📊 Results Analysis")
    
    # Check for results files
    results_files = []
    if os.path.exists("experiments/metrics.csv"):
        results_files.append("experiments/metrics.csv")
    if os.path.exists("experiments/summary_comprehensive_mot_metrics.csv"):
        results_files.append("experiments/summary_comprehensive_mot_metrics.csv")
    
    if not results_files:
        st.info("No results found. Process a video first to see results.")
        return
    
    # Load and display results
    for file_path in results_files:
        st.write(f"**Results from: {file_path}**")
        
        try:
            df = pd.read_csv(file_path)
            
            if not df.empty:
                # Basic metrics
                st.subheader("📈 Key Metrics")
                
                # Find numeric columns for metrics
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    col1, col2, col3, col4 = st.columns(4)
                    
                    for i, col in enumerate(numeric_cols[:4]):
                        with [col1, col2, col3, col4][i]:
                            if col in df.columns:
                                value = df[col].iloc[0] if len(df) > 0 else 0
                                st.metric(col, f"{value:.3f}" if isinstance(value, float) else value)
                
                # Visualization
                st.subheader("📊 Performance Visualization")
                
                if len(numeric_cols) > 1:
                    # Correlation heatmap
                    corr_matrix = df[numeric_cols].corr()
                    fig = px.imshow(
                        corr_matrix,
                        title="Metric Correlations",
                        color_continuous_scale='RdBu'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Results table
                st.subheader("📋 Detailed Results")
                st.dataframe(df, use_container_width=True)
                
            else:
                st.info("No data in results file")
                
        except Exception as e:
            st.error(f"Error loading {file_path}: {e}")
    
    # Show annotated frames if available
    st.subheader("🖼️ Annotated Frames")
    annotated_dir = "experiments/annotated_pipeline_frames"
    
    if os.path.exists(annotated_dir):
        frame_files = [f for f in os.listdir(annotated_dir) if f.endswith(('.jpg', '.png'))]
        
        if frame_files:
            # Show first few frames
            cols = st.columns(min(3, len(frame_files)))
            for i, frame_file in enumerate(frame_files[:3]):
                with cols[i]:
                    frame_path = os.path.join(annotated_dir, frame_file)
                    st.image(frame_path, caption=frame_file, use_column_width=True)
        else:
            st.info("No annotated frames found")
    else:
        st.info("No annotated frames directory found")

def show_settings():
    """Configuration settings"""
    st.subheader("⚙️ System Settings")
    
    # Check current configuration
    config_path = "configs/player_reid.yaml"
    
    if os.path.exists(config_path):
        st.success("✅ Configuration file found")
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            st.subheader("Current Configuration")
            st.json(config)
            
            # Configuration editor
            st.subheader("Edit Configuration")
            
            # Detection settings
            st.write("**Detection Settings**")
            col1, col2 = st.columns(2)
            
            with col1:
                confidence = st.slider(
                    "Confidence Threshold", 
                    0.0, 1.0, 
                    config.get('detection', {}).get('confidence_threshold', 0.5)
                )
            
            with col2:
                nms_threshold = st.slider(
                    "NMS Threshold", 
                    0.0, 1.0, 
                    config.get('detection', {}).get('nms_threshold', 0.4)
                )
            
            # Tracking settings
            st.write("**Tracking Settings**")
            col1, col2 = st.columns(2)
            
            with col1:
                max_tracks = st.number_input(
                    "Max Tracks", 
                    min_value=1, max_value=100, 
                    value=config.get('tracking', {}).get('max_tracks', 20)
                )
            
            with col2:
                max_age = st.number_input(
                    "Max Age", 
                    min_value=1, max_value=100, 
                    value=config.get('tracking', {}).get('max_age', 30)
                )
            
            # Save configuration
            if st.button("💾 Save Configuration"):
                # Update config
                if 'detection' not in config:
                    config['detection'] = {}
                if 'tracking' not in config:
                    config['tracking'] = {}
                
                config['detection'].update({
                    'confidence_threshold': confidence,
                    'nms_threshold': nms_threshold
                })
                
                config['tracking'].update({
                    'max_tracks': max_tracks,
                    'max_age': max_age
                })
                
                # Save to file
                with open(config_path, 'w') as f:
                    yaml.dump(config, f, default_flow_style=False)
                
                st.success("✅ Configuration saved successfully!")
                
        except Exception as e:
            st.error(f"Error loading configuration: {e}")
    else:
        st.warning("⚠️ Configuration file not found")
        st.info("Create a configuration file at 'configs/player_reid.yaml'")

if __name__ == "__main__":
    main() 