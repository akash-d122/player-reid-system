# Player Re-Identification System

A modular, production-ready computer vision framework for multi-camera player re-identification in sports videos. Combines YOLOv11 detection, multi-modal feature extraction, and hierarchical matching (spatial, temporal, visual) for robust cross-camera player mapping.

## Features
- YOLOv11-based player detection
- Visual, spatial, and temporal feature extraction
- Hierarchical matching pipeline (Hungarian algorithm, etc.)
- Kalman filter-based tracking
- Annotated video visualization
- Modular, extensible design

## Setup Instructions

1. **Clone the repository**
2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## File Locations

- **YOLOv11 Weights**: Place your model file at `weights/yolov11.pt` (create the `weights/` directory if it does not exist).
- **Video Files**: Place your video files in the project root:
  - `tacticam.mp4`
  - `broadcast.mp4`
  - `15sec_input_720p.mp4`

## Switching Between Assignment Options

Open `scripts/run_pipeline.py` and set the following variables at the top of the script:

- For **Option 1: Cross-Camera Mapping**:
  ```python
  USE_CROSS_CAMERA = True
  video_path_cam1 = Path("tacticam.mp4")
  video_path_cam2 = Path("broadcast.mp4")
  ```
- For **Option 2: Single-Feed ReID**:
  ```python
  USE_CROSS_CAMERA = False
  video_path_single = Path("15sec_input_720p.mp4")
  ```

Then run the pipeline as usual:
```bash
python scripts/run_pipeline.py
```

## Running Player Detection

1. Place your YOLOv11 weights file at `weights/yolov11.pt` (or update the path in `scripts/run_detection.py`).
2. Place a test video at `test_video.mp4` (or update the path in the script).
3. Run the detection script:
   ```bash
   python scripts/run_detection.py
   ```
4. Annotated frames will be saved to `experiments/annotated_frames/`.

## Running the Full Re-ID Pipeline

1. Ensure you have the correct video files and YOLOv11 weights as described above.
2. Run the pipeline script:
   ```bash
   python scripts/run_pipeline.py
   ```
3. Annotated frames for both cameras and tracks will be saved to `experiments/annotated_pipeline_frames/`.

## 🎨 Web Frontend (Streamlit)

The system includes a modern web interface built with Streamlit for easy interaction and visualization.

### Quick Start with Frontend

1. **Install frontend dependencies:**
   ```bash
   pip install streamlit pandas plotly pyyaml numpy
   ```

2. **Launch the frontend:**
   ```bash
   python run_frontend.py
   ```
   Or run directly:
   ```bash
   streamlit run frontend/streamlit_app.py
   ```

3. **Open your browser** and go to: `http://localhost:8501`

### Frontend Features

- **📹 Video Upload & Processing**: Easy video upload with processing options
- **📊 Real-time Results**: Live visualization of processing results and metrics
- **🎯 Interactive Dashboard**: Beautiful dashboard with system overview
- **⚙️ Configuration Management**: Easy configuration editing through the UI
- **📈 Performance Analytics**: Comprehensive metrics and visualization

### Frontend Navigation

- **🏠 Dashboard**: System overview and quick start guide
- **📹 Process Video**: Upload and process videos
- **📊 View Results**: Analyze processing results and metrics
- **⚙️ Settings**: Configure system parameters

### Testing the Frontend

Run the frontend test suite:
```bash
python test_frontend.py
```

## Directory Structure

- `src/` - Core modules (detection, features, matching, tracking, visualization, utils)
- `configs/` - YAML config files for hyperparameters
- `experiments/` - Results, metrics, plots
- `docs/` - Architecture diagrams, writeups
- `tests/` - Unit tests
- `frontend/` - Streamlit web interface
- `run_frontend.py` - Frontend launcher script
- `test_frontend.py` - Frontend test suite 