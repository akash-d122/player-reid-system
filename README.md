# Player Re-Identification System for Sports Footage

This project solves player re-identification in sports videos. It works for both single and multi-camera setups. I use a YOLOv11 model for detection, then extract features, match identities, and track players with a Kalman filter.

## Setup

1. **Clone the repo:**
   ```sh
   git clone <your-repo-url>
   cd player-reid-system
   ```
2. **Create a virtual environment (recommended):**
   ```sh
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```
4. **Download model weights:**
   - Place your YOLOv11 weights file in the `weights/` directory. Name it `yolov11.pt`.
   - The directory is kept for local use but not tracked in git.

## Running the Code

- **Main script:**
  ```sh
  python main.py --input <video_or_folder> --output <output_folder>
  ```
  - Replace `<video_or_folder>` with your video file or folder of images.
  - Replace `<output_folder>` with where you want results saved.

- **Evaluation:**
  ```sh
  python evaluate.py --results <output_folder> --gt <ground_truth_folder>
  ```

- **Config:**
  - You can adjust parameters in `config.yaml`.

## Project Structure

- `main.py` — Entry point for detection, feature extraction, and tracking.
- `models/` — Model loading and inference code.
- `trackers/` — Kalman filter and matching logic.
- `utils/` — Helper functions.
- `weights/` — Place your YOLOv11 weights here (not tracked in git).
- `experiments/` — Results, metrics, and logs.
- `requirements.txt` — All dependencies.

## Requirements

- Python 3.8+
- See `requirements.txt` for all packages.

## Notes

- No large files or virtual environments are tracked in git.
- The code is modular and easy to extend.
- For any issues, check the README or open an issue. 