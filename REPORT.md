# Technical Report: Player Re-Identification System

## Approach and Methodology

I focused on making the system modular and clear. I used YOLOv11 for player detection. After detection, I extracted features for each player. I matched identities across frames and cameras using hierarchical matching. For tracking, I used a Kalman filter to keep identities consistent over time.

## Techniques Tried and Outcomes

- **YOLOv11 for detection:**
  - Fast and accurate. Worked well for most sports footage.
- **Feature extraction:**
  - I tried both simple color histograms and deep features. Deep features gave better results, especially with similar uniforms.
- **Hierarchical matching:**
  - Helped reduce identity switches. Matching first by appearance, then by motion, worked best.
- **Kalman filter tracking:**
  - Smoothed out noisy detections. Helped keep IDs stable, even with occlusions.

## Challenges

- **Large file handling:**
  - Keeping model weights and virtual environments out of git took some extra steps.
- **Re-identification across cameras:**
  - Appearance changes and camera angles made matching tough. Deep features helped, but it’s still not perfect.
- **Evaluation:**
  - Getting MOT metrics to work with my output format took some tweaking.

## What Remains / Next Steps

The core system works, but there’s room to improve:
- I’d like to try more advanced re-ID models for better cross-camera matching.
- More robust handling of occlusions and lost tracks would help.
- With more time, I’d add a simple UI for visualizing results and tuning parameters.

If you have questions or want to extend the project, the code and docs should make it easy to get started. 