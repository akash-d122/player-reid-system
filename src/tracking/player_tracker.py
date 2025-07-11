import logging
from typing import List, Dict, Any, Optional
import numpy as np
from filterpy.kalman import KalmanFilter
import yaml
from pathlib import Path
from src.utils.setup_logging import setup_logging
import traceback

class Track:
    def __init__(self, track_id: int, initial_center: np.ndarray, kf_params: dict):
        self.track_id = track_id
        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        # Enforce float32 dtype for all matrices
        self.kf.F = np.array([[1, 0, 1, 0],
                              [0, 1, 0, 1],
                              [0, 0, 1, 0],
                              [0, 0, 0, 1]], dtype=np.float32)
        self.kf.H = np.array([[1, 0, 0, 0],
                              [0, 1, 0, 0]], dtype=np.float32)
        self.kf.R = np.eye(2, dtype=np.float32) * kf_params['measurement_noise']
        self.kf.P = np.eye(4, dtype=np.float32) * kf_params['initial_covariance']
        self.kf.Q = np.eye(4, dtype=np.float32) * kf_params['process_noise']
        self.kf.x = np.zeros((4, 1), dtype=np.float32)
        self.kf.x[:2] = np.array(initial_center, dtype=np.float32).reshape(2, 1)
        self.kf.x[2:] = 0
        self.time_since_update = 0
        self.active = True

    def _enforce_state_types(self, logger=None):
        # Helper to enforce float32 dtype for all state arrays
        try:
            self.kf.x = self.kf.x.astype(np.float32)
            self.kf.F = self.kf.F.astype(np.float32)
            self.kf.H = self.kf.H.astype(np.float32)
            self.kf.R = self.kf.R.astype(np.float32)
            self.kf.P = self.kf.P.astype(np.float32)
            self.kf.Q = self.kf.Q.astype(np.float32)
            if logger:
                logger.debug(f"Track {self.track_id} Kalman state dtypes: x={self.kf.x.dtype}, F={self.kf.F.dtype}, H={self.kf.H.dtype}, R={self.kf.R.dtype}, P={self.kf.P.dtype}, Q={self.kf.Q.dtype}")
        except Exception as e:
            if logger:
                logger.error(f"Track {self.track_id} failed dtype enforcement: {e}")

    def predict(self, logger=None):
        self._enforce_state_types(logger)
        try:
            self.kf.predict()
            self.time_since_update += 1
        except Exception as e:
            if logger:
                logger.error(f"Track {self.track_id} Kalman predict failed: {e}")
        return self.kf.x[:2].reshape(-1)

    def update(self, center: np.ndarray, logger=None):
        self._enforce_state_types(logger)
        try:
            # Check for string type before conversion
            if isinstance(center, (str, bytes)):
                if logger:
                    logger.error(f"Track {self.track_id} update received string/bytes center: {center} - Replacing with zeros.")
                center = [0.0, 0.0]
            elif isinstance(center, np.ndarray) and center.dtype.kind in {'U', 'S', 'O'}:
                if logger:
                    logger.error(f"Track {self.track_id} update received center with string/object dtype: {center} - Replacing with zeros.")
                center = [0.0, 0.0]
            
            # Convert to float32 array
            center = np.array(center, dtype=np.float32)
            
            # Check for invalid shape or values
            if center.shape != (2,) or np.any(np.isnan(center)) or np.any(np.isinf(center)):
                if logger:
                    logger.error(f"Track {self.track_id} update received invalid center: shape={center.shape}, contains NaN/Inf={np.any(np.isnan(center)) or np.any(np.isinf(center))} - Replacing with zeros.")
                center = np.array([0.0, 0.0], dtype=np.float32)
            
            # Log the center before update
            if logger:
                logger.debug(f"Track {self.track_id} updating with center: {center}, dtype={center.dtype}")
            
            # Update the Kalman filter
            self.kf.update(center)
            self.time_since_update = 0
            self.active = True
        except Exception as e:
            if logger:
                logger.error(f"Track {self.track_id} Kalman update failed: {e}")
                logger.error(f"Center value: {center}, type: {type(center)}, dtype: {getattr(center, 'dtype', None)}")
                logger.error(f"Kalman state: x={self.kf.x}, P={self.kf.P}, F={self.kf.F}, Q={self.kf.Q}")

    def get_center(self):
        try:
            # Ensure the state vector is float32
            if not isinstance(self.kf.x, np.ndarray) or self.kf.x.dtype != np.float32:
                self.kf.x = np.array(self.kf.x, dtype=np.float32)
            
            # Extract and reshape the center coordinates
            center = self.kf.x[:2].reshape(-1)
            
            # Ensure the result is a float32 array with shape (2,)
            if center.shape != (2,):
                center = np.array([0.0, 0.0], dtype=np.float32)
            elif center.dtype != np.float32:
                center = center.astype(np.float32)
            
            # Check for NaN or Inf values
            if np.any(np.isnan(center)) or np.any(np.isinf(center)):
                center = np.array([0.0, 0.0], dtype=np.float32)
                
            return center
        except Exception as e:
            # Return zeros if any error occurs
            return np.array([0.0, 0.0], dtype=np.float32)

class PlayerTracker:
    """
    Kalman filter-based tracker for maintaining player identities across frames.
    """
    def __init__(self, config_path: str = 'configs/config.yaml') -> None:
        setup_logging()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = self._load_config(config_path)
        kf_cfg = self.config['tracking']['kalman']
        self.kf_params = {
            'process_noise': kf_cfg.get('process_noise', 1e-2),
            'measurement_noise': kf_cfg.get('measurement_noise', 1e-1),
            'initial_covariance': kf_cfg.get('initial_covariance', 1.0)
        }
        self.max_inactive = self.config['tracking'].get('max_inactive_frames', 10)
        self.tracks: List[Track] = []
        self.next_id = 1

    def _check_and_fix_array(self, arr, name, expected_shape=None):
        self.logger.debug(f"Kalman check: {name}: repr={repr(arr)}, type={type(arr)}, dtype={getattr(arr, 'dtype', None)}")
        # Check for string dtype or object
        if hasattr(arr, 'dtype') and (arr.dtype.kind == 'U' or arr.dtype.kind == 'O'):
            self.logger.error(f"Kalman check: {name} has invalid dtype {arr.dtype}, replacing with zeros. Value: {arr}")
            if expected_shape is not None:
                return np.zeros(expected_shape, dtype=np.float32)
            else:
                return np.zeros_like(arr, dtype=np.float32)
        # Check for any string in array
        if isinstance(arr, np.ndarray) and np.any([isinstance(x, str) for x in arr.flat]):
            self.logger.error(f"Kalman check: {name} contains string value, replacing with zeros. Value: {arr}")
            if expected_shape is not None:
                return np.zeros(expected_shape, dtype=np.float32)
            else:
                return np.zeros_like(arr, dtype=np.float32)
        # Check for NaN or Inf
        if isinstance(arr, np.ndarray) and (np.any(np.isnan(arr)) or np.any(np.isinf(arr))):
            self.logger.error(f"Kalman check: {name} contains NaN or Inf, replacing with zeros. Value: {arr}")
            if expected_shape is not None:
                return np.zeros(expected_shape, dtype=np.float32)
            else:
                return np.zeros_like(arr, dtype=np.float32)
        return arr

    def _safe_float32(self, arr, name, expected_shape=None):
        self.logger.debug(f"Final Kalman entry check: {name}: repr={repr(arr)}, type={type(arr)}, dtype={getattr(arr, 'dtype', None)}")
        arr = np.asarray(arr)
        if arr.dtype.kind in ('U', 'O') or np.any([isinstance(x, str) for x in arr.flat]):
            self.logger.error(f"Final Kalman entry: {name} has invalid dtype {arr.dtype}, replacing with zeros. Value: {arr}")
            if expected_shape is not None:
                return np.zeros(expected_shape, dtype=np.float32)
            else:
                return np.zeros_like(arr, dtype=np.float32)
        try:
            arr = arr.astype(np.float32, copy=False)
        except Exception as e:
            self.logger.error(f"Final Kalman entry: Failed to cast {name} to float32: {e}. Value: {arr}")
            if expected_shape is not None:
                return np.zeros(expected_shape, dtype=np.float32)
            else:
                return np.zeros_like(arr, dtype=np.float32)
        return arr

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Update tracker with new detections. Returns list of tracks with IDs, predicted centers, and confidence.
        Args:
            detections (List[Dict]): Each dict must have 'center' (x, y)
        Returns:
            List[Dict]: Each dict has 'track_id', 'center', and 'confidence'
        """
        if detections is None:
            self.logger.error("Detections input is None. Skipping update.")
            return []
        
        # Debug log all detections to identify potential issues
        self.logger.debug(f"Received {len(detections)} detections for update")
        for i, det in enumerate(detections):
            self.logger.debug(f"Detection {i} keys: {list(det.keys())}")
            if 'center' in det:
                center_val = det['center']
                self.logger.debug(f"Detection {i} center: {center_val}, type={type(center_val)}, dtype={getattr(center_val, 'dtype', None)}")
                # Check if center is a string or has string dtype
                if isinstance(center_val, str) or (hasattr(center_val, 'dtype') and center_val.dtype.kind == 'U'):
                    self.logger.error(f"Detection {i} has string center: {center_val}. This will cause dtype mismatch.")

        valid_detections = []
        for i, det in enumerate(detections):
            self.logger.debug(f"Detection {i} dict: {det}")
            center = det.get('center', None)
            self.logger.debug(f"Detection {i} center: value={center}, type={type(center)}")
            
            # Extra check for string type center before conversion
            if isinstance(center, str):
                self.logger.error(f"Detection {i} has string center value: '{center}'. Converting to zeros.")
                center = [0.0, 0.0]
            elif isinstance(center, np.ndarray) and center.dtype.kind == 'U':
                self.logger.error(f"Detection {i} has string array center: {center}. Converting to zeros.")
                center = [0.0, 0.0]
                
            # Convert to float32 numpy array, or replace with dummy if invalid
            try:
                arr = np.array(center, dtype=np.float32)
                if arr.shape != (2,) or np.any(np.isnan(arr)):
                    raise ValueError(f"Invalid center shape or NaN: {arr}")
            except Exception as e:
                self.logger.error(f"Detection {i} center invalid ({center}): {e}. Replacing with [0.0, 0.0].")
                arr = np.array([0.0, 0.0], dtype=np.float32)
            det['center'] = arr
            self.logger.debug(f"Detection {i} center after conversion: value={arr}, dtype={arr.dtype}, shape={arr.shape}")
            valid_detections.append(det)
        if not valid_detections:
            self.logger.error("No valid detections after type/shape check. Skipping update.")
            return []
        det_centers = np.array([d['center'] for d in valid_detections], dtype=np.float32)
        # --- Type and value checks for track centers ---
        # First get all centers and check each one individually
        track_centers_list = []
        for idx, t in enumerate(self.tracks):
            try:
                center = t.get_center()
                # Check for string type before adding to list
                if isinstance(center, (str, bytes)):
                    self.logger.error(f"Track {idx} center is string/bytes: {center} - Replacing with zeros.")
                    center = np.array([0.0, 0.0], dtype=np.float32)
                    self.tracks[idx].active = False
                elif isinstance(center, np.ndarray) and center.dtype.kind in {'U', 'S', 'O'}:
                    self.logger.error(f"Track {idx} center has string/object dtype: {center} - Replacing with zeros.")
                    center = np.array([0.0, 0.0], dtype=np.float32)
                    self.tracks[idx].active = False
                # Force conversion to float32
                center = np.array(center, dtype=np.float32)
                if center.shape != (2,):
                    self.logger.error(f"Track {idx} center has invalid shape: {center.shape} - Replacing with zeros.")
                    center = np.array([0.0, 0.0], dtype=np.float32)
                    self.tracks[idx].active = False
                track_centers_list.append(center)
            except Exception as e:
                self.logger.error(f"Error getting center for track {idx}: {e} - Replacing with zeros.")
                track_centers_list.append(np.array([0.0, 0.0], dtype=np.float32))
                self.tracks[idx].active = False
        
        # Now create the track_centers array from the validated list
        track_centers = np.array(track_centers_list, dtype=np.float32) if track_centers_list else np.empty((0, 2), dtype=np.float32)
        self.logger.debug(f"Track centers array shape: {track_centers.shape}, dtype: {track_centers.dtype}")
        
        # Final check on the array
        for idx, c in enumerate(track_centers):
            if not np.issubdtype(c.dtype, np.floating):
                self.logger.error(f"Track {idx} center still has invalid dtype after conversion: {c.dtype}, value: {c}")
        # Log all tracks before update
        for j, trk in enumerate(self.tracks):
            self.logger.debug(f"Track {j} dict: {trk.__dict__ if hasattr(trk, '__dict__') else trk}")
            center = getattr(trk, 'center', None)
            self.logger.debug(f"Track {j} center: value={center}, type={type(center)}")
            try:
                arr = np.array(center, dtype=np.float32)
                if arr.shape != (2,) or np.any(np.isnan(arr)):
                    raise ValueError(f"Invalid center shape or NaN: {arr}")
            except Exception as e:
                self.logger.error(f"Track {j} center invalid ({center}): {e}. Replacing with [0.0, 0.0].")
                arr = np.array([0.0, 0.0], dtype=np.float32)
            if hasattr(trk, 'center'):
                trk.center = arr
            self.logger.debug(f"Track {j} center after conversion: value={arr}, dtype={arr.dtype}, shape={arr.shape}")
        # Before every Kalman filter call, cast and log all arrays
        for track in self.tracks:
            if hasattr(track, 'kf'):
                track.kf.x = self._safe_float32(track.kf.x, f'track {track.track_id} kf.x', expected_shape=track.kf.x.shape)
                if hasattr(track.kf, 'P'):
                    track.kf.P = self._safe_float32(track.kf.P, f'track {track.track_id} kf.P', expected_shape=track.kf.P.shape)
        for i, det in enumerate(valid_detections):
            if 'center' in det:
                det['center'] = self._safe_float32(det['center'], f'detection {i} center', expected_shape=(2,))
        # Predict all tracks
        for track in self.tracks:
            try:
                self.logger.debug(f"Before predict: track {track.track_id} kf.x={track.kf.x}, type={type(track.kf.x)}, dtype={getattr(track.kf.x, 'dtype', None)}, repr={repr(track.kf.x)}")
                self.logger.debug(f"Before predict: track {track.track_id} kf.P={track.kf.P}, type={type(track.kf.P)}, dtype={getattr(track.kf.P, 'dtype', None)}, repr={repr(track.kf.P)}")
                self.logger.debug(f"Before predict: track {track.track_id} kf.F={track.kf.F}, type={type(track.kf.F)}, dtype={getattr(track.kf.F, 'dtype', None)}, repr={repr(track.kf.F)}")
                self.logger.debug(f"Before predict: track {track.track_id} kf.Q={track.kf.Q}, type={type(track.kf.Q)}, dtype={getattr(track.kf.Q, 'dtype', None)}, repr={repr(track.kf.Q)}")
                track.kf.predict()
                self.logger.debug(f"After predict: track {track.track_id} kf.x={track.kf.x}, kf.P={track.kf.P}")
            except Exception as e:
                self.logger.error(f"Kalman predict failed for track {track.track_id}: {e}\n{traceback.format_exc()}\nState: x={track.kf.x}, P={track.kf.P}, F={track.kf.F}, Q={track.kf.Q}")
                continue
        # Associate detections to tracks (nearest neighbor)
        assigned_tracks = set()
        assigned_dets = set()
        if len(self.tracks) > 0:
            # Check for string/object dtype before np.linalg.norm
            if (track_centers.dtype.kind in {'U', 'S', 'O'} or det_centers.dtype.kind in {'U', 'S', 'O'}):
                self.logger.error(f"track_centers or det_centers has string/object dtype. track_centers: {track_centers}, det_centers: {det_centers}")
                return []
            dists = np.linalg.norm(track_centers[:, None, :] - det_centers[None, :, :], axis=2)
            for t_idx, t in enumerate(self.tracks):
                d_idx = np.argmin(dists[t_idx])
                if d_idx not in assigned_dets and dists[t_idx, d_idx] < 50:  # 50 px threshold
                    try:
                        # Get the detection center and ensure it's a float32 array
                        det_center = det_centers[d_idx]
                        # Extra check for string type
                        if isinstance(det_center, (str, bytes)) or (isinstance(det_center, np.ndarray) and det_center.dtype.kind in {'U', 'S', 'O'}):
                            self.logger.error(f"Detection center for track {t.track_id} has string/bytes type: {det_center} - Replacing with zeros.")
                            det_center = np.array([0.0, 0.0], dtype=np.float32)
                        
                        # Convert to float32 array and check for validity
                        z = np.array(det_center, dtype=np.float32)
                        if z.shape != (2,) or np.any(np.isnan(z)) or np.any(np.isinf(z)):
                            self.logger.error(f"Invalid measurement for track {t.track_id}: shape={z.shape}, contains NaN/Inf={np.any(np.isnan(z)) or np.any(np.isinf(z))} - Replacing with zeros.")
                            z = np.array([0.0, 0.0], dtype=np.float32)
                        
                        # Final safety check
                        z = self._check_and_fix_array(z, f"update measurement z for track {t.track_id}", expected_shape=(2,))
                        
                        # Log all relevant information
                        self.logger.debug(f"Before update: track {t.track_id} kf.x={t.kf.x}, type={type(t.kf.x)}, dtype={getattr(t.kf.x, 'dtype', None)}, repr={repr(t.kf.x)}")
                        self.logger.debug(f"Before update: track {t.track_id} kf.P={t.kf.P}, type={type(t.kf.P)}, dtype={getattr(t.kf.P, 'dtype', None)}, repr={repr(t.kf.P)}")
                        self.logger.debug(f"Before update: track {t.track_id} kf.F={t.kf.F}, type={type(t.kf.F)}, dtype={getattr(t.kf.F, 'dtype', None)}, repr={repr(t.kf.F)}")
                        self.logger.debug(f"Before update: track {t.track_id} kf.Q={t.kf.Q}, type={type(t.kf.Q)}, dtype={getattr(t.kf.Q, 'dtype', None)}, repr={repr(t.kf.Q)}")
                        self.logger.debug(f"Before update: track {t.track_id} measurement z={z}, type={type(z)}, dtype={getattr(z, 'dtype', None)}, repr={repr(z)}")
                        
                        # Ensure all Kalman filter matrices are float32
                        t._enforce_state_types(self.logger)
                        
                        # Update the Kalman filter
                        t.kf.update(z)
                        self.logger.debug(f"After update: track {t.track_id} kf.x={t.kf.x}, kf.P={t.kf.P}")
                    except Exception as e:
                        self.logger.error(f"Kalman update failed for track {t.track_id}: {e}\n{traceback.format_exc()}\nState: x={t.kf.x}, P={t.kf.P}, F={t.kf.F}, Q={t.kf.Q}, z={z}")
                        continue
                    assigned_tracks.add(t_idx)
                    assigned_dets.add(d_idx)
                    self.logger.info(f"Track {t.track_id} updated with detection {d_idx} at {det_centers[d_idx]}")
        # Occlusion handling: try to recover inactive tracks
        for d_idx, center in enumerate(det_centers):
            if d_idx not in assigned_dets:
                # Try to match to recently inactive tracks
                recovered = False
                for track in self.tracks:
                    t_center = track.get_center()
                    if isinstance(t_center, (str, bytes)) or (isinstance(t_center, np.ndarray) and t_center.dtype.kind in {'U', 'S', 'O'}):
                        self.logger.error(f"Inactive track center has string/object dtype: {t_center} (type: {type(t_center)}) - Skipping track.")
                        continue
                    if not track.active and np.linalg.norm(t_center - center) < 50:
                        try:
                            # Get the detection center and ensure it's a float32 array
                            det_center = center
                            # Extra check for string type
                            if isinstance(det_center, (str, bytes)) or (isinstance(det_center, np.ndarray) and det_center.dtype.kind in {'U', 'S', 'O'}):
                                self.logger.error(f"Detection center for inactive track {track.track_id} has string/bytes type: {det_center} - Replacing with zeros.")
                                det_center = np.array([0.0, 0.0], dtype=np.float32)
                            
                            # Convert to float32 array and check for validity
                            z = np.array(det_center, dtype=np.float32)
                            if z.shape != (2,) or np.any(np.isnan(z)) or np.any(np.isinf(z)):
                                self.logger.error(f"Invalid measurement for inactive track {track.track_id}: shape={z.shape}, contains NaN/Inf={np.any(np.isnan(z)) or np.any(np.isinf(z))} - Replacing with zeros.")
                                z = np.array([0.0, 0.0], dtype=np.float32)
                            
                            # Final safety check
                            z = self._check_and_fix_array(z, f"update measurement z for track {track.track_id}", expected_shape=(2,))
                            
                            # Log all relevant information
                            self.logger.debug(f"Before update: track {track.track_id} kf.x={track.kf.x}, type={type(track.kf.x)}, dtype={getattr(track.kf.x, 'dtype', None)}, repr={repr(track.kf.x)}")
                            self.logger.debug(f"Before update: track {track.track_id} kf.P={track.kf.P}, type={type(track.kf.P)}, dtype={getattr(track.kf.P, 'dtype', None)}, repr={repr(track.kf.P)}")
                            self.logger.debug(f"Before update: track {track.track_id} kf.F={track.kf.F}, type={type(track.kf.F)}, dtype={getattr(track.kf.F, 'dtype', None)}, repr={repr(track.kf.F)}")
                            self.logger.debug(f"Before update: track {track.track_id} kf.Q={track.kf.Q}, type={type(track.kf.Q)}, dtype={getattr(track.kf.Q, 'dtype', None)}, repr={repr(track.kf.Q)}")
                            self.logger.debug(f"Before update: track {track.track_id} measurement z={z}, type={type(z)}, dtype={getattr(z, 'dtype', None)}, repr={repr(z)}")
                            
                            # Ensure all Kalman filter matrices are float32
                            track._enforce_state_types(self.logger)
                            
                            # Update the Kalman filter
                            track.kf.update(z)
                            self.logger.debug(f"After update: track {track.track_id} kf.x={track.kf.x}, kf.P={track.kf.P}")
                        except Exception as e:
                            self.logger.error(f"Kalman update failed for track {track.track_id}: {e}\n{traceback.format_exc()}\nState: x={track.kf.x}, P={track.kf.P}, F={track.kf.F}, Q={track.kf.Q}, z={z}")
                            continue
                        track.active = True
                        track.time_since_update = 0
                        self.logger.info(f"Recovered inactive track {track.track_id} at {center}")
                        recovered = True
                        break
                if not recovered:
                    new_track = Track(self.next_id, center, self.kf_params)
                    self.tracks.append(new_track)
                    self.logger.info(f"Created new track {self.next_id} at {center}")
                    self.next_id += 1
        # Mark tracks as inactive if not updated
        for t_idx, track in enumerate(self.tracks):
            if t_idx not in assigned_tracks:
                track.time_since_update += 1
                if track.time_since_update > self.max_inactive:
                    track.active = False
                    self.logger.info(f"Track {track.track_id} marked inactive (no update for {track.time_since_update} frames)")
        self._remove_inactive()
        return [{'track_id': t.track_id, 'center': t.get_center(), 'confidence': 1.0 if t.active else 0.5} for t in self.tracks if t.active]

    def _remove_inactive(self):
        before = len(self.tracks)
        self.tracks = [t for t in self.tracks if t.active]
        after = len(self.tracks)
        if after < before:
            self.logger.info(f"Removed {before - after} inactive tracks.")

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)