import numpy as np
from src.tracking import PlayerTracker

def test_tracker_id_persistence():
    tracker = PlayerTracker('configs/config.yaml')
    # Simulate detections for 5 frames
    detections_seq = [
        [{'center': (100, 100)}, {'center': (200, 200)}],
        [{'center': (105, 102)}, {'center': (198, 203)}],
        [{'center': (110, 104)}, {'center': (195, 205)}],
        [{'center': (115, 108)}],  # One player leaves
        []  # No detections
    ]
    track_ids = set()
    for dets in detections_seq:
        tracks = tracker.update(dets)
        for t in tracks:
            track_ids.add(t['track_id'])
    assert len(track_ids) >= 2, "Should have at least two unique track IDs."
    # After no detections, tracks should persist for max_inactive frames
    for _ in range(tracker.max_inactive):
        tracks = tracker.update([])
    assert all(t['track_id'] in track_ids for t in tracks), "Track IDs should persist while active." 