import numpy as np
import cv2
import pytest
from src.features import PlayerFeatureExtractor

def test_extract_visual_features():
    img = cv2.imread('tests/sample_frame.jpg')
    assert img is not None, "Sample image not found."
    # Dummy bbox: center crop
    h, w = img.shape[:2]
    x1, y1, x2, y2 = w//4, h//4, 3*w//4, 3*h//4
    crop = img[y1:y2, x1:x2]
    extractor = PlayerFeatureExtractor(device='cpu')
    feats = extractor.extract_features(crop, [x1, y1, x2, y2], {'frame': {'width': w, 'height': h}, 'previous_positions': []})
    hist = feats['histogram']
    emb = feats['embedding']
    lbp_hist = feats['lbp_hist']
    hog_feat = feats['hog']
    pose = feats['pose_keypoints']
    assert hist.shape == (512,), f"Expected hist shape (512,), got {hist.shape}"
    assert emb.shape == (512,), f"Expected embedding shape (512,), got {emb.shape}"
    assert lbp_hist.shape == (256,), f"Expected LBP hist shape (256,), got {lbp_hist.shape}"
    assert hog_feat.ndim == 1, f"HOG should be 1D, got {hog_feat.shape}"
    assert pose.shape == (17, 2), f"Expected pose keypoints shape (17,2), got {pose.shape}" 