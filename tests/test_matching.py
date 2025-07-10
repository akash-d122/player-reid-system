import numpy as np
from src.matching import PlayerMatcher

def make_dummy_player(center, embedding, lbp_hist, hog, pose):
    return {
        'center': center,
        'embedding': embedding,
        'lbp_hist': lbp_hist,
        'hog': hog,
        'pose_keypoints': pose,
        'velocity': (0, 0),
    }

def test_match_players():
    np.random.seed(42)
    players1 = [
        make_dummy_player((10, 10), np.random.rand(512), np.random.rand(256), np.random.rand(100), np.random.rand(17, 2)),
        make_dummy_player((50, 50), np.random.rand(512), np.random.rand(256), np.random.rand(100), np.random.rand(17, 2)),
    ]
    players2 = [
        make_dummy_player((12, 11), np.random.rand(512), np.random.rand(256), np.random.rand(100), np.random.rand(17, 2)),
        make_dummy_player((48, 52), np.random.rand(512), np.random.rand(256), np.random.rand(100), np.random.rand(17, 2)),
    ]
    matcher = PlayerMatcher('configs/config.yaml')
    matches = matcher.match_players(players1, players2)
    assert len(matches) > 0, "No matches found" 