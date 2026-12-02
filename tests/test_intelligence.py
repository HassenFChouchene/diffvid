"""Fast CPU unit tests for pure-vision public core upgrades:
  1. Object-centric shifted-start rescue (`object_diff._object_centric_rescue`)
  2. Clean NOT_PLACED vs UNPICKED role distinction (`object_diff.compare_objects`)
  3. Fast public robot mask propagation & static background bleed stripping (`robot_mask`)
"""
import numpy as np

from rollout_diff.object_diff import compare_objects
from rollout_diff.robot_mask import _keyframe_indices, _propagate_keyframes_to_grid, _strip_static_bg_bleed


def test_object_centric_rescue_catches_shifted_start_unmoved_object_only():
    """1-ref object-centric matching catches an unmoved task object at a shifted start spot,
    while ignoring unrelated random background clutter that A never cleared."""
    rng = np.random.default_rng(42)
    bg_vec = rng.standard_normal(16).astype(np.float32)
    bg_vec /= np.linalg.norm(bg_vec)
    plate_vec = -bg_vec
    clutter = rng.standard_normal(16).astype(np.float32)
    clutter -= np.dot(clutter, bg_vec) * bg_vec
    clutter /= np.linalg.norm(clutter)

    bg = np.broadcast_to(bg_vec, (32, 32, 16)).copy()
    Fa0, Fa1 = bg.copy(), bg.copy()
    Fa0[4:10, 4:10] = plate_vec
    Fb0 = bg.copy()
    Fb0[16:22, 16:22] = plate_vec
    Fb0[4:10, 20:26] = clutter
    Fb1 = Fb0.copy()

    dummy_im = np.zeros((64, 64, 3), np.uint8)
    valid = np.ones((64, 64), bool)
    pl = dict(start_plate=dummy_im, end_plate=dummy_im, valid_start=valid, valid_end=valid, valid_world=valid)
    res = dict(fps=10, path=[(i, i) for i in range(20)], trim_a=(0, 20), trim_b=(0, 20))

    items = compare_objects(None, None, res, plates_tokens=(pl, pl, Fa0, Fa1, Fb0, Fb1))
    assert len(items) == 1
    bx = items[0]["box"]
    assert 0.45 <= bx[0] <= 0.55 and 0.45 <= bx[1] <= 0.55
    assert "did not move in B" in items[0]["detail"]


def test_not_placed_role_distinguished_from_unpicked():
    """When A placed an object at a spot and B left it empty, detail says 'was not placed here in B (placed in A)'."""
    rng = np.random.default_rng(9)
    bg_vec = rng.standard_normal(16).astype(np.float32)
    bg_vec /= np.linalg.norm(bg_vec)
    obj_vec = -bg_vec
    Fa0 = np.broadcast_to(bg_vec, (32, 32, 16)).copy()
    Fa1 = Fa0.copy()
    Fa1[8:14, 18:24] = obj_vec  # A placed an object in the right basket
    Fb0 = Fa0.copy()
    Fb1 = Fa0.copy()            # B left the basket empty

    im_empty = np.full((64, 64, 3), 40, np.uint8)
    im_placed = im_empty.copy()
    im_placed[16:28, 36:48] = (40, 200, 240)
    valid = np.ones((64, 64), bool)
    pa = dict(start_plate=im_empty, end_plate=im_placed, valid_start=valid, valid_end=valid, valid_world=valid)
    pb = dict(start_plate=im_empty, end_plate=im_empty, valid_start=valid, valid_end=valid, valid_world=valid)
    res = dict(fps=10, path=[(i, i) for i in range(20)], trim_a=(0, 20), trim_b=(0, 20))

    items = compare_objects(None, None, res, plates_tokens=(pa, pb, Fa0, Fa1, Fb0, Fb1))
    assert len(items) == 1
    assert "was not placed here in B (placed in A)" in items[0]["detail"]


def test_robot_mask_keyframe_selection_and_propagation():
    """Keyframe picker covers start/mid/end and propagates masks smoothly to (N, 16, 16) float32."""
    kf = _keyframe_indices(100)
    assert kf[0] == 0 and kf[-1] == 99 and 10 <= len(kf) <= 14
    frames = np.full((30, 64, 64, 3), 120, np.uint8)
    frames[10:20, 20:40, 20:40] = 240
    kf_idx = _keyframe_indices(30)
    kf_masks = np.zeros((len(kf_idx), 64, 64), dtype=bool)
    kf_masks[:, 0:16, 0:16] = True
    grid = _propagate_keyframes_to_grid(kf_idx, kf_masks, frames, grid=16)
    assert grid.shape == (30, 16, 16) and grid.dtype == np.float32
    assert float(grid[:, 0:4, 0:4].mean()) > 0.9
    assert float(grid[:, 12:16, 12:16].mean()) < 0.05


def test_strip_static_bg_bleed_removes_merged_turntable_not_arm():
    """Large static slab outside m0 matching frame 0 is stripped; moving arm stays masked."""
    h, w = 200, 200
    f0 = np.full((h, w, 3), 50, np.int16)
    img = f0.copy().astype(np.uint8)
    m0 = np.zeros((h, w), bool)
    m0[140:200, 0:60] = True
    img[90:150, 0:60] = 190
    m = np.zeros((h, w), bool)
    m[90:150, 0:60] = True
    m[10:90, 10:90] = True
    cleaned = _strip_static_bg_bleed(m, img, f0, m0)
    assert cleaned[95:145, 5:55].mean() > 0.95
    assert cleaned[15:85, 15:85].mean() < 0.05
