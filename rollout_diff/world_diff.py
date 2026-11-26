"""Compatibility shim: the world diff lives in rollout_diff/world/ (config, models, plates, changes, match,
compare, track). Everything is re-exported here so the CLI, spot.py, the benches and the tests keep working."""
from .world.changes import _cell_lab_and_edges, extract_world_changes  # noqa: F401
from .world.compare import _camera_motion_score, _median_edge_kept, compare_world, moving_camera  # noqa: F401
from .world.config import *  # noqa: F401,F403
from .world.match import _achieved_in_raw_end, _novel_excess, _pair_cost, match_with_refs, match_world_changes  # noqa: F401,E501
from .world.models import _dinov2_reg, _gdino, _sam2, _sam2_video, patch_tokens_reg  # noqa: F401
from .world.plates import (_detect_robot_masks, _frame_motion_envelope, _guard_robot_dropouts,  # noqa: F401
                           _normalize_lab_white_balance, _scene_like_frame0,
                           _sample_indices, _still_mask, build_plates)
from .world.track import _region_onset, spot_world, track_object_sam2  # noqa: F401
