"""Task-agnostic thresholds of the world diff (cosine / Lab / 32 x 32 grid units)."""
GRID_SIZE = 448             # 32x32 DINOv2-reg patch grid (14 px patches)
G = GRID_SIZE // 14

# Task-agnostic thresholds (cosine / Lab / 32x32 grid units)
CELL_SEED_THR = 0.42        # seed cell change score for hysteresis blob extraction
CELL_GROW_THR = 0.28        # grow connected blob down to this cell score
MIN_EVENT_PEAK = 0.46       # minimum peak change score for a real world event
MIN_EVENT_MASS = 2.20       # minimum integrated score mass (drops tiny shadow/cable specks)
SMALL_HIGH_PEAK = 0.52      # allows compact crisp objects (e.g. filled glass cup or screw, 3+ cells)

MATCH_MAX_COST = 1.20       # max 1-to-1 Hungarian cost to treat two changes as the same event
END_APPEAR_MAX = 0.62       # max end-appearance DINOv2 distance (stops spill matching a pitcher)
CHROMA_DELTA_MAX = 0.35     # max difference in chroma-change magnitude (catches colorful spills)
RING_DIFF_THR = 0.44        # surrounding-surface DINOv2 distance above which -> WRONG PLACE
FAR_SHIFT_THR = 0.30        # normalized frame distance + moderate ring diff -> WRONG PLACE
AREA_EXPAND_RATIO = 2.3     # B blob >= 2.3x A blob (+ novel excess cells) -> EXTRA CHANGE (spill/mess)
MIN_EXCESS_CELLS = 14       # minimum extra 32x32 cells (~1.4% of frame) for expansion flag
SHIFT_INFO_THR = 0.07       # matched shift above 7% of frame logged as info-only SAME OUTCOME
MOVING_CAM_THR = 0.035      # global RANSAC/edge camera shift per step above which camera is moving/wrist-mounted
MOVING_CAM_HARD_THR = 0.13  # extreme global camera shift (>=13%/step): moving even if static gripper keeps median edges
MEDIAN_KEPT_THR = 0.55      # second camera vote: moving if the video median keeps less of the edges than this
SCENE_PIECE_SAME = 0.70     # a SAM 'robot' piece that matches frame 0's scene this much is scene (tray), not robot
HALO_FRAC = 0.044           # ring (share of the short side) around the robot never filled from moving pixels
ROBOT_LEFT_CHECK = False    # experimental: keep end frames where the arm seems to have left the view (see plates.py)
TRACK_MAX = 2               # objects per run followed with SAM 2.1 video (largest first)
M4_SEED_THR = 0.50          # with a trained change map: seed / grow levels are the model's chance
M4_GROW_THR = 0.30
