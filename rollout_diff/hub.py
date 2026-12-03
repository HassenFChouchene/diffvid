"""Load individual episodes from local or Hugging Face Hub LeRobot datasets (v2.0/v2.1 and v3.0).

Syntax matches local folders:
    rollout-diff lerobot/svla_so101_pickplace#0 lerobot/svla_so101_pickplace#12 --cam side

Downloads ONLY `meta/info.json`, the single metadata parquet shard (v3.0), and the 1 video file
containing the requested episode — never the whole dataset.
"""
import json
import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

_CAM_NOTED = set()
_LAST_CAM = {}


def _short_cam(key):
    return str(key).removeprefix("observation.images.")


def _camera_keys(info):
    """All video/image camera keys in a LeRobot info.json (supports observation.images.* and singular image keys)."""
    feats = info.get("features") or {}
    keys = []
    for k, v in feats.items():
        is_img_prefix = k.startswith("observation.images.") and (
            not isinstance(v, dict) or v.get("dtype") in (None, "video", "image")
        )
        is_vid_dtype = isinstance(v, dict) and v.get("dtype") in ("video", "image")
        if is_img_prefix or is_vid_dtype:
            keys.append(k)
    return keys


def list_cameras(root_or_repo):
    """Return short camera names advertised by a local or Hugging Face Hub LeRobot dataset."""
    hub = is_hub_repo(root_or_repo)
    info_path = _hf_download(root_or_repo, "meta/info.json") if hub else Path(root_or_repo) / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return [_short_cam(k) for k in _camera_keys(info)]


def last_resolved_cam(root_or_repo):
    """Short camera name most recently resolved for `root_or_repo`, or None."""
    return _LAST_CAM.get(str(root_or_repo))


def is_hub_repo(spec_root):
    """True if `spec_root` looks like a Hugging Face Hub repo id (`owner/dataset`) rather than a local path."""
    s = str(spec_root).strip()
    if not s or Path(s).exists():
        return False
    if "\\" in s or ":" in s or s.startswith((".", "/", "~")):
        return False
    parts = s.split("/")
    return len(parts) == 2 and all(bool(p) and p not in (".", "..") for p in parts)


def _hf_download(repo_id, filename):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Loading Hugging Face Hub datasets needs 'huggingface-hub' (pip install huggingface-hub)."
        ) from exc
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))


def _hf_list_files(repo_id):
    try:
        from huggingface_hub import list_repo_files
    except ImportError as exc:
        raise ImportError(
            "Loading Hugging Face Hub datasets needs 'huggingface-hub' (pip install huggingface-hub)."
        ) from exc
    return list(list_repo_files(repo_id=repo_id, repo_type="dataset"))


def _resolve_cam_key(info, cam, log=print, *, source=None):
    """Resolve `--cam` to a LeRobot camera feature key, auto-picking the best fixed camera when omitted or missing."""
    feats = info.get("features") or {}
    auto = cam is None or str(cam).strip() in ("", "auto")
    exact = ""
    if not auto:
        cam_s = str(cam).strip()
        if cam_s in feats:
            return cam_s
        exact = cam_s if cam_s.startswith("observation.images.") else f"observation.images.{cam_s}"
        if exact in feats:
            return exact
    vid_keys = _camera_keys(info)
    if not vid_keys:
        return exact
    # Prefer non-wrist fixed cameras when auto-selecting
    non_wrist = [k for k in vid_keys if not any(w in k.lower() for w in ("wrist", "hand", "gripper"))]
    picked = (non_wrist or vid_keys)[0]
    short = _short_cam(picked)
    if log:
        note_key = None if source is None else (str(source), None if auto else str(cam), picked)
        if note_key is None or note_key not in _CAM_NOTED:
            if note_key is not None:
                _CAM_NOTED.add(note_key)
            avail = ", ".join(_short_cam(k) for k in vid_keys)
            if auto:
                log(f"note: using camera '{short}' (available: {avail}; pass --cam <name> to switch)")
            else:
                log(f"note: camera '{cam}' not in dataset (available: {avail}); using '{short}' (pass --cam <name> to switch)")
    return picked


def _is_v3(info):
    ver = str(info.get("codebase_version", "")).lower()
    if ver.startswith("v3"):
        return True
    if ver.startswith("v2"):
        return False
    vp = str(info.get("video_path", ""))
    return "file_index" in vp or "chunk_index" in vp


def _find_v3_episode_row(root_or_repo, ep, is_hub):
    """Locate episode `ep` across LeRobot v3 `meta/episodes/chunk-*/file-*.parquet` shards."""
    first_rel = "meta/episodes/chunk-000/file-000.parquet"
    checked = set()

    def _try_parquet(path):
        df = pd.read_parquet(path)
        if "episode_index" in df.columns:
            m = df[df["episode_index"] == ep]
            if len(m):
                return m.iloc[0]
        return None

    # Fast path: single-shard / early episode in chunk-000/file-000.parquet
    try:
        p0 = _hf_download(root_or_repo, first_rel) if is_hub else Path(root_or_repo) / first_rel
        checked.add(first_rel)
        if p0.exists():
            row = _try_parquet(p0)
            if row is not None:
                return row
    except Exception:
        pass

    # Multi-shard fallback for larger v3 datasets
    if is_hub:
        rels = sorted(f for f in _hf_list_files(root_or_repo)
                      if f.startswith("meta/episodes/") and f.endswith(".parquet") and f not in checked)
        for rel in rels:
            row = _try_parquet(_hf_download(root_or_repo, rel))
            if row is not None:
                return row
    else:
        base = Path(root_or_repo) / "meta/episodes"
        if base.exists():
            for p in sorted(base.rglob("*.parquet")):
                rel = p.relative_to(Path(root_or_repo)).as_posix()
                if rel in checked:
                    continue
                row = _try_parquet(p)
                if row is not None:
                    return row
    raise KeyError(f"Episode {ep} not found in {root_or_repo} meta/episodes/*.parquet")


def resolve_lerobot_episode(root_or_repo, ep, cam=None, log=print):
    """Resolve one LeRobot episode (local folder or HF Hub repo id, v2.x or v3.0) to a local video slice.

    Returns dict(video_path: Path, first_frame: int, length: int | None, src_fps: float, key: str, version: str).
    """
    ep = int(ep)
    hub = is_hub_repo(root_or_repo)
    if hub:
        info_path = _hf_download(root_or_repo, "meta/info.json")
    else:
        info_path = Path(root_or_repo) / "meta/info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"Not a LeRobot dataset folder (missing meta/info.json): {root_or_repo}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    src_fps = float(info.get("fps", 30))
    key = _resolve_cam_key(info, cam, log=log, source=root_or_repo)
    if key:
        _LAST_CAM[str(root_or_repo)] = _short_cam(key)

    if _is_v3(info):
        row = _find_v3_episode_row(root_or_repo, ep, hub)
        chunk_idx = int(row[f"videos/{key}/chunk_index"])
        file_idx = int(row[f"videos/{key}/file_index"])
        tmpl = info.get("video_path") or "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        rel_video = tmpl.format(video_key=key, chunk_index=chunk_idx, file_index=file_idx)
        vid_path = _hf_download(root_or_repo, rel_video) if hub else Path(root_or_repo) / rel_video
        first_frame = round(float(row[f"videos/{key}/from_timestamp"]) * src_fps)
        length = int(row["length"])
        return dict(video_path=vid_path, first_frame=first_frame, length=length, src_fps=src_fps, key=key, version="v3")

    # LeRobot v2.0 / v2.1: one MP4 per episode
    chunks_size = int(info.get("chunks_size", 1000))
    ep_chunk = ep // max(1, chunks_size)
    tmpl = info.get("video_path") or "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    rel_video = tmpl.format(episode_chunk=ep_chunk, video_key=key, episode_index=ep)
    vid_path = _hf_download(root_or_repo, rel_video) if hub else Path(root_or_repo) / rel_video
    return dict(video_path=vid_path, first_frame=0, length=None, src_fps=src_fps, key=key, version="v2")
