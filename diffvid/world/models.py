"""Lazy cached Apache-2.0 models: DINOv2-reg, Grounding DINO tiny, SAM 2.1 small (image and video)."""
import contextlib
import functools
import os
import sys
import warnings

import cv2
import numpy as np

from .config import G, GRID_SIZE

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

_WARNED_CPU = False


def select_device(log=None):
    """Return 'cuda' when available, else 'cpu' after printing a single clear install hint."""
    global _WARNED_CPU
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if not _WARNED_CPU:
        _WARNED_CPU = True
        emit = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
        if getattr(torch.version, "cuda", None) is None:
            emit(
                "warning: PyTorch is CPU-only (no CUDA support), so runs will be very slow. "
                "On Windows, 'pip install torch' installs the CPU build by default. "
                "If you have an NVIDIA GPU, install CUDA PyTorch first:\n"
                "  pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128"
            )
        else:
            emit(
                "warning: no NVIDIA CUDA GPU available, running on CPU (runs will be very slow). "
                "Check your GPU driver or 'nvidia-smi'."
            )
    return "cpu"


@contextlib.contextmanager
def quiet_model_load():
    """Silence harmless transformers/xFormers/triton warnings & noisy shard bars during model init."""
    tlog = None
    prev_verb = None
    had_pbar = None
    try:
        from transformers.utils import logging as tlog
        prev_verb = tlog.get_verbosity()
        tlog.set_verbosity_error()
        if hasattr(tlog, "is_progress_bar_enabled") and hasattr(tlog, "disable_progress_bar"):
            had_pbar = tlog.is_progress_bar_enabled()
            tlog.disable_progress_bar()
    except Exception:
        tlog = None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"xFormers is not available.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=r"Failed to find CUDA\.", category=UserWarning)
        try:
            yield
        finally:
            if tlog is not None:
                if prev_verb is not None:
                    tlog.set_verbosity(prev_verb)
                if had_pbar and hasattr(tlog, "enable_progress_bar"):
                    tlog.enable_progress_bar()


@functools.lru_cache(maxsize=1)
def _dinov2_reg():
    import torch
    dev = select_device()
    with quiet_model_load():
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", verbose=False).to(dev).eval()
    return m.half() if dev == "cuda" else m


@functools.lru_cache(maxsize=1)
def _gdino():
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    name = "IDEA-Research/grounding-dino-tiny"
    dev = select_device()
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    with quiet_model_load():
        try:
            proc = AutoProcessor.from_pretrained(name, local_files_only=True)
            mod = AutoModelForZeroShotObjectDetection.from_pretrained(name, local_files_only=True)
        except ImportError:
            raise
        except Exception:
            if local_only:
                raise
            print("downloading Grounding DINO tiny (first run only; cached afterwards) ...", flush=True)
            proc = AutoProcessor.from_pretrained(name)
            mod = AutoModelForZeroShotObjectDetection.from_pretrained(name)
    return proc, mod.to(dev, dtype=(torch.bfloat16 if dev == "cuda" else torch.float32)).eval()


@functools.lru_cache(maxsize=1)
def _sam2():
    import torch
    from transformers import Sam2Model, Sam2Processor
    name = "facebook/sam2.1-hiera-small"
    dev = select_device()
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    with quiet_model_load():
        try:
            proc = Sam2Processor.from_pretrained(name, local_files_only=True)
            mod = Sam2Model.from_pretrained(name, local_files_only=True)
        except ImportError:
            raise
        except Exception:
            if local_only:
                raise
            print("downloading SAM 2.1 small (first run only; cached afterwards) ...", flush=True)
            proc = Sam2Processor.from_pretrained(name)
            mod = Sam2Model.from_pretrained(name)
    return proc, mod.to(dev, dtype=(torch.bfloat16 if dev == "cuda" else torch.float32)).eval()


@functools.lru_cache(maxsize=1)
def _sam2_video():
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    name = "facebook/sam2.1-hiera-small"
    dev = select_device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    with quiet_model_load():
        try:
            proc = Sam2VideoProcessor.from_pretrained(name, local_files_only=True)
            mod = Sam2VideoModel.from_pretrained(name, local_files_only=True)
        except ImportError:
            raise
        except Exception:
            if local_only:
                raise
            print("downloading SAM 2.1 small video tracker (first run only; cached afterwards) ...", flush=True)
            proc = Sam2VideoProcessor.from_pretrained(name)
            mod = Sam2VideoModel.from_pretrained(name)
    return proc, mod.to(dev, dtype=dtype).eval(), dev, dtype


@functools.lru_cache(maxsize=1)
def _sam3(ckpt=None):
    """Load unified SAM 3 video model (shared backbone for Sam3Processor detector + Sam3TrackerPredictor)."""
    from pathlib import Path
    import torch
    from sam3.model_builder import build_sam3_video_model
    from sam3.model.sam3_image_processor import Sam3Processor

    ckpt = ckpt or os.environ.get("SAM3_CKPT") or None
    if not ckpt:
        for cand in (
            "/content/drive/MyDrive/rollout_colab/sam3.pt",
            "/content/sam3.pt",
        ):
            if Path(cand).is_file():
                ckpt = cand
                break
    if ckpt and not Path(ckpt).is_file():
        raise FileNotFoundError(f"SAM 3 checkpoint not found: {ckpt}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mod = build_sam3_video_model(
        checkpoint_path=ckpt,
        load_from_HF=(ckpt is None),
        device=dev,
    )
    mod = mod.to(dev).eval()
    tracker = mod.tracker
    tracker.backbone = mod.detector.backbone
    proc = Sam3Processor(mod.detector, device=dev, confidence_threshold=0.30)
    return proc, tracker, dev


@functools.lru_cache(maxsize=4)
def _norm_stats(dev_str, dtype_str):
    import torch
    dev = torch.device(dev_str)
    dt = getattr(torch, dtype_str)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=dt).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=dt).view(1, 3, 1, 1)
    return mean, std


def patch_tokens_reg(imgs):
    """(K, H, W, 3) uint8 RGB -> (K, G, G, 384) L2-normalized float32 DINOv2-reg patch tokens."""
    import torch
    sq = np.stack([cv2.resize(im, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA) for im in imgs])
    model = _dinov2_reg()
    dev = next(model.parameters()).device
    use_half = next(model.parameters()).dtype == torch.float16
    dt = torch.float16 if use_half else torch.float32
    mean, std = _norm_stats(str(dev), "float16" if use_half else "float32")
    with torch.no_grad():
        x = torch.as_tensor(sq, device=dev).permute(0, 3, 1, 2).to(dt) / 255.0
        x = (x - mean) / std
        out = model.forward_features(x)["x_norm_patchtokens"].float()
        out = torch.nn.functional.normalize(out, dim=-1).cpu().numpy()
    return out.reshape(len(imgs), G, G, -1)


def patch_tokens_reg_layers(imgs, layers=(9, 11)):
    """(K, H, W, 3) uint8 RGB -> (K, L, G, G, 384) L2-normalized float32 intermediate DINOv2-reg tokens
    in a single forward pass (Dinomaly multi-layer fusion, zero extra backbone cost)."""
    import torch
    sq = np.stack([cv2.resize(im, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA) for im in imgs])
    model = _dinov2_reg()
    dev = next(model.parameters()).device
    use_half = next(model.parameters()).dtype == torch.float16
    dt = torch.float16 if use_half else torch.float32
    mean, std = _norm_stats(str(dev), "float16" if use_half else "float32")
    with torch.no_grad():
        x = torch.as_tensor(sq, device=dev).permute(0, 3, 1, 2).to(dt) / 255.0
        x = (x - mean) / std
        feats = model.get_intermediate_layers(x, n=layers, norm=True)
        stacked = []
        for f in feats:
            f = f[:, -G * G:, :].float()
            f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy()
            stacked.append(f.reshape(len(imgs), G, G, -1))
    return np.stack(stacked, axis=1)
