"""Lazy cached Apache-2.0 models: DINOv2-reg, Grounding DINO tiny, SAM 2.1 small (image and video)."""
import functools
import os

import cv2
import numpy as np

from .config import G, GRID_SIZE

os.environ.setdefault("USE_TF", "0")


@functools.lru_cache(maxsize=1)
def _dinov2_reg():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg").to(dev).eval()
    return m.half() if dev == "cuda" else m


@functools.lru_cache(maxsize=1)
def _gdino():
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    name = "IDEA-Research/grounding-dino-tiny"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    try:
        proc = AutoProcessor.from_pretrained(name, local_files_only=True)
        mod = AutoModelForZeroShotObjectDetection.from_pretrained(name, local_files_only=True)
    except Exception:
        if local_only:
            raise
        proc = AutoProcessor.from_pretrained(name)
        mod = AutoModelForZeroShotObjectDetection.from_pretrained(name)
    return proc, mod.to(dev).eval()


@functools.lru_cache(maxsize=1)
def _sam2():
    import torch
    from transformers import Sam2Model, Sam2Processor
    name = "facebook/sam2.1-hiera-small"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    try:
        proc = Sam2Processor.from_pretrained(name, local_files_only=True)
        mod = Sam2Model.from_pretrained(name, local_files_only=True)
    except Exception:
        if local_only:
            raise
        proc = Sam2Processor.from_pretrained(name)
        mod = Sam2Model.from_pretrained(name)
    return proc, mod.to(dev).eval()


@functools.lru_cache(maxsize=1)
def _sam2_video():
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    name = "facebook/sam2.1-hiera-small"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    try:
        proc = Sam2VideoProcessor.from_pretrained(name, local_files_only=True)
        mod = Sam2VideoModel.from_pretrained(name, local_files_only=True)
    except Exception:
        if local_only:
            raise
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


def patch_tokens_reg(imgs):
    """(K, H, W, 3) uint8 RGB -> (K, G, G, 384) L2-normalized float32 DINOv2-reg patch tokens."""
    import torch
    sq = np.stack([cv2.resize(im, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA) for im in imgs])
    model = _dinov2_reg()
    dev = next(model.parameters()).device
    use_half = next(model.parameters()).dtype == torch.float16
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    with torch.no_grad():
        x = torch.as_tensor(sq, device=dev).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mean) / std
        out = model.forward_features(x.half() if use_half else x)["x_norm_patchtokens"].float()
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
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    with torch.no_grad():
        x = torch.as_tensor(sq, device=dev).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mean) / std
        feats = model.get_intermediate_layers(x.half() if use_half else x, n=layers, norm=True)
        stacked = []
        for f in feats:
            f = f[:, -G * G:, :].float()
            f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy()
            stacked.append(f.reshape(len(imgs), G, G, -1))
    return np.stack(stacked, axis=1)
