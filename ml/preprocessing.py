# Image pre-processing shared by training and the inspection node.
# Needs only cv2, numpy, yaml and torch, and stays valid on Python 3.12 / numpy 1.x (the WSL side).
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

CONFIG = yaml.safe_load((Path(__file__).parent / "config" / "preprocessing.yaml").read_text(encoding="utf-8"))
MEAN = np.array(CONFIG["mean"], dtype=np.float32)
STD = np.array(CONFIG["std"], dtype=np.float32)


def _read(path, flag):
    # cv2.imread fails on non-ASCII Windows paths, so read the bytes first and decode them
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, flag) if data.size else None
    if image is None:
        raise ValueError(f"Not a readable image: {path}")
    return image


def load_image(path):
    """Read an image file as H x W x 3 RGB uint8 (grayscale files get 3 equal channels)."""
    return cv2.cvtColor(_read(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)  # OpenCV loads BGR


def load_mask(path):
    """Read a ground-truth mask file as H x W uint8: 1 = defect, 0 = normal."""
    return (_read(path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)


def resize(image, interpolation=None):
    """Scale the shorter side to the set size, keeping the aspect ratio so nothing is squashed."""
    h, w = image.shape[:2]
    scale = CONFIG["resize"] / min(h, w)
    if interpolation is None:
        # AREA averages pixels when shrinking (no aliasing); LINEAR is smoother when enlarging
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=interpolation)


def centre_crop(image):
    size = CONFIG["crop"]
    top = (image.shape[0] - size) // 2
    left = (image.shape[1] - size) // 2
    return image[top:top + size, left:left + size]


def preprocess(rgb):
    """H x W x 3 RGB uint8 image -> normalised float32 tensor, 3 x 224 x 224.

    Training and inspection both call this, so the model always sees the same kind of input.
    """
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 NumPy array, got {getattr(rgb, 'dtype', type(rgb))}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or 0 in rgb.shape:
        raise ValueError(f"Expected an H x W x 3 image, got shape {rgb.shape}")
    image = centre_crop(resize(rgb)).astype(np.float32) / 255
    image = (image - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))  # HWC -> CHW


def preprocess_mask(mask):
    """H x W 0/1 mask -> uint8 tensor, 1 x 224 x 224, cut the same way as its image."""
    # Nearest keeps values 0/1. The EXACT version samples pixel centres like the image resize does;
    # plain INTER_NEAREST shifts the mask by up to half a pixel.
    mask = centre_crop(resize(mask, cv2.INTER_NEAREST_EXACT))
    return torch.from_numpy(np.ascontiguousarray(mask))[None]


def denormalise(tensor):
    """Undo the normalisation: 3 x H x W tensor -> H x W x 3 floats in 0-1, for display."""
    return np.clip(tensor.cpu().numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1)


def augment(rgb):
    """Random mild flip, rotation and brightness/contrast change; uint8 RGB in and out.

    Runs before preprocess(), so the crop removes the corners the rotation had to fill in.
    Uses torch's random generator: DataLoader gives each worker its own seed for it.
    """
    cfg = CONFIG["augmentation"]
    flip = torch.rand(1).item() < cfg["flip_probability"]
    # Three random numbers in -1..1, scaled by the ranges in the config
    angle, brightness, contrast = (torch.rand(3) * 2 - 1).tolist()

    if flip:
        rgb = cv2.flip(rgb, 1)
    h, w = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle * cfg["rotation_degrees"], 1)
    # Reflecting the edge avoids black corners, which would look like defects
    rgb = cv2.warpAffine(rgb, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Contrast scales around mid-grey (128), brightness shifts everything
    image = (rgb.astype(np.float32) - 128) * (1 + contrast * cfg["contrast"]) + 128
    image += brightness * cfg["brightness"] * 255
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)
