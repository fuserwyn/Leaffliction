"""From an image file to the tensor the network takes."""
import cv2
import numpy as np
import torch

from ..config import IMG_SIZE


def preprocess(img_bgr, size=IMG_SIZE):
    """BGR uint8 image -> RGB uint8 array of shape (size, size, 3)."""
    img = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_tensor(batch_uint8):
    """(N, H, W, 3) uint8 numpy -> normalised (N, 3, H, W) float tensor."""
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8))
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    return (x - 0.5) / 0.5
