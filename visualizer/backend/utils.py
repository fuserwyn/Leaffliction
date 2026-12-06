"""Paths and small helpers shared by the visualizer backend."""
import base64
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
STATIC = os.path.join(ROOT, "visualizer", "static")
HISTORY = os.path.join(ROOT, "visualizer", "backend", "history.json")


def find_learnings():
    """learnings.zip (or the learnings/ directory) made by train.py."""
    for path in (os.environ.get("LEARNINGS_PATH", ""),
                 os.path.join(ROOT, "learnings.zip"),
                 os.path.join(ROOT, "learnings")):
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError(
        "learnings.zip not found: run ./train.py images first, "
        "or set LEARNINGS_PATH")


def data_url(img_bgr, size=None, png=False):
    """BGR image -> data: URL (optionally resized to size x size)."""
    if size:
        interp = cv2.INTER_NEAREST if png else cv2.INTER_AREA
        img_bgr = cv2.resize(img_bgr, (size, size), interpolation=interp)
    ext, params = (".png", []) if png else (
        ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 88])
    ok, buf = cv2.imencode(ext, img_bgr, params)
    if not ok:
        raise ValueError("cannot encode image")
    mime = "image/png" if png else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf).decode()


def heat(channel):
    """2-D float array -> BGR heat map (dark green -> green -> amber)."""
    a = np.asarray(channel, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    t = (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)
    stops = np.array([[0.05, 0.10, 0.07], [0.20, 0.45, 0.25],
                      [0.56, 0.89, 0.53], [0.96, 0.71, 0.29]], np.float32)
    pos = t * (len(stops) - 1)
    i = np.clip(pos.astype(int), 0, len(stops) - 2)
    f = (pos - i)[..., None]
    rgb = stops[i] * (1 - f) + stops[i + 1] * f
    return (rgb[..., ::-1] * 255).astype(np.uint8)


def num(x, digits=6):
    return float(round(float(x), digits))
