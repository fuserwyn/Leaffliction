#!/usr/bin/env python3
"""Leaffliction defense demo — web UI over the project programs."""
from __future__ import annotations

import base64
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from leaffliction.augmentation import AUGMENTATIONS  # noqa: E402
from leaffliction.data import count_by_plant  # noqa: E402
from leaffliction.model import (  # noqa: E402
    get_device, load_model, preprocess, to_tensor)
from leaffliction.transformation import (  # noqa: E402
    TITLES,
    TRANSFORMATIONS,
    apply_mask,
    histogram_image,
    leaf_mask,
    transform,
)
import torch  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

MODEL_CANDIDATES = [
    os.environ.get("LEARNINGS_PATH", ""),
    str(ROOT / "learnings.zip"),
    str(ROOT / "learnings"),
    str(ROOT / "learnings" / "model.pt"),
]

DATA_CANDIDATES = [
    os.environ.get("DATA_PATH", ""),
    str(ROOT / "images"),
    str(ROOT / "augmented_directory"),
    str(ROOT / "Apple"),
]

_model_cache = {"loaded": False, "model": None, "classes": None, "size": 128,
                "path": None, "error": None}


def bgr_to_data_url(img_bgr, quality=88):
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY),
                                             quality])
    if not ok:
        raise ValueError("encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


def decode_upload(file_storage):
    raw = file_storage.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def find_existing(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def ensure_model():
    if _model_cache["loaded"]:
        return _model_cache
    path = find_existing(MODEL_CANDIDATES)
    if not path:
        _model_cache["loaded"] = True
        _model_cache["error"] = (
            "Model not found. Mount learnings.zip or set LEARNINGS_PATH.")
        return _model_cache
    try:
        device = get_device()
        model, classes, size = load_model(path, device)
        _model_cache.update(
            loaded=True, model=model, classes=classes, size=size,
            path=path, error=None, device=device)
    except Exception as e:  # noqa: BLE001 — surface to UI
        _model_cache.update(loaded=True, error=str(e))
    return _model_cache


@torch.no_grad()
def run_predict(img_bgr):
    cache = ensure_model()
    if cache.get("model") is None:
        return None
    x = to_tensor(np.stack([preprocess(img_bgr, cache["size"])]))
    probs = torch.softmax(cache["model"](x.to(cache["device"])), 1)
    probs = probs.cpu().numpy()[0]
    idx = int(probs.argmax())
    return {
        "label": cache["classes"][idx],
        "confidence": float(probs[idx]),
        "top": [
            {"label": cache["classes"][i], "confidence": float(probs[i])}
            for i in probs.argsort()[::-1][:5]
        ],
    }


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    cache = ensure_model()
    data = find_existing(DATA_CANDIDATES)
    plants = {}
    if data:
        try:
            plants = {
                plant: {k: v for k, v in counts.items()}
                for plant, counts in count_by_plant(data).items()
            }
        except FileNotFoundError:
            plants = {}
    return jsonify({
        "model": {
            "ready": cache.get("model") is not None,
            "path": cache.get("path"),
            "classes": cache.get("classes"),
            "error": cache.get("error"),
        },
        "dataset": {
            "ready": bool(plants),
            "path": data,
            "plants": plants,
        },
    })


@app.post("/api/analyze")
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    try:
        img = decode_upload(request.files["image"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    mask = leaf_mask(img)
    results, _ = transform(img, TRANSFORMATIONS)
    rng = random.Random(42)
    augs = {name: fn(img, rng) for name, fn in AUGMENTATIONS.items()}
    hist = histogram_image(img, mask)
    prediction = run_predict(img)

    return jsonify({
        "original": bgr_to_data_url(img),
        "masked": bgr_to_data_url(apply_mask(img, mask)),
        "transforms": {
            TITLES[k]: bgr_to_data_url(v) for k, v in results.items()
        },
        "histogram": bgr_to_data_url(hist),
        "augmentations": {
            name: bgr_to_data_url(im) for name, im in augs.items()
        },
        "prediction": prediction,
    })


def create_app():
    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, debug=False)
