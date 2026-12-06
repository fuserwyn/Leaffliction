"""Saving and loading the trained model (inside the learnings .zip)."""
import io
import os
import zipfile

import torch

from ..config import IMG_SIZE
from .network import LeafNet

MODEL_FILE = "model.pt"


def save_model(model, classes, path):
    torch.save({"state_dict": model.state_dict(), "classes": classes,
                "img_size": IMG_SIZE}, path)


def load_model(source, device):
    """Load from a learnings .zip, a learnings directory, or a .pt file."""
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as z:
            name = next((n for n in z.namelist()
                         if os.path.basename(n) == MODEL_FILE), None)
            if name is None:
                raise FileNotFoundError(f"{MODEL_FILE} not in {source}")
            data = io.BytesIO(z.read(name))
    elif os.path.isdir(source):
        data = os.path.join(source, MODEL_FILE)
    else:
        data = source
    ckpt = torch.load(data, map_location=device)
    model = LeafNet(len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["classes"], ckpt.get("img_size", IMG_SIZE)
