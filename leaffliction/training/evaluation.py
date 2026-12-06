"""Accuracy of a model on a set of preprocessed images."""
import numpy as np
import torch

from ..model import to_tensor


@torch.no_grad()
def evaluate(model, x, y, device, class_names=None, bs=256):
    model.eval()
    preds = []
    for i in range(0, len(x), bs):
        logits = model(to_tensor(x[i:i + bs]).to(device))
        preds.append(logits.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    if class_names:
        for k, name in enumerate(class_names):
            sel = y == k
            if sel.any():
                print(f"  {name:<30} {(preds[sel] == k).sum():>5}/"
                      f"{sel.sum():<5} {(preds[sel] == k).mean():.2%}")
    return (preds == y).mean()
