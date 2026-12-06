"""Class of leaf images, and accuracy over a directory."""
import os
import sys

import numpy as np
import torch

from ..data import find_class_dirs, read_image
from ..model import preprocess, to_tensor


@torch.no_grad()
def predict(model, imgs, device, size):
    """BGR images -> (class indices, probabilities of those classes)."""
    x = to_tensor(np.stack([preprocess(im, size) for im in imgs]))
    probs = torch.softmax(model(x.to(device)), 1).cpu().numpy()
    return probs.argmax(1), probs.max(1)


def true_class(path, classes):
    """Class from the parent directory name, else from the file name
    prefix (longest matching class name, case-insensitive), else None."""
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    if parent in classes:
        return parent
    name = os.path.basename(path).lower()
    matches = [c for c in classes if name.startswith(c.lower())]
    return max(matches, key=len) if matches else None


def evaluate_dir(model, classes, directory, device, size, bs=128):
    paths = [p for images in find_class_dirs(directory).values()
             for p in images]
    if not paths:
        sys.exit(f"Error: no images found in {directory}")
    stats = {}
    for i in range(0, len(paths), bs):
        batch, imgs = [], []
        for p in paths[i:i + bs]:
            try:
                imgs.append(read_image(p))
                batch.append(p)
            except ValueError as e:
                print(f"Skipping: {e}", file=sys.stderr)
        if not imgs:
            continue
        preds, confs = predict(model, imgs, device, size)
        for p, pred, conf in zip(batch, preds, confs):
            label, truth = classes[pred], true_class(p, classes)
            mark = "" if truth is None else (
                "  OK" if label == truth else f"  WRONG (is {truth})")
            print(f"{os.path.relpath(p, directory):<45} -> {label:<20} "
                  f"{conf:6.1%}{mark}")
            if truth is not None:
                ok, n = stats.get(truth, (0, 0))
                stats[truth] = (ok + (label == truth), n + 1)
    if not stats:
        print("No ground truth found (directory or file names are not "
              "class names): accuracy not computed.")
        return
    print("\nPer class:")
    for name, (ok, n) in sorted(stats.items()):
        print(f"  {name:<30} {ok:>5}/{n:<5} {ok / n:.2%}")
    correct = sum(ok for ok, _ in stats.values())
    total = sum(n for _, n in stats.values())
    print(f"Accuracy: {correct}/{total} = {correct / total:.2%}")
