"""The learnings: model + augmented images + validation images, zipped,
and the sha1 signature of the .zip."""
import hashlib
import os
import shutil
import sys
import zipfile

import numpy as np

from ..data import read_image
from ..model import preprocess


def copy_validation(val, src_root, dst_root):
    for images in val.values():
        for p in images:
            rel = os.path.relpath(os.path.dirname(p), src_root)
            os.makedirs(os.path.join(dst_root, rel), exist_ok=True)
            shutil.copy2(p, os.path.join(dst_root, rel))


def load_set(classes, class_names):
    """Read and preprocess every image -> (uint8 images, int labels)."""
    xs, ys = [], []
    total = sum(len(v) for v in classes.values())
    for name, images in classes.items():
        label = class_names.index(name)
        for p in images:
            try:
                xs.append(preprocess(read_image(p)))
            except ValueError as e:
                print(f"\nSkipping: {e}", file=sys.stderr)
                continue
            ys.append(label)
            if len(xs) % 500 == 0:
                print(f"\r  loaded {len(xs)}/{total}", end="", flush=True)
    print(f"\r  loaded {len(xs)}/{total}")
    return np.stack(xs), np.array(ys, dtype=np.int64)


def zip_dir(src, zip_path):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(src):
            dirs.sort()
            for f in sorted(files):
                full = os.path.join(root, f)
                z.write(full, os.path.relpath(full, os.path.dirname(src)))


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
