"""Augmenting one image, and balancing a whole data set with it."""
import os
import shutil
import sys

import cv2

from ..data import read_image
from .transforms import AUGMENTATIONS


def augmented_path(path, aug_name, out_dir=None):
    base, ext = os.path.splitext(os.path.basename(path))
    directory = out_dir if out_dir else os.path.dirname(path)
    return os.path.join(directory, f"{base}_{aug_name}{ext}")


def augment_image(path, rng, save=True):
    img = read_image(path)
    results = {}
    for name, fn in AUGMENTATIONS.items():
        results[name] = fn(img, rng)
        if save:
            out = augmented_path(path, name)
            cv2.imwrite(out, results[name])
            print(f"Saved {out}")
    return img, results


def balance_classes(classes, src_root, dst_root, rng, target=None):
    """Copy every class to dst_root (keeping the relative layout) and add
    augmented images until each class reaches `target` images (default:
    size of the biggest class). Returns {class: final count}."""
    if target is None:
        target = max(len(v) for v in classes.values())
    final = {}
    for name, images in classes.items():
        if not images:
            continue
        rel = os.path.relpath(os.path.dirname(images[0]), src_root)
        out_dir = os.path.join(dst_root, rel)
        os.makedirs(out_dir, exist_ok=True)
        for p in images:
            shutil.copy2(p, out_dir)
        needed = max(0, target - len(images))
        # every (image, augmentation) pair, shuffled, used at most once
        pairs = [(p, a) for p in images for a in AUGMENTATIONS]
        rng.shuffle(pairs)
        if needed > len(pairs):
            print(f"Warning: {name} can only reach "
                  f"{len(images) + len(pairs)} images", file=sys.stderr)
        added = 0
        for p, aug in pairs:
            if added >= needed:
                break
            try:
                img = read_image(p)
            except ValueError as e:
                print(f"Skipping: {e}", file=sys.stderr)
                continue
            cv2.imwrite(augmented_path(p, aug, out_dir),
                        AUGMENTATIONS[aug](img, rng))
            added += 1
        final[name] = len(images) + added
        print(f"{name:<30} {len(images):>6} -> {final[name]:>6}")
    return final
