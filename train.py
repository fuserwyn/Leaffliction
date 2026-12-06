#!/usr/bin/env python3
"""Part 4: train a leaf disease classifier.

1. split every class into training / validation images,
2. balance the training set with Augmentation.py,
3. train a CNN on it and report the validation accuracy,
4. zip the learnings (model + augmented images + validation images) and
   write their sha1 to signature.txt.
"""
import argparse
import os
import random
import shutil
import sys

import numpy as np
import torch

from leaffliction.augmentation import balance_classes
from leaffliction.cli import run
from leaffliction.data import find_class_dirs, split
from leaffliction.model import MODEL_FILE, get_device, save_model
from leaffliction.training import copy_validation, evaluate, load_set, \
    sha1, train_model, zip_dir


def main():
    parser = argparse.ArgumentParser(
        description="Train the leaf disease classifier and save the "
                    "learnings in a .zip file.")
    parser.add_argument("directory", help="data set root directory")
    parser.add_argument("-o", "--output", default="learnings",
                        help="learnings name: creates DIR/ and DIR.zip "
                             "(default: learnings)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing learnings")
    parser.add_argument("--sign", action="store_true",
                        help="write the sha1 of the .zip to signature.txt "
                             "(only for the learnings you turn in)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    try:
        classes = find_class_dirs(args.directory)
    except FileNotFoundError as e:
        sys.exit(f"Error: {e}")
    if len(classes) < 2:
        sys.exit("Error: need at least 2 classes of images")
    out_dir = os.path.normpath(args.output)
    zip_path = out_dir + ".zip"
    if os.path.exists(out_dir) or os.path.exists(zip_path):
        if not args.force:
            sys.exit(f"Error: {out_dir} exists (use --force to overwrite)")
        shutil.rmtree(out_dir, ignore_errors=True)
        if os.path.exists(zip_path):
            os.remove(zip_path)
    class_names = list(classes)

    print("Splitting training / validation sets")
    train, val = split(classes, args.val_ratio, rng)
    n_val = sum(len(v) for v in val.values())
    print(f"  {sum(len(v) for v in train.values())} training, "
          f"{n_val} validation images")
    if n_val < 100:
        print("Warning: fewer than 100 validation images", file=sys.stderr)
    copy_validation(val, args.directory, os.path.join(out_dir, "validation"))

    print("Augmenting / balancing the training set")
    aug_dir = os.path.join(out_dir, "augmented_directory")
    balance_classes(train, args.directory, aug_dir, rng)

    device = get_device()
    print(f"Loading images (device: {device})")
    x_train, y_train = load_set(find_class_dirs(aug_dir), class_names)
    x_val, y_val = load_set(val, class_names)

    print("Training")
    model = train_model(x_train, y_train, len(class_names), args.epochs,
                        device)
    print("Validation set:")
    acc = evaluate(model, x_val, y_val, device, class_names)
    print(f"Validation accuracy: {acc:.4f} on {len(x_val)} images")

    save_model(model, class_names, os.path.join(out_dir, MODEL_FILE))
    print(f"Zipping learnings to {zip_path}")
    zip_dir(out_dir, zip_path)
    line = f"{sha1(zip_path)}  {zip_path}"  # same format as shasum
    print(line)
    if args.sign:
        with open("signature.txt", "w") as f:
            f.write(line + "\n")
        print("Written to signature.txt")
    else:
        print("signature.txt not changed (use --sign to write it)")


if __name__ == "__main__":
    run(main)
