#!/usr/bin/env python3
"""Part 2: data augmentation.

Given an image: display and save 6 augmented versions next to it
(<name>_Flip.JPG, <name>_Rotate.JPG, ...).
Given a directory: copy it to an output directory and add augmented
images to every class until all classes have the same number of images.
"""
import argparse
import os
import random
import sys

from leaffliction.augmentation import augment_image, balance_classes
from leaffliction.cli import run
from leaffliction.data import find_class_dirs, is_image
from leaffliction.plots.augmentation import show


def main():
    parser = argparse.ArgumentParser(
        description="Data augmentation (Flip, Rotate, Skew, Shear, Crop, "
                    "Distortion).")
    parser.add_argument("path", help="an image, or a data set directory to "
                                     "balance")
    parser.add_argument("-o", "--output", default="augmented_directory",
                        help="output directory when balancing a data set "
                             "(default: augmented_directory)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-show", action="store_true",
                        help="do not display the augmented images")
    args = parser.parse_args()
    rng = random.Random(args.seed)

    if os.path.isfile(args.path):
        if not is_image(args.path):
            sys.exit(f"Error: not an image: {args.path}")
        img, results = augment_image(args.path, rng)
        if not args.no_show:
            show(img, results, os.path.basename(args.path))
    elif os.path.isdir(args.path):
        classes = find_class_dirs(args.path)
        if not classes:
            sys.exit(f"Error: no images found in {args.path}")
        # an empty directory is fine (on 42 computers it is a link to sgoinfre)
        if os.path.exists(args.output) and os.listdir(args.output):
            sys.exit(f"Error: {args.output} already exists")
        balance_classes(classes, args.path, args.output, rng)
        print(f"Balanced data set written to {args.output}")
    else:
        sys.exit(f"Error: no such file or directory: {args.path}")


if __name__ == "__main__":
    run(main)
