#!/usr/bin/env python3
"""Part 3: image transformations / feature extraction on leaf images.

Single image:  display Original, Gaussian blur, Mask, ROI objects,
               Analyze object, Pseudolandmarks and the color histogram.
Directory:     -src DIR -dst DIR [flags]  saves the selected
               transformations (all by default) for every image.
"""
import argparse
import os
import sys

import cv2
import matplotlib

from leaffliction.cli import run
from leaffliction.data import is_image, list_images, read_image
from leaffliction.plots.transformation import show_image
from leaffliction.transformation import TRANSFORMATIONS, histogram_image, \
    transform


def save_directory(src, dst, names, histogram):
    images = list_images(src)
    if not images:
        sys.exit(f"Error: no images found in {src}")
    os.makedirs(dst, exist_ok=True)
    for i, path in enumerate(images, 1):
        try:
            img = read_image(path)
        except ValueError as e:
            print(f"Skipping: {e}", file=sys.stderr)
            continue
        results, mask = transform(img, names)
        base, ext = os.path.splitext(os.path.basename(path))
        for name, im in results.items():
            cv2.imwrite(os.path.join(dst, f"{base}_{name}{ext}"), im)
        if histogram:
            cv2.imwrite(os.path.join(dst, f"{base}_Histogram.png"),
                        histogram_image(img, mask))
        print(f"\r[{i}/{len(images)}] {os.path.basename(path)}",
              end="", flush=True)
    print(f"\nTransformations saved in {dst}")


def main():
    parser = argparse.ArgumentParser(
        description="Leaf image transformations. Give an image to display "
                    "them, or -src/-dst directories to save them.",
        epilog="If no transformation flag is given, all are applied.")
    parser.add_argument("image", nargs="?", help="image to display")
    parser.add_argument("-src", help="source directory of images")
    parser.add_argument("-dst", help="destination directory")
    parser.add_argument("-blur", action="store_true", help="Gaussian blur")
    parser.add_argument("-mask", action="store_true", help="leaf mask")
    parser.add_argument("-roi", action="store_true", help="ROI objects")
    parser.add_argument("-analyze", action="store_true",
                        help="analyze object")
    parser.add_argument("-landmarks", action="store_true",
                        help="pseudolandmarks")
    parser.add_argument("-histogram", action="store_true",
                        help="color histogram")
    args = parser.parse_args()

    if args.image:
        if args.src or args.dst:
            parser.error("give either an image or -src/-dst, not both")
        if not (os.path.isfile(args.image) and is_image(args.image)):
            sys.exit(f"Error: not an image: {args.image}")
        show_image(args.image)
    elif args.src:
        if not args.dst:
            parser.error("-dst is required with -src")
        if not os.path.isdir(args.src):
            sys.exit(f"Error: not a directory: {args.src}")
        flags = {"Blur": args.blur, "Mask": args.mask, "ROI": args.roi,
                 "Analyze": args.analyze, "Landmarks": args.landmarks}
        names = [n for n, on in flags.items() if on]
        histogram = args.histogram
        if not names and not histogram:
            names, histogram = list(TRANSFORMATIONS), True
        matplotlib.use("Agg")
        save_directory(args.src, args.dst, names, histogram)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    run(main)
