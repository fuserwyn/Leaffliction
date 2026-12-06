#!/usr/bin/env python3
"""Part 4: predict the disease of a leaf with the trained model.

Image:      display the original and transformed image and the predicted
            class.
Directory:  predict every image below it and print the accuracy. The true
            class is the image's directory name, or the class its file name
            starts with (e.g. test_images/Unit_test1/Apple_healthy1.JPG).
"""
import argparse
import os
import sys

from leaffliction.cli import run
from leaffliction.data import is_image, read_image
from leaffliction.model import get_device, load_model
from leaffliction.plots.prediction import show
from leaffliction.prediction import evaluate_dir, predict


def main():
    parser = argparse.ArgumentParser(
        description="Predict leaf diseases with the trained model.")
    parser.add_argument("path", help="an image, or a directory of images "
                                     "to evaluate")
    parser.add_argument("-m", "--model", default="learnings.zip",
                        help="learnings .zip / directory / model.pt "
                             "(default: learnings.zip)")
    parser.add_argument("--no-show", action="store_true",
                        help="do not display the image")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        sys.exit(f"Error: {args.model} not found, run train.py first")
    device = get_device()
    model, classes, size = load_model(args.model, device)

    if os.path.isdir(args.path):
        evaluate_dir(model, classes, args.path, device, size)
    elif os.path.isfile(args.path) and is_image(args.path):
        img = read_image(args.path)
        pred, conf = predict(model, [img], device, size)
        label = classes[pred[0]]
        print(f"Class predicted: {label} ({conf[0]:.1%})")
        if not args.no_show:
            show(img, label, conf[0], args.path)
    else:
        sys.exit(f"Error: not an image or directory: {args.path}")


if __name__ == "__main__":
    run(main)
