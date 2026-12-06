#!/usr/bin/env python3
"""Part 1: analyse the class distribution of a leaf image data set."""
import argparse
import sys

import matplotlib.pyplot as plt

from leaffliction.cli import run
from leaffliction.data import count_by_plant
from leaffliction.plots.distribution import plot_plant


def main():
    parser = argparse.ArgumentParser(
        description="Show pie and bar charts of the number of images per "
                    "class, one figure per plant type.")
    parser.add_argument("directory", help="data set root directory")
    parser.add_argument("--save", metavar="DIR",
                        help="also save the charts as PNG files in DIR")
    parser.add_argument("--no-show", action="store_true",
                        help="do not open the chart windows")
    args = parser.parse_args()

    try:
        plants = count_by_plant(args.directory)
    except FileNotFoundError as e:
        sys.exit(f"Error: {e}")
    if not plants:
        sys.exit(f"Error: no images found in {args.directory}")

    for plant, counts in plants.items():
        total = sum(counts.values())
        print(f"{plant} ({total} images)")
        for name, n in counts.items():
            print(f"  {name:<30} {n:>6}  {100 * n / total:5.1f}%")
        plot_plant(plant, counts, args.save)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    run(main)
