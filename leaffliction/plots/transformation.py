"""Window with the 6 transformations and the color histogram
(Transformation.py)."""
import os

import cv2

from ..data import read_image
from ..transformation import TITLES, TRANSFORMATIONS, plot_histogram, \
    transform


def show_image(path):
    import matplotlib.pyplot as plt
    img = read_image(path)
    results, mask = transform(img, TRANSFORMATIONS)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    fig.suptitle(os.path.basename(path))
    items = [("Original", img)] + [(TITLES[k], v) for k, v in results.items()]
    for ax, (title, im) in zip(axes.ravel(), items):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
    fig.tight_layout()
    fig2, ax = plt.subplots(figsize=(9, 5.5))
    fig2.suptitle("Color histogram")
    plot_histogram(ax, img, mask)
    fig2.tight_layout()
    plt.show()
