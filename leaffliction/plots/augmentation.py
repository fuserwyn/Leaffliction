"""Original image next to its augmentations (Augmentation.py)."""
import cv2
import matplotlib.pyplot as plt


def show(img, results, title):
    n = len(results) + 1
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3.2))
    fig.suptitle(title)
    items = [("Original", img)] + list(results.items())
    for ax, (name, im) in zip(axes, items):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(name)
        ax.axis("off")
    fig.tight_layout()
    plt.show()
