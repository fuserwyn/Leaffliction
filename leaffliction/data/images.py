"""Reading image files."""
import os

import cv2

from ..config import IMG_EXTS


def is_image(path):
    return path.lower().endswith(IMG_EXTS)


def list_images(directory):
    """Return sorted image file paths directly inside `directory`."""
    return sorted(
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if is_image(f) and os.path.isfile(os.path.join(directory, f))
    )


def read_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img
