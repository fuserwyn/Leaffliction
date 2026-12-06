"""A data set is a directory tree: every directory that directly contains
images is a class, named after the directory."""
import os

from .images import list_images


def find_class_dirs(root):
    """Return {class_name: [image paths]} for every directory under `root`
    that directly contains images. The class name is the directory name."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Not a directory: {root}")
    classes = {}
    for dirpath, dirnames, _ in os.walk(root):
        dirnames.sort()
        images = list_images(dirpath)
        if images:
            name = os.path.basename(os.path.normpath(dirpath))
            classes.setdefault(name, []).extend(images)
    return dict(sorted(classes.items()))


def plant_of(class_name):
    """'Apple_healthy' / 'apple_black_rot' -> 'apple'."""
    return class_name.split("_")[0].lower()


def count_by_plant(root):
    """{plant: {class_name: n_images}}"""
    plants = {}
    for name, images in find_class_dirs(root).items():
        plants.setdefault(plant_of(name), {})[name] = len(images)
    return plants


def split(classes, val_ratio, rng):
    """Split every class into training / validation images."""
    train, val = {}, {}
    for name, images in classes.items():
        images = images[:]
        rng.shuffle(images)
        # at least 1 validation image, but always keep 1 for training
        n_val = min(max(1, round(len(images) * val_ratio)), len(images) - 1)
        val[name], train[name] = images[:n_val], images[n_val:]
    return train, val
