"""Leaffliction: leaf disease classification.

Layers, from the images up to the predictions:

    data/            images on disk, classes, train/validation split
    augmentation/    6 image augmentations, balancing of the classes
    transformation/  leaf mask and the features drawn on the leaf
    model/           the CNN, its input preprocessing, saving/loading
    training/        training loop, evaluation, learnings .zip + sha1
    prediction/      class of an image, accuracy over a directory
    plots/           matplotlib windows of the programs

The programs of the subject (Distribution.py, Augmentation.py,
Transformation.py, train.py, predict.py) are thin command lines at the
root of the project on top of this package.
"""
