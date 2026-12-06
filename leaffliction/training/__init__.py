"""Training layer: fit the CNN, measure it, package the learnings."""
from .evaluation import evaluate
from .learnings import copy_validation, load_set, sha1, zip_dir
from .trainer import random_flip, recalibrate_bn, train_model

__all__ = ["evaluate", "copy_validation", "load_set", "sha1", "zip_dir",
           "random_flip", "recalibrate_bn", "train_model"]
