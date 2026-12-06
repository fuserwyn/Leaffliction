"""Prediction layer: what the trained model says about new leaves."""
from .predictor import evaluate_dir, predict, true_class

__all__ = ["evaluate_dir", "predict", "true_class"]
