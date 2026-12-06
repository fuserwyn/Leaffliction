#!/usr/bin/env python3
"""Tests of every layer of the leaffliction package on synthetic images
(no data set needed). Run: python tests/test_layers.py"""
import os
import random
import sys
import tempfile
import zipfile

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))))

from leaffliction.augmentation import AUGMENTATIONS, augmented_path, \
    balance_classes  # noqa: E402
from leaffliction.data import find_class_dirs, plant_of, split  # noqa: E402
from leaffliction.model import LeafNet, load_model, preprocess, \
    save_model, to_tensor  # noqa: E402
from leaffliction.prediction import predict, true_class  # noqa: E402
from leaffliction.training import evaluate, sha1, train_model, \
    zip_dir  # noqa: E402
from leaffliction.transformation import TRANSFORMATIONS, apply_mask, \
    disease_mask, leaf_mask, transform  # noqa: E402


def leaf(spot=False, seed=0):
    """Grey-purple background with a green elliptic leaf (and a spot)."""
    rng = np.random.default_rng(seed)
    img = np.full((256, 256, 3), (150, 130, 140), np.uint8)
    img = cv2.add(img, rng.integers(0, 12, img.shape, dtype=np.uint8))
    cv2.ellipse(img, (128, 128), (80, 110), 0, 0, 360, (40, 170, 60), -1)
    if spot:
        cv2.circle(img, (110, 110), 18, (30, 80, 160), -1)
    return img


def make_dataset(root, per_class=6):
    for name, spot in (("Apple_healthy", False), ("Apple_rust", True)):
        d = os.path.join(root, name)
        os.makedirs(d)
        for i in range(per_class):
            cv2.imwrite(os.path.join(d, f"image ({i}).JPG"),
                        leaf(spot, seed=i))


TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


# ---------------------------------------------------------------- data

@test
def data_classes_and_split():
    with tempfile.TemporaryDirectory() as root:
        make_dataset(root, 10)
        classes = find_class_dirs(root)
        assert list(classes) == ["Apple_healthy", "Apple_rust"]
        assert all(len(v) == 10 for v in classes.values())
        train, val = split(classes, 0.2, random.Random(42))
        for c in classes:
            assert len(val[c]) == 2 and len(train[c]) == 8
            assert not set(val[c]) & set(train[c])
    assert plant_of("Grape_Black_rot") == "grape"


@test
def data_split_keeps_one_of_each():
    train, val = split({"A": ["a"], "B": ["b1", "b2"]}, 0.2,
                       random.Random(0))
    assert len(val["B"]) == 1 and len(train["B"]) == 1
    assert len(val["A"]) == 0 and len(train["A"]) == 1


# ---------------------------------------------------------------- augmentation

@test
def augmentations_keep_the_size():
    img = leaf()
    for name, fn in AUGMENTATIONS.items():
        out = fn(img, random.Random(1))
        assert out.shape == img.shape, name
        assert not np.array_equal(out, img), f"{name} changed nothing"
    flip = AUGMENTATIONS["Flip"]
    assert np.array_equal(flip(flip(img, None), None), img)


@test
def balancing_reaches_the_biggest_class():
    with tempfile.TemporaryDirectory() as root:
        make_dataset(os.path.join(root, "src"), 4)
        classes = find_class_dirs(os.path.join(root, "src"))
        classes["Apple_rust"] = classes["Apple_rust"][:2]
        final = balance_classes(classes, os.path.join(root, "src"),
                                os.path.join(root, "dst"),
                                random.Random(0))
        assert final == {"Apple_healthy": 4, "Apple_rust": 4}
        out = find_class_dirs(os.path.join(root, "dst"))
        assert len(out["Apple_rust"]) == 4
    assert augmented_path("a/b.JPG", "Flip", "o") == os.path.join(
        "o", "b_Flip.JPG")


# ------------------------------------------------------------ transformation

@test
def mask_finds_the_leaf():
    img = leaf(spot=True)
    mask = leaf_mask(img)
    expected = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(expected, (128, 128), (80, 110), 0, 0, 360, 255, -1)
    iou = ((mask > 0) & (expected > 0)).sum() / (
        (mask > 0) | (expected > 0)).sum()
    assert iou > 0.9, iou
    assert (apply_mask(img, mask)[0, 0] == 255).all()
    assert disease_mask(img, mask)[110, 110] == 255
    assert disease_mask(img, mask)[200, 128] == 0


@test
def every_transformation_runs():
    results, mask = transform(leaf(spot=True), list(TRANSFORMATIONS))
    assert set(results) == set(TRANSFORMATIONS)
    assert all(im.shape == (256, 256, 3) for im in results.values())


# ---------------------------------------------------------------- model

@test
def network_shapes_and_parameters():
    model = LeafNet(8).eval()
    x = to_tensor(np.stack([preprocess(leaf()), preprocess(leaf(True))]))
    assert x.shape == (2, 3, 128, 128)
    assert -1 <= float(x.min()) and float(x.max()) <= 1
    assert model(x).shape == (2, 8)
    assert sum(p.numel() for p in model.parameters()) == 1175272


@test
def save_and_load_give_the_same_outputs():
    model = LeafNet(2).eval()
    x = to_tensor(preprocess(leaf())[None])
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "learnings"))
        save_model(model, ["A", "B"],
                   os.path.join(root, "learnings", "model.pt"))
        zip_dir(os.path.join(root, "learnings"),
                os.path.join(root, "l.zip"))
        loaded, classes, size = load_model(os.path.join(root, "l.zip"),
                                           torch.device("cpu"))
    assert classes == ["A", "B"] and size == 128
    assert torch.allclose(model(x), loaded(x))


# ---------------------------------------------------------------- training

@test
def tiny_training_learns_the_spot():
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    x = np.stack([preprocess(leaf(s, i)) for s in (0, 1) for i in range(8)])
    y = np.array([0] * 8 + [1] * 8)
    model = train_model(x, y, 2, epochs=3, device=torch.device("cpu"),
                        bs=8, min_steps=10)
    assert evaluate(model, x, y, torch.device("cpu")) == 1.0


@test
def signature_is_the_sha1():
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "a.zip")
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("x.txt", "leaf")
        import hashlib
        with open(path, "rb") as f:
            assert sha1(path) == hashlib.sha1(f.read()).hexdigest()


# ---------------------------------------------------------------- prediction

@test
def prediction_and_true_class():
    classes = ["Apple_healthy", "Apple_rust"]
    assert true_class("x/Apple_rust/image (1).JPG", classes) == "Apple_rust"
    assert true_class("Unit_test1/apple_healthy2.JPG", classes) == \
        "Apple_healthy"
    assert true_class("Unit_test1/leaf.JPG", classes) is None
    pred, conf = predict(LeafNet(2).eval(), [leaf()], torch.device("cpu"),
                         128)
    assert pred.shape == (1,) and 0.5 <= conf[0] <= 1


def main():
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f"  ok    {fn.__name__}")
        except Exception as e:  # report every test, then fail at the end
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} tests passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
