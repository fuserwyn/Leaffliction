"""The 6 augmentations. Each takes a BGR image and a random.Random and
returns a new image of the same size."""
import cv2
import numpy as np


def flip(img, rng):
    return cv2.flip(img, 1)


def rotate(img, rng):
    h, w = img.shape[:2]
    angle = rng.choice([-1, 1]) * rng.uniform(15, 45)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)


def skew(img, rng):
    """Perspective skew: one side of the image is pulled in."""
    h, w = img.shape[:2]
    d = rng.uniform(0.1, 0.25)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    if rng.random() < 0.5:
        dst = np.float32([[w * d, h * d], [w, 0], [w, h],
                          [w * d, h * (1 - d)]])
    else:
        dst = np.float32([[0, 0], [w * (1 - d), h * d],
                          [w * (1 - d), h * (1 - d)], [0, h]])
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)


def shear(img, rng):
    h, w = img.shape[:2]
    s = rng.choice([-1, 1]) * rng.uniform(0.15, 0.3)
    m = np.float32([[1, s, -s * h / 2], [0, 1, 0]])
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)


def crop(img, rng):
    h, w = img.shape[:2]
    scale = rng.uniform(0.7, 0.85)
    ch, cw = int(h * scale), int(w * scale)
    y = rng.randint(0, h - ch)
    x = rng.randint(0, w - cw)
    return cv2.resize(img[y:y + ch, x:x + cw], (w, h),
                      interpolation=cv2.INTER_LINEAR)


def distortion(img, rng):
    """Smooth elastic-like wave distortion."""
    h, w = img.shape[:2]
    amp = rng.uniform(4, 8) * w / 256
    period = rng.uniform(40, 80) * w / 256
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(h, dtype=np.float32))
    map_x = xs + amp * np.sin(2 * np.pi * ys / period)
    map_y = ys + amp * np.cos(2 * np.pi * xs / period)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


AUGMENTATIONS = {
    "Flip": flip,
    "Rotate": rotate,
    "Skew": skew,
    "Shear": shear,
    "Crop": crop,
    "Distortion": distortion,
}
