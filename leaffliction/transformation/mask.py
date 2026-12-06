"""Separating the leaf from the background, and the disease from the
healthy part of the leaf."""
import cv2
import numpy as np


def leaf_mask(img):
    """Binary mask (uint8 0/255) of the leaf in a BGR image.

    The leaf is yellow/green (high LAB b, low LAB a) and saturated, while
    the background of the data set is a greyish/purple surface. Otsu
    thresholds on those channels are combined, then the largest connected
    object is kept and its holes (dark disease spots) are filled.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b = cv2.GaussianBlur(lab[:, :, 2], (5, 5), 0)
    s = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, mb = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, ms = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.bitwise_or(mb, ms)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.full(mask.shape, 255, np.uint8)
    largest = max(contours, key=cv2.contourArea)
    out = np.zeros_like(mask)
    cv2.drawContours(out, [largest], -1, 255, thickness=cv2.FILLED)
    return out


def apply_mask(img, mask, background=255):
    out = np.full_like(img, background)
    out[mask > 0] = img[mask > 0]
    return out


def disease_mask(img, mask):
    """Pixels of the leaf that are not healthy green (spots, rust, rot)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    healthy = (h >= 30) & (h <= 90) & (s > 40) & (v > 40)
    return ((mask > 0) & ~healthy).astype(np.uint8) * 255
