"""The transformations of the subject: each takes a BGR image and the
leaf mask and returns a BGR image showing one feature of the leaf."""
import cv2
import numpy as np

from .mask import apply_mask, disease_mask, leaf_mask

BLUE = (255, 0, 0)
GREEN = (0, 255, 0)
MAGENTA = (255, 0, 255)
ORANGE = (0, 128, 255)


def gaussian_blur(img, mask):
    """Saturation-thresholded grey image, smoothed by a Gaussian blur."""
    s = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    _, binary = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    blur = cv2.GaussianBlur(binary, (7, 7), 0)
    return cv2.cvtColor(blur, cv2.COLOR_GRAY2BGR)


def masked(img, mask):
    return apply_mask(img, mask)


def roi_objects(img, mask):
    """Leaf objects (green) inside the region of interest (blue box)."""
    out = img.copy()
    x, y, w, h = cv2.boundingRect(mask)
    out[mask > 0] = (0.4 * out[mask > 0] + 0.6 * np.array(GREEN)).astype(
        np.uint8)
    t = max(2, img.shape[0] // 100)
    cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), BLUE, t)
    return out


def _largest_contour(mask):
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea) if contours else None


def analyze_object(img, mask):
    """Shape analysis: contour, convex hull, main axes and disease areas."""
    out = img.copy()
    t = max(1, img.shape[0] // 128)
    cnt = _largest_contour(mask)
    if cnt is None:
        return out
    dis = disease_mask(img, mask)
    dcnts, _ = cv2.findContours(dis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, dcnts, -1, BLUE, t)
    cv2.drawContours(out, [cv2.convexHull(cnt)], -1, MAGENTA, t)
    cv2.drawContours(out, [cnt], -1, MAGENTA, t)
    x, y, w, h = cv2.boundingRect(cnt)
    m = cv2.moments(cnt)
    if m["m00"]:
        cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
        cv2.line(out, (cx, y), (cx, y + h - 1), MAGENTA, t)
        cv2.line(out, (x, cy), (x + w - 1, cy), MAGENTA, t)
        cv2.circle(out, (cx, cy), 3 * t, MAGENTA, -1)
    return out


def pseudolandmarks(img, mask, n=20):
    """Points on the left/right edges (blue/magenta) and the centre
    (orange) of the leaf, sampled on n horizontal bands."""
    out = img.copy()
    r = max(2, img.shape[0] // 64)
    ys = np.where(mask.any(axis=1))[0]
    if ys.size == 0:
        return out
    for y in np.linspace(ys[0], ys[-1], n).astype(int):
        xs = np.where(mask[y] > 0)[0]
        if xs.size == 0:
            continue
        cv2.circle(out, (int(xs[0]), int(y)), r, BLUE, -1)
        cv2.circle(out, (int(xs[-1]), int(y)), r, MAGENTA, -1)
        cv2.circle(out, (int((xs[0] + xs[-1]) // 2), int(y)), r, ORANGE, -1)
    return out


TRANSFORMATIONS = {
    "Blur": gaussian_blur,
    "Mask": masked,
    "ROI": roi_objects,
    "Analyze": analyze_object,
    "Landmarks": pseudolandmarks,
}
TITLES = {
    "Blur": "Gaussian blur",
    "Mask": "Mask",
    "ROI": "Roi objects",
    "Analyze": "Analyze object",
    "Landmarks": "Pseudolandmarks",
}


def transform(img, names):
    """{name: transformed image} for the given names, and the leaf mask."""
    mask = leaf_mask(img)
    return {n: TRANSFORMATIONS[n](img, mask) for n in names}, mask
