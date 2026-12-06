"""Color histogram of the leaf pixels, over 9 color channels."""
import cv2
import numpy as np


def color_channels(img):
    """(name, 2-D channel, matplotlib color) for the color histogram."""
    b, g, r = cv2.split(img)
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    lab_l, lab_a, lab_b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    return [
        ("blue", b, "blue"), ("blue-yellow", lab_b, "yellow"),
        ("green", g, "green"), ("green-magenta", lab_a, "magenta"),
        ("hue", h, "purple"), ("lightness", lab_l, "grey"),
        ("red", r, "red"), ("saturation", s, "cyan"),
        ("value", v, "orange"),
    ]


def plot_histogram(ax, img, mask):
    for name, ch, color in color_channels(img):
        hist = cv2.calcHist([ch], [0], mask, [256], [0, 256]).ravel()
        total = hist.sum()
        if total:
            hist = 100 * hist / total
        ax.plot(hist, color=color, label=name, linewidth=1)
    ax.set_xlim(0, 255)
    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Proportion of pixels (%)")
    ax.legend(title="color Channel", fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)


def histogram_image(img, mask):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(8, 5))
    canvas = FigureCanvasAgg(fig)
    plot_histogram(fig.add_subplot(111), img, mask)
    fig.tight_layout()
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
