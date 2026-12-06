"""Window with the leaf, its mask and the predicted class (predict.py)."""
import os

from ..transformation import apply_mask, leaf_mask


def show(img, predicted, confidence, path):
    import cv2
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8, 6), facecolor="#1e1e1e")
    fig.canvas.manager.set_window_title(os.path.basename(path))
    transformed = apply_mask(img, leaf_mask(img))
    for i, im in enumerate((img, transformed)):
        ax = fig.add_axes([0.04 + i * 0.48, 0.3, 0.44, 0.62])
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.axis("off")
    fig.text(0.5, 0.18, "===       DL classification       ===",
             ha="center", color="white", fontsize=20)
    fig.text(0.5, 0.08, "Class predicted : ", ha="right", color="white",
             fontsize=15)
    fig.text(0.5, 0.08, f"{predicted}", ha="left", color="#7ddc7d",
             fontsize=15)
    fig.text(0.5, 0.02, f"confidence {confidence:.1%}", ha="center",
             color="grey", fontsize=10)
    plt.show()
