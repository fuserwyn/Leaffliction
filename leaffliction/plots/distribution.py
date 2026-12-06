"""Pie and bar charts of the class distribution (Distribution.py)."""
import os

import matplotlib.pyplot as plt


def plot_plant(plant, counts, save_dir=None):
    names = list(counts)
    values = [counts[n] for n in names]
    colors = plt.cm.tab10.colors
    colors = [colors[i % len(colors)] for i in range(len(names))]

    fig, (ax_pie, ax_bar) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{plant} class distribution", fontsize=14)
    ax_pie.pie(values, labels=names, colors=colors, autopct="%1.1f%%",
               startangle=90, counterclock=False)
    ax_pie.axis("equal")
    bars = ax_bar.bar(names, values, color=colors)
    ax_bar.bar_label(bars)
    ax_bar.set_ylabel("Number of images")
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.set_axisbelow(True)
    plt.setp(ax_bar.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"{plant}_distribution.png")
        fig.savefig(path)
        print(f"Saved {path}")
    return fig
