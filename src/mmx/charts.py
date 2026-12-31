"""Shared chart styling."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, LIGHT, GRID = "#191919", "#666666", "#cccccc", "#efefef"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def finish(fig, path):
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
