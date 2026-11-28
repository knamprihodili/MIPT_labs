from pathlib import Path

from matplotlib.colors import to_hex, to_rgb
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
WORK = LAB / "build" / "oscillograms"
REPORT = LAB
FIGURES = REPORT / "figures"
COLORS = {"F": "#A32559", "P": "#A65010", "S": "#5541A0"}
LIGHT = {"F": "#2853B8", "P": "#187D91", "S": "#D88917"}
LIMITS = {"F": 1, "P": 13, "S": 23}


def loop_colors(rows):
    colors = {}
    for sample, dark in COLORS.items():
        group = sorted((r for r in rows if r["s"] == sample and r["photos"]), key=lambda r: r["H"])
        shades = np.linspace(to_rgb(LIGHT[sample]), to_rgb(dark), len(group))
        colors.update((r["id"], to_hex(shade)) for r, shade in zip(group, shades))
    return colors
