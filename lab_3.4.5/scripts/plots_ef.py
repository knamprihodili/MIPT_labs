import json
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loopfit import curve
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from report_style import FIGURES, HERE, LIMITS, WORK

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": (
            r"\usepackage[T2A]{fontenc}"
            r"\usepackage[utf8]{inputenc}"
            r"\usepackage[russian]{babel}"
        ),
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.45,
        "grid.linestyle": ":",
        "axes.axisbelow": True,
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)
mu0 = 4e-7 * np.pi
with open(HERE / "res.json", encoding="utf-8") as stream:
    R = json.load(stream)
with open(WORK / "mu.json") as stream:
    M = json.load(stream)
with open(HERE / "fits_all.json") as stream:
    F = json.load(stream)
FIGURES.mkdir(exist_ok=True)
order = ["F", "P", "S"]
COLORS = {"F": "#187F78", "P": "#3C5DA8", "S": "#A43F58"}
MARKERS = {"F": "o", "P": "s", "S": "^"}
colors = {}
for sample in order:
    group = sorted((r for r in R["rows"] if r["s"] == sample and r["photos"]), key=lambda r: r["H"])
    dark = np.array(to_rgb(COLORS[sample]))
    light = 0.65 * np.ones(3) + 0.35 * dark
    colors.update((r["id"], color) for r, color in zip(group, np.linspace(light, dark, len(group))))
names = {"P": "Пермаллой НП50", "S": "Кремнистое железо", "F": "Феррит 1000НН"}

rows = {r["id"]: r for r in R["rows"]}


points = {
    s: sorted([r for r in R["rows"] if r["s"] == s and "H" in r], key=lambda r: r["H"])
    for s in order
}


def model(H, A, H0, n, c):
    return A * np.tanh((np.abs(H) / H0) ** n) + c * H


def phys(r, k=0):
    p = F["P" + r["photos"][k]]["p"]
    X, Y, _, _ = curve(p, 500)
    return (X - p[5]) * r["hc"], (Y - p[6]) * r["bc"]


def style_axes(axes):
    for ax in axes:
        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.tick_params(which="major", length=4)
        ax.tick_params(which="minor", length=2)


fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.7))
for ax, s in zip(axs, order):
    r = rows[LIMITS[s]]
    H, B = phys(r)
    ax.plot(H, B, "-", lw=1.4, color=COLORS[s])
    ax.plot([-r["Hc_phys"], r["Hc_phys"]], [0, 0], "D", ms=5.5, color="#27364B", mec="white", mew=0.6, zorder=6)
    ax.plot([0, 0], [-r["Br_phys"], r["Br_phys"]], "^", ms=6, color="#C58A25", mec="white", mew=0.6, zorder=6)
    if s != "S":
        ax.plot([r["Hs"], -r["Hs"]], [r["Bs"], -r["Bs"]], "s", ms=5, color="#94519B", mec="white", mew=0.6, zorder=6)
    ax.plot([r["H"], -r["H"]], [r["B"], -r["B"]], "o", color=COLORS[s], ms=5, mec="white", mew=0.6, zorder=6)
    ax.axhline(0, color="0.35", ls="--", lw=0.8)
    ax.axvline(0, color="0.35", ls="--", lw=0.8)
    ax.set_title(names[s], fontsize=14)
    ax.set_xlabel("$H$, А/м", fontsize=15)
    ax.set_ylabel("$B$, Тл", fontsize=15)
style_axes(axs)
handles = [
    Line2D([], [], ls="", marker=marker, ms=6, color=color, mec="white", mew=0.6, label=label)
    for marker, color, label in [
        ("D", "#27364B", r"$\pm H_c$"),
        ("^", "#C58A25", r"$\pm B_r$"),
        ("s", "#94519B", r"$(\pm H_s,\ \pm B_s)$"),
        ("o", "0.3", "вершины петель"),
    ]
]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1), ncol=4,
           fontsize=11, frameon=False, handletextpad=0.4, columnspacing=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(FIGURES / "limit_loops.pdf", dpi=250)
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.8))
for ax, s in zip(axs, order):
    pts = points[s]
    for r in pts:
        H, B = phys(r)
        if r.get("vert") == "ext":
            sx = r["xm"] / max(abs(H / r["hc"]).max(), 1e-9)
            sy = r["yv"] / max(abs(B / r["bc"]).max(), 1e-9)
            H, B = H * sx, B * sy
        ax.plot(H, B, "-", lw=0.65, alpha=0.75, color=colors[r["id"]])
    Hp = np.array([r["H"] for r in pts])
    Bp = np.array([r["B"] for r in pts])
    ax.errorbar(
        Hp,
        Bp,
        xerr=[r["sH"] for r in pts],
        yerr=[r["sB"] for r in pts],
        fmt="o",
        ms=2.5,
        color=COLORS[s],
        capsize=1.5,
        lw=0.7,
        zorder=5,
    )
    g = np.linspace(0, Hp.max(), 400)
    ax.plot(g, model(g, *M[s]["p"]), "-", color=COLORS[s], lw=2.0, label="начальная кривая")
    ax.axhline(0, color="0.35", ls="--", lw=0.8)
    ax.axvline(0, color="0.35", ls="--", lw=0.8)
    ax.set_title(names[s], fontsize=14)
    ax.set_xlabel("$H$, А/м", fontsize=15)
    ax.set_ylabel("$B$, Тл", fontsize=15)
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.28),
              frameon=True, fancybox=False, edgecolor="0.75", facecolor="white",
              framealpha=1, borderpad=0.35)
style_axes(axs)
fig.tight_layout()
fig.savefig(FIGURES / "loops_family.pdf", dpi=250)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)
for s in order:
    pts = points[s]
    H = np.array([r["H"] for r in pts])
    mu = np.array([r["mu"] for r in pts])
    smu = np.array([r["smu"] for r in pts])
    axs[0].errorbar(
        H, mu, yerr=smu, fmt=MARKERS[s], ms=4, capsize=1.5, lw=0.7, color=COLORS[s], label=names[s]
    )
    m = M[s]
    g = np.array(m["grid"])
    if s == "P":
        k = g < 21.5
        axs[1].plot(g[k], np.array(m["mud"])[k], "-", color=COLORS[s], lw=1.3)
        Hm = 0.5 * (H[1:] + H[:-1])
        dm = np.diff([r["B"] for r in pts]) / np.diff(H) / mu0
        axs[1].plot(Hm[dm > 0], dm[dm > 0], "s--", ms=3, color=COLORS[s], lw=0.7, mfc="none")
    else:
        axs[1].fill_between(g, m["lo"], m["hi"], color=COLORS[s], alpha=0.2, lw=0)
        axs[1].plot(g, m["mud"], "-", color=COLORS[s], lw=1.3)
for ax in axs:
    ax.set_xscale("log")
    ax.set_yscale("log")
axs[0].set_ylabel(r"$\mu = B/(\mu_0 H)$", fontsize=14)
axs[0].set_xlabel("$H$, А/м", fontsize=14)
axs[1].set_ylabel(r"$\mu_{\mbox{\scriptsize диф}} = \mu_0^{-1}\,dB/dH$", fontsize=14)
axs[1].set_xlabel("$H$, А/м", fontsize=14)
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1), ncol=3,
           fontsize=12, frameon=False, columnspacing=2)
style_axes(axs)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(FIGURES / "mu.pdf", dpi=250)
pts = points["P"]
H = np.array([r["H"] for r in pts])
B = np.array([r["B"] for r in pts])
print("P finite diff", np.round(0.5 * (H[1:] + H[:-1]), 1), np.round(np.diff(B) / np.diff(H) / mu0))
