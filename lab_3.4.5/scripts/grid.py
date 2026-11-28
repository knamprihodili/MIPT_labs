import json
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from report_style import WORK


def load(name, res=100):
    im = np.asarray(Image.open(WORK / f"{name}.png").convert("RGB")).astype(float)
    return im


def trace_mask(im):
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    return (
        ((G > 190) & (R > 110) & (G - R < 140))
        | ((G > 200) & (R > 150))
        | ((G > 225) & (G > B + 10))
    )


def lines(profile, n_expected):
    p = profile - uniform_filter1d(profile, 41)
    pk, _ = find_peaks(p, distance=len(p) / (n_expected + 3))
    return pk, p


def detect(im, mask):
    gray = im.mean(axis=2)
    dark = 255 - gray
    dark[mask] = np.median(dark)
    h, w = gray.shape
    colprof = dark[int(h * 0.1) : int(h * 0.9), :].mean(axis=0)
    rowprof = dark[:, int(w * 0.1) : int(w * 0.9)].mean(axis=1)
    return colprof, rowprof


def best_grid(prof, n_div, sprange=None):
    p = prof - uniform_filter1d(prof, 31)
    L = len(p)
    best = None
    rng = (
        np.arange(L / (n_div + 2.2), L / (n_div - 0.3), 0.25)
        if sprange is None
        else np.arange(sprange[0], sprange[1], 0.25)
    )
    for sp in rng:
        span = sp * n_div
        offsets = np.arange(0, L - span, 0.5)
        indices = (offsets[:, None] + sp * np.arange(n_div + 1)).round().astype(int)
        indices = indices[indices[:, -1] < L]
        if len(indices):
            scores = p[indices].sum(axis=1)
            k = np.argmax(scores)
            if best is None or scores[k] > best[0]:
                best = scores[k], sp, offsets[k]
    _, sp, off = best
    idx = []
    for k in range(n_div + 1):
        c = int(round(off + sp * k))
        a, b = max(c - 4, 0), min(c + 5, L)
        idx.append(a + np.argmax(p[a:b]))
    idx = np.array(idx, float)
    k = np.arange(n_div + 1)
    A = np.polyfit(k, idx, 1)
    return A, idx


if __name__ == "__main__":
    out = {}
    for name in sys.argv[1:]:
        im = load(name)
        m = trace_mask(im)
        cp, rp = detect(im, m)
        Ay, iy = best_grid(rp, 8)
        Ax, ix = best_grid(cp, 10, (Ay[0] * 0.94, Ay[0] * 1.08))
        out[name] = dict(Ax=list(Ax), Ay=list(Ay), ix=list(ix), iy=list(iy))
        img = Image.fromarray(im.astype(np.uint8))
        d = ImageDraw.Draw(img)
        for x in ix:
            d.line([(x, 0), (x, img.height)], fill=(255, 0, 0), width=1)
        for y in iy:
            d.line([(0, y), (img.width, y)], fill=(255, 0, 0), width=1)
        mm = Image.fromarray((m * 255).astype(np.uint8))
        img.paste((255, 255, 0), mask=mm.point(lambda v: 120 if v else 0))
        img.save(WORK / f"g_{name}.jpg")
    with open(WORK / "grids.json", "w") as stream:
        json.dump(out, stream)
