import json
import sys

import cv2
import numpy as np
from grid import load, trace_mask
from PIL import Image, ImageDraw

from report_style import WORK


def fit_lines(name, iters=3):
    im = load(name)
    with (WORK / "grids.json").open() as stream:
        grid = json.load(stream)[name]
    return fit_screen(im, grid["Ax"], grid["Ay"], iters)


def fit_screen(im, Ax, Ay, iters=3):
    tm = trace_mask(im)
    gray = im.mean(2).astype(np.float32)
    bg = cv2.blur(gray, (31, 31))
    dark = (gray < bg - 10) & ~cv2.dilate(tm.astype(np.uint8), np.ones((9, 9))).astype(bool)
    ys, xs = np.nonzero(dark)
    sp = (Ax[0] + Ay[0]) / 2
    V = [(Ax[1] + Ax[0] * k, 0.0) for k in range(11)]
    Hh = [(Ay[1] + Ay[0] * j, 0.0) for j in range(9)]
    for it in range(iters):
        tol = sp * (0.12 if it == 0 else 0.06)
        newV = []
        for a, b in V:
            r = np.abs(xs - (a + b * ys)) < tol
            if r.sum() > 50:
                p = np.polyfit(ys[r], xs[r], 1)
                newV.append((p[1], p[0]))
            else:
                newV.append((a, b))
        newH = []
        for c, d in Hh:
            r = np.abs(ys - (c + d * xs)) < tol
            if r.sum() > 50:
                p = np.polyfit(xs[r], ys[r], 1)
                newH.append((p[1], p[0]))
            else:
                newH.append((c, d))
        V, Hh = newV, newH
    src, dst = [], []
    for k, (a, b) in enumerate(V):
        for j, (c, d) in enumerate(Hh):
            x = (a + b * c) / (1 - b * d)
            y = c + d * x
            src.append((x, y))
            dst.append((k - 5, 4 - j))
    src = np.array(src, np.float32)
    dst = np.array(dst, np.float32)
    Hm, mask = cv2.findHomography(src, dst, cv2.RANSAC, 0.08)
    err = np.abs(cv2.perspectiveTransform(src[None], Hm)[0] - dst).max()
    return Hm, V, Hh, im, err


if __name__ == "__main__":
    out = {}
    for name in sys.argv[1:]:
        Hm, V, Hh, im, err = fit_lines(name)
        out[name] = Hm.tolist()
        print(name, "max grid residual (div) =", round(float(err), 3))
        img = Image.fromarray(im.astype(np.uint8))
        d = ImageDraw.Draw(img)
        h, w = im.shape[:2]
        for a, b in V:
            d.line([(a, 0), (a + b * h, h)], fill=(255, 0, 0), width=2)
        for c, dd in Hh:
            d.line([(0, c), (w, c + dd * w)], fill=(255, 0, 0), width=2)
        img.save(WORK / f"h_{name}.jpg")
    with open(WORK / "homog.json", "w") as stream:
        json.dump(out, stream)
