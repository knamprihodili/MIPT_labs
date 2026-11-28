import json

import cv2
import numpy as np
from PIL import Image

from report_style import WORK

with open(WORK / "homog.json") as stream:
    HG = json.load(stream)
for n in ["C160522", "C160712", "C161155", "C161307"]:
    a = np.asarray(Image.open(WORK / (n + ".png")).convert("RGB")).astype(int)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    m = ((G > 160) & (G - R > 45) & (B > 120)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, k) if st[i, 4] > 0.05 * st[1:, 4].max()]
    big = np.isin(lab, keep)
    ys, xs = np.nonzero(big)
    H = np.array(HG[n])
    P = cv2.perspectiveTransform(np.c_[xs, ys].astype(np.float32)[None], H)[0]
    core = (G > 235) & (B > 225) & (R > 150) & big
    yc, xc = np.nonzero(core)
    Pc = cv2.perspectiveTransform(np.c_[xc, yc].astype(np.float32)[None], H)[0]
    hw = (np.percentile(P[:, 1], 95) - np.percentile(P[:, 1], 5)) / 2
    Lfull = np.percentile(P[:, 0], 99.8) - np.percentile(P[:, 0], 0.2)
    Lcore = np.percentile(Pc[:, 0], 99.5) - np.percentile(Pc[:, 0], 0.5)
    print(
        n,
        "x range %.2f..%.2f" % (P[:, 0].min(), P[:, 0].max()),
        "Lfull %.2f  Lfull-2hw %.2f  Lcore %.2f  hw %.2f" % (Lfull, Lfull - 2 * hw, Lcore, hw),
    )
