import json
import warnings

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
from measure import coords, tips
from report_style import WORK


def F(x, A, a, c):
    return A * np.tanh(x / a) + c * x


def curve(p, n=400):
    A, a, c, h, xm, x0, y0 = p
    x = np.linspace(-xm, xm, n)
    d = (F(xm - h, A, a, c) - F(xm + h, A, a, c)) / 2
    yu = F(x + h, A, a, c) + d
    yl = F(x - h, A, a, c) - d
    X = np.r_[x[::-1], x] + x0
    Y = np.r_[yu[::-1], yl] + y0
    return X, Y, (x + x0, yu + y0), (x + x0, yl + y0)


def fit(name, clip=None):
    xd, yd, _, _ = coords(name)
    P = np.c_[xd, yd]
    if len(P) > 6000:
        P = P[np.random.default_rng(0).choice(len(P), 6000, replace=False)]
    (xa, ya), (xb, yb) = tips(xd, yd)
    xm0 = (xa - xb) / 2
    x00 = (xa + xb) / 2
    y00 = (ya + yb) / 2
    ym = (ya - yb) / 2
    trace_tree = cKDTree(P)
    best = None
    for a0 in (0.15, 0.4, 1.0, 2.5):
        for h0 in (0.1, 0.4, 1.0, 2.0):
            p0 = [ym, a0, 0.05, h0, xm0, x00, y00]
            lo = [0.0, 0.02, -0.5, 0.0, xm0 * 0.9, x00 - 0.3, y00 - 0.3]
            hi = [20, 20, 3, 5, xm0 * 1.1 + 0.05, x00 + 0.3, y00 + 0.3]

            def res(p):
                X, Y, _, _ = curve(p, 600)
                t = cKDTree(np.c_[X, Y])
                dist, _ = t.query(P)
                d2, _ = trace_tree.query(np.c_[X, Y][::4])
                return np.r_[dist, 0.5 * d2]

            try:
                r = least_squares(
                    res, p0, bounds=(lo, hi), loss="soft_l1", f_scale=0.1, max_nfev=300
                )
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
    X, Y, _, _ = curve(best.x, 600)
    dist, _ = cKDTree(np.c_[X, Y]).query(P)
    return best.x, float(np.median(dist)), float(np.percentile(dist, 90))


if __name__ == "__main__":
    import sys

    out = {}
    names = sys.argv[1:]
    for n in names:
        p, med, p90 = fit(n)
        out[n] = dict(p=list(map(float, p)), med=med, p90=p90)
        print(n, "median dist %.3f  p90 %.3f div" % (med, p90), np.round(p, 3))
    import os

    fn = os.environ.get("FITOUT", WORK / "fits.json")
    try:
        with open(fn) as stream:
            old = json.load(stream)
    except Exception:
        old = {}
    old.update(out)
    with open(fn, "w") as stream:
        json.dump(old, stream, indent=1)
