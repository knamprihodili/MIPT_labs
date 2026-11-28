import json
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from scipy.optimize import curve_fit
from report_style import HERE, WORK

mu0 = 4e-7 * np.pi
with open(HERE / "res.json", encoding="utf-8") as stream:
    R = json.load(stream)
rng = np.random.default_rng(3)


def model(H, A, H0, n, c):
    return A * np.tanh((np.abs(H) / H0) ** n) + c * H


def dmodel(H, A, H0, n, c):
    x = (H / H0) ** n
    return A * (1 / np.cosh(x) ** 2) * n * x / H + c


def quantiles(values):
    return (
        float(np.median(values)),
        float(np.percentile(values, 16)),
        float(np.percentile(values, 84)),
    )


out = {}
hrel = np.hypot(R["R0"][1] / R["R0"][0], 0.01)
brel = np.sqrt((R["tau"][1] / R["tau"][0]) ** 2 + 0.03**2 + 0.03**2)
for s in ["F", "P", "S"]:
    pts = sorted([r for r in R["rows"] if r["s"] == s and "H" in r], key=lambda r: r["H"])
    H = np.array([p["H"] for p in pts])
    B = np.array([p["B"] for p in pts])
    sH = np.array([p["sH"] for p in pts])
    sB = np.array([p["sB"] for p in pts])
    sBi = np.array([p["B"] * np.hypot(0.1 / max(p["Y2"], 0.05), 0.0) for p in pts]) + 0.01 * B.max()
    p0 = [B.max(), np.median(H), 2.0, 0.0]
    bounds = ([0, H.min() * 0.2, 0.5, 0], [5 * B.max(), H.max() * 3, 12, B.max() / H.max()])
    p, _ = curve_fit(model, H, B, p0=p0, sigma=sBi, bounds=bounds, maxfev=20000)
    grid = np.linspace(H.min(), H.max(), 400)
    mud = dmodel(grid, *p) / mu0
    sims = []
    maxs = []
    hmax = []
    for _ in range(1500):
        idx = rng.integers(0, len(H), len(H))
        Hs = H[idx] * (1 + hrel * rng.standard_normal())
        Bs = B[idx] * (1 + brel * rng.standard_normal())
        try:
            pp, _ = curve_fit(model, Hs, Bs, p0=p, sigma=sBi[idx], bounds=bounds, maxfev=5000)
        except Exception:
            continue
        m = dmodel(grid, *pp) / mu0
        sims.append(m)
        k = np.argmax(m)
        maxs.append(m[k])
        hmax.append(grid[k])
    sims = np.array(sims)
    lo, hi = np.percentile(sims, [16, 84], axis=0)
    mu = B / (mu0 * H)
    smu = mu * np.hypot(sH / H, sB / B)
    i0 = int(np.argmin(H))
    out[s] = dict(
        p=p.tolist(),
        grid=grid.tolist(),
        mud=mud.tolist(),
        lo=lo.tolist(),
        hi=hi.tolist(),
        mud_max=quantiles(maxs),
        H_mudmax=quantiles(hmax),
        mu_init=(float(mu[i0]), float(smu[i0])),
        H_init=float(H[i0]),
        mu_max=(float(mu.max()), float(smu[np.argmax(mu)])),
        H_mumax=float(H[np.argmax(mu)]),
    )
    print(
        s,
        "fit",
        np.round(p, 4),
        "mu_init %.0f±%.0f at H=%.1f" % (*out[s]["mu_init"], H[i0]),
        "mu_max %.0f±%.0f at %.1f" % (*out[s]["mu_max"], out[s]["H_mumax"]),
        "mudiff max %.0f [%.0f,%.0f] at H %.1f [%.1f,%.1f]"
        % (*out[s]["mud_max"], *out[s]["H_mudmax"]),
    )
WORK.mkdir(parents=True, exist_ok=True)
with open(WORK / "mu.json", "w") as stream:
    json.dump(out, stream)
