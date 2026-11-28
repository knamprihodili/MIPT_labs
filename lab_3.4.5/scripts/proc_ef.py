import json

import numpy as np
from scipy.optimize import brentq
from report_style import HERE

mu0 = 4e-7 * np.pi
with open(HERE / "fits_all.json") as stream:
    F = json.load(stream)
# Калибровка: номер, Kx (мВ/дел), I (А), размах (дел), снимок.
cal = [
    ("CX01", 50, 0.350, 7.40, "160522"),
    ("CX02", 20, 0.141, 7.50, "160712"),
    ("CX03", 10, 0.0489, 7.20, "161155"),
    ("CX04", 200, 1.007, 5.25, "161307"),
]
calrows = []
for cid, K, I, X, ph in cal:
    mx = 2 * np.sqrt(2) * I / X
    smx = mx * np.hypot(0.07 / X, 0.003 / I if I > 0.1 else 0.0003 / I)
    calrows.append(
        dict(
            id=cid,
            Kx=K,
            I=I,
            X=X,
            mx=mx,
            smx=smx,
            R0=K / 1000 / mx,
            sR0=K / 1000 / mx * smx / mx,
            photo=ph,
        )
    )
good = [r for r in calrows if r["id"] != "CX03"]
R0 = np.mean([r["R0"] for r in good])
sR0 = np.hypot(
    np.std([r["R0"] for r in good], ddof=1) / np.sqrt(len(good)),
    np.mean([r["sR0"] for r in good]) / np.sqrt(len(good)),
)
r3 = [r for r in calrows if r["id"] == "CX03"][0]
R0_70 = 0.01 / (2 * np.sqrt(2) * 0.070 / r3["X"])
w0 = 2 * np.pi * 50
ratio = 5.48 / 0.0394
tau = np.sqrt(ratio**2 - 1) / w0
stau = 0.02
sKy = 0.03
sS = 0.03
S = {
    "F": dict(name="Феррит 1000НН", N0=42, Ni=400, S=3.0e-4, L=0.25),
    "P": dict(name="Пермаллой НП50", N0=20, Ni=300, S=0.76e-4, L=0.133),
    "S": dict(name="Кремнистое железо", N0=20, Ni=200, S=2.0e-4, L=0.11),
}
# Номер, образец, I (мА), Kx и Ky (мВ/дел), снимки.
tab = [
    (1, "F", 368, 50, 20, ["143350"]),
    (2, "F", 324, 50, 20, ["144012", "144056"]),
    (3, "F", 258.3, 50, 20, ["144156"]),
    (4, "F", 224.5, 50, 20, ["144311"]),
    (5, "F", 157.8, 20, 10, ["144419"]),
    (6, "F", 130.4, 20, 10, ["144828"]),
    (7, "F", 111.1, 20, 10, ["145046"]),
    (8, "F", 97.1, 20, 10, ["145250"]),
    (9, "F", 77.4, 10, 5, ["145410"]),
    (10, "F", 51.7, 20, 5, ["145623"]),
    (11, "F", 27.2, 20, 5, []),
    (12, "F", 12.78, 20, 5, ["145753", "145756"]),
    (13, "P", 214, 50, 50, ["151347"]),
    (14, "P", 159, 50, 50, ["151400"]),
    (15, "P", 131.3, 50, 50, ["151434"]),
    (16, "P", 114.6, 20, 20, ["151524"]),
    (17, "P", 101.6, 20, 20, ["151631"]),
    (18, "P", 88.2, 20, 10, ["151714"]),
    (19, "P", 75.6, 20, 10, ["151852"]),
    (20, "P", 58.6, 20, 5, ["152205"]),
    (21, "P", 41.4, 20, 5, ["152352"]),
    (22, "P", 19.9, 20, 5, ["152433"]),
    (23, "S", 1060, 200, 20, ["153114"]),
    (24, "S", 933, 200, 20, ["153159"]),
    (25, "S", 820, 200, 20, ["153240"]),
    (26, "S", 706, 200, 20, ["153322"]),
    (27, "S", 601, 200, 20, ["153503"]),
    (28, "S", 503, 200, 20, ["153607"]),
    (29, "S", 375, 50, 10, ["153730"]),
    (30, "S", 287, 50, 10, ["153819"]),
    (31, "S", 200.5, 50, 10, ["153919"]),
    (32, "S", 133.5, 20, 5, ["154006"]),
    (33, "S", 71.4, 20, 5, ["154127"]),
]


def Fm(x, A, a, c):
    return A * np.tanh(x / a) + c * x


def lp(p):
    A, a, c, h, xm, x0, y0 = p
    d = (Fm(xm - h, A, a, c) - Fm(xm + h, A, a, c)) / 2

    def yu(x):
        return Fm(x + h, A, a, c) + d

    def yl(x):
        return Fm(x - h, A, a, c) - d

    try:
        Hc = -brentq(yu, -xm, 0)
    except ValueError:
        Hc = np.nan
    xs = np.linspace(0, xm, 3000)
    sep = yu(xs) - yl(xs)
    k = np.nonzero(sep > 0.1)[0]
    Xs = xs[k.max()] if len(k) else np.nan
    return dict(xm=xm, yv=yu(xm), Hc=Hc, Br=yu(0.0), Xs=Xs, Ys=(yu(Xs) + yl(Xs)) / 2)


from measure import coords

EXT = {}
for i, s_, I_, Kx_, Ky_, ph_ in tab:
    if i in (16, 17, 18, 19, 20):
        xd, yd, _, _ = coords("P" + ph_[0])
        EXT[i] = (
            float(np.percentile(xd, 99.7) - np.percentile(xd, 0.3)),
            float(np.percentile(yd, 99.7) - np.percentile(yd, 0.3)),
        )
rows = []
for i, s, I, Kx, Ky, ph in tab:
    P = S[s]
    mx = Kx / 1000 / R0
    hc = P["N0"] * mx / P["L"]
    bc = tau * Ky / 1000 / (P["S"] * P["Ni"])
    hrel = np.hypot(sR0 / R0, 0.01)
    brel = np.sqrt((stau / tau) ** 2 + sKy**2 + sS**2)
    r = dict(
        id=i,
        s=s,
        I=I,
        Kx=Kx,
        Ky=Ky,
        photos=ph,
        hc=hc,
        bc=bc,
        Xexp=2 * np.sqrt(2) * I / 1000 * R0 / (Kx / 1000),
    )
    if ph:
        L = [lp(F["P" + p]["p"]) for p in ph]
        med = max(F["P" + p]["med"] for p in ph)
        for k in L[0]:
            r[k] = float(np.mean([l[k] for l in L]))
        if i in EXT:
            r["xm"], r["yv"] = EXT[i][0] / 2, EXT[i][1] / 2
            r["vert"] = "ext"
        r["X2"] = 2 * r["xm"]
        r["Y2"] = 2 * r["yv"]
        r["med"] = med
        sX = np.hypot(0.07, med)
        r["H"] = hc * r["xm"]
        r["B"] = bc * r["yv"]
        r["sH"] = r["H"] * np.hypot(sX / r["X2"], hrel)
        r["sB"] = r["B"] * np.hypot(sX / r["Y2"], brel)
        r["mu"] = r["B"] / (mu0 * r["H"])
        r["smu"] = r["mu"] * np.hypot(r["sH"] / r["H"], r["sB"] / r["B"])
        r["Hc_phys"] = hc * r["Hc"]
        r["Br_phys"] = bc * r["Br"]
        r["Hs"] = hc * r["Xs"]
        r["Bs"] = bc * r["Ys"]
    rows.append(r)
out = dict(
    cal=calrows, R0=(R0, sR0), R0_70=R0_70, tau=(tau, stau), ratio=ratio, rows=rows, samples=S
)
with open(HERE / "res.json", "w", encoding="utf-8") as stream:
    json.dump(out, stream, indent=1, ensure_ascii=False, default=float)
print(
    "R0 = %.4f ± %.4f" % (R0, sR0),
    [round(r["R0"], 3) for r in calrows],
    "CX03@70mA",
    round(R0_70, 3),
)
print("tau %.4f" % tau)
for r in rows:
    if "H" in r:
        print(
            "%2d %s I=%6.1f Kx/Ky=%3d/%2d X2=%.2f (exp %.2f, %+3.0f%%) Y2=%.2f H=%7.1f±%5.1f B=%.3f±%.3f mu=%6.0f±%4.0f Hc=%.1f Br=%.3f Hs=%.1f Bs=%.3f"
            % (
                r["id"],
                r["s"],
                r["I"],
                r["Kx"],
                r["Ky"],
                r["X2"],
                r["Xexp"],
                100 * (r["X2"] / r["Xexp"] - 1),
                r["Y2"],
                r["H"],
                r["sH"],
                r["B"],
                r["sB"],
                r["mu"],
                r["smu"],
                r["Hc_phys"],
                r["Br_phys"],
                r["Hs"],
                r["Bs"],
            )
        )
