import json

import numpy as np
from grid import load, trace_mask
from PIL import Image, ImageDraw
from skimage.morphology import disk, skeletonize

from report_style import WORK


def coords(name):
    with (WORK / "homog.json").open() as stream:
        transform = np.array(json.load(stream)[name])
    return trace_points(load(name), transform)


def trace_points(im, transform):
    m = trace_mask(im)
    from scipy import ndimage as ndi

    m = ndi.binary_closing(m, structure=disk(2))
    lab, n = ndi.label(m)
    sz = ndi.sum(m, lab, range(1, n + 1))
    keep = [i + 1 for i, v in enumerate(sz) if v > 0.08 * sz.max()]
    m = np.isin(lab, keep)
    sk = skeletonize(m)
    ys, xs = np.nonzero(sk)
    import cv2

    P = cv2.perspectiveTransform(np.c_[xs, ys].astype(np.float32)[None], transform)[0]
    xd, yd = P[:, 0].astype(float), P[:, 1].astype(float)
    k = (np.abs(xd) <= 5.02) & (np.abs(yd) <= 3.9)
    return xd[k], yd[k], im, m


def tips(xd, yd):
    def avg(i):
        r = np.hypot(xd - xd[i], yd - yd[i]) < 0.12
        return xd[r].mean(), yd[r].mean()

    xr = (xd.max() - xd.min()) / 2
    yr = (yd.max() - yd.min()) / 2
    xc = (xd.max() + xd.min()) / 2
    yc = (yd.max() + yd.min()) / 2
    q = (xd - xc) / xr + (yd - yc) / yr
    return avg(np.argmax(q)), avg(np.argmin(q))


def tips_old(xd, yd):
    P = np.c_[xd, yd]
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    d = vt[0] if vt[0][0] > 0 else -vt[0]
    pr = (P - c) @ d
    i1, i2 = np.argmax(pr), np.argmin(pr)

    def avg(i):
        r = np.hypot(xd - xd[i], yd - yd[i]) < 0.12
        return xd[r].mean(), yd[r].mean()

    return avg(i1), avg(i2)


def crossings(xd, yd, axis):
    if axis == "x":
        v, w = xd, yd
    else:
        v, w = yd, xd
    sel = np.abs(w - np.median(w) * 0) < 0.06
    vals = np.sort(v[sel])
    if len(vals) == 0:
        return []
    clusters = [[vals[0]]]
    for a in vals[1:]:
        if a - clusters[-1][-1] < 0.15:
            clusters[-1].append(a)
        else:
            clusters.append([a])
    return [float(np.mean(c)) for c in clusters]


if __name__ == "__main__":
    res = {}
    with (WORK / "homog.json").open() as stream:
        HG = json.load(stream)
    for name in sorted(HG):
        xd, yd, im, m = coords(name)
        (xa, ya), (xb, yb) = tips(xd, yd)
        cx = crossings(xd, yd, "x")
        cy = crossings(xd, yd, "y")
        res[name] = dict(
            tipA=(xa, ya),
            tipB=(xb, yb),
            cross_x=cx,
            cross_y=cy,
            xmin=float(xd.min()),
            xmax=float(xd.max()),
            ymin=float(yd.min()),
            ymax=float(yd.max()),
        )
        print(
            name,
            f"A=({xa:+.2f},{ya:+.2f}) B=({xb:+.2f},{yb:+.2f}) 2X={xa - xb:.2f} 2Y={ya - yb:.2f}",
            "cx",
            [round(c, 2) for c in cx],
            "cy",
            [round(c, 2) for c in cy],
        )
        img = Image.fromarray(im.astype(np.uint8))
        d = ImageDraw.Draw(img)
        import cv2

        Hi = np.linalg.inv(np.array(HG[name]))
        for x, y in [(xa, ya), (xb, yb)]:
            px, py = cv2.perspectiveTransform(np.array([[[x, y]]], np.float32), Hi)[0, 0]
            d.ellipse([px - 8, py - 8, px + 8, py + 8], outline=(255, 0, 0), width=3)
        img.save(WORK / f"t_{name}.jpg")
    with open(WORK / "meas.json", "w") as stream:
        json.dump(res, stream, indent=1)
