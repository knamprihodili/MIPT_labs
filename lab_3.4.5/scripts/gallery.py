import json

import cv2
import numpy as np
from PIL import Image

from crop import crop_screen
from grid import best_grid, detect, trace_mask
from homog import fit_screen
from measure import tips, trace_points
from scipy.ndimage import gaussian_filter1d
from report_style import HERE, LAB, LIMITS, WORK


def axis_readings(im, transform, center, axis):
    # Отсчёт по яркости луча на сечениях вблизи центральной оси.
    extent = 4.5 if axis == "x" else 3.5
    distances = np.arange(0.12, extent, 0.005)
    inverse = np.linalg.inv(transform)
    green = im[:, :, 1].astype(np.float32)
    marks = []
    for side in (-1, 1):
        offsets, positions = [], []
        for offset in np.linspace(-0.16, 0.16, 17):
            along = side * distances
            across = np.full_like(along, offset)
            points = np.column_stack((along, across) if axis == "x" else (across, along))
            pixels = cv2.perspectiveTransform((points + center)[None], inverse)[0].astype(
                np.float32
            )
            brightness = cv2.remap(green, pixels[:, 0:1], pixels[:, 1:2], cv2.INTER_LINEAR).ravel()
            profile = gaussian_filter1d(brightness, 2)
            peak = np.argmax(profile)
            baseline = np.median(profile)
            if profile[peak] - baseline < 25:
                continue
            half_height = (profile[peak] + baseline) / 2
            left = np.flatnonzero(profile[:peak] < half_height)
            right = np.flatnonzero(profile[peak:] < half_height)
            if not len(left) or not len(right):
                continue
            region = slice(left[-1] + 1, peak + right[0])
            offsets.append(offset)
            positions.append(np.average(along[region], weights=profile[region] - baseline))
        if len(offsets) < 5 or min(offsets) >= 0 or max(offsets) <= 0:
            raise ValueError(f"Недостаточно отсчётов для пересечения оси {axis}")
        marks.append(float(np.polyfit(offsets, positions, 1)[1]))
    return marks


def measure_frame(row, photo, scales):
    image = crop_screen(LAB / "data" / "photos" / f"IMG_20261127_{photo}.jpg")
    im = np.asarray(image, dtype=float)
    horizontal, vertical = detect(im, trace_mask(im))
    ay, _ = best_grid(vertical, 8)
    ax, _ = best_grid(horizontal, 10, (ay[0] * 0.94, ay[0] * 1.08))
    transform, _, _, _, grid_error = fit_screen(im, ax, ay)
    x, y, _, _ = trace_points(im, transform)
    vertices = np.array(tips(x, y))
    frame = dict(
        photo=photo,
        row=row["id"],
        sample=row["s"],
        size=image.size,
        transform=transform.tolist(),
        vertices=vertices.tolist(),
        grid_residual=float(grid_error),
    )
    if row["id"] == LIMITS[row["s"]]:
        center = vertices.mean(axis=0)
        readings = {}
        for axis, factor, relative_scale in zip(("x", "y"), (row["hc"], row["bc"]), scales):
            marks = axis_readings(im, transform, center, axis)
            half_span = (marks[1] - marks[0]) / 2
            value = half_span * factor
            error = np.hypot(factor * 0.07 / np.sqrt(2), value * relative_scale)
            readings[axis] = dict(marks=marks, value=value, error=error)
        frame.update(center=center.tolist(), readings=readings)
        print(photo, readings, flush=True)
    image.thumbnail((1100, 900), Image.Resampling.LANCZOS)
    image.save(WORK / f"{photo}.jpg", quality=90, subsampling=0)
    return frame


def prepare_frames():
    WORK.mkdir(parents=True, exist_ok=True)
    report = json.loads((HERE / "res.json").read_bytes())
    resistance, sr = report["R0"]
    tau, st = report["tau"]
    scales = np.hypot(sr / resistance, 0.01), np.sqrt((st / tau) ** 2 + 2 * 0.03**2)
    frames = []
    for row in report["rows"]:
        for photo in row["photos"]:
            print(f"№ {row['id']} • {photo}", flush=True)
            frames.append(measure_frame(row, photo, scales))
    (WORK / "frames.json").write_text(json.dumps(frames, indent=2), encoding="utf-8")
    return frames


def make_gallery(frames):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from loopfit import curve
    from report_style import FIGURES, REPORT, loop_colors

    report = json.loads((HERE / "res.json").read_bytes())
    fits = json.loads((HERE / "fits_all.json").read_bytes())
    rows = {row["id"]: row for row in report["rows"]}
    colors = loop_colors(report["rows"])
    destination = FIGURES / "gallery"
    destination.mkdir(parents=True, exist_ok=True)
    appendix = [
        r"\clearpage", r"\appendix", r"\onecolumngrid",
        r"\section{Галерея осциллограмм петель гистерезиса}",
        "На фотографиях показаны восстановленные петли и вершины светового следа. "
        "На снимках №~1, 13 и 23 крестиками отмечены пересечения для определения "
        "$H_c$, плюсами~--- для определения $B_r$. "
        "Цвет каждой петли соответствует её цвету на графике семейства. "
        "Повторные снимки №~2 и 12 приведены отдельно; снимок №~11 отсутствует.",
    ]
    for i, frame in enumerate(frames):
        photo = frame["photo"]
        row = rows[frame["row"]]
        inverse = np.linalg.inv(frame["transform"])
        image = Image.open(WORK / f"{photo}.jpg")
        scale = np.array(image.size) / frame["size"]

        def pixels(points):
            return cv2.perspectiveTransform(np.asarray(points, float)[None], inverse)[0] * scale

        fig, ax = plt.subplots(figsize=(6, 6 * image.height / image.width))
        fig.subplots_adjust(0, 0, 1, 1)
        ax.imshow(image)
        x, y, _, _ = curve(fits["P" + photo]["p"], 500)
        line = pixels(np.column_stack((x, y)))
        ax.plot(*line.T, color=colors[row["id"]], lw=2.475)
        marks = pixels(frame["vertices"])
        ax.plot(*marks.T, "o", ms=4, mfc="none", mec="black", mew=0.8)
        if "readings" in frame:
            cx, cy = frame["center"]
            for axis, marker in (("x", "x"), ("y", "+")):
                points = [(cx + t, cy) if axis == "x" else (cx, cy + t)
                          for t in frame["readings"][axis]["marks"]]
                ax.plot(*pixels(points).T, marker, color="black", ms=5, mew=0.9)
        ax.set(xlim=(-0.5, image.width-0.5), ylim=(image.height-0.5, -0.5))
        ax.axis("off")
        fig.savefig(destination / f"{photo}.pdf", dpi=200)
        plt.close(fig)
        if i % 4 == 0:
            if i:
                appendix.append(r"\clearpage")
            appendix.extend([r"\begin{figure}[!ht]", r"\centering"])
        appendix.extend([
            r"\begin{minipage}[t]{0.48\textwidth}",
            r"\centering",
            rf"\includegraphics[width=\linewidth]{{gallery/{photo}.pdf}}",
            r"\caption{" + f"{report['samples'][row['s']]['name']}, опыт №~{row['id']}. "
            + f"$I = {row['I']}$~мА, $K_x = {row['Kx']}$~мВ/дел., "
            + f"$K_y = {row['Ky']}$~мВ/дел. "
            + f"Снимок {photo[:2]}:{photo[2:4]}:{photo[4:]}" + ".}",
            r"\end{minipage}",
        ])
        if i % 2 == 0:
            appendix.append(r"\hfill")
        elif i % 4 == 1 and i != len(frames)-1:
            appendix.append(r"\par\medskip")
        if i % 4 == 3 or i == len(frames)-1:
            appendix.append(r"\end{figure}")
    (REPORT / "appendix.tex").write_text("\n".join(appendix)+"\n", encoding="utf-8")


if __name__ == "__main__":
    make_gallery(prepare_frames())
