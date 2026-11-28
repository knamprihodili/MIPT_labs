import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

from report_style import LAB, WORK


def crop_screen(filename):
    image = ImageOps.exif_transpose(Image.open(filename)).convert("RGB")
    thumbnail = image.copy()
    thumbnail.thumbnail((600, 600))
    pixels = np.asarray(thumbnail).astype(int)
    red, blue = pixels[..., 0], pixels[..., 2]
    mask = blue > red + 4
    mask = ndi.binary_closing(mask, iterations=2)
    mask = ndi.binary_opening(mask, iterations=3)
    labels, count = ndi.label(mask)
    height, width = mask.shape
    component = labels[height // 2, width // 2]
    if component == 0:
        sizes = ndi.sum(mask, labels, range(1, count + 1))
        component = np.argmax(sizes) + 1
    ys, xs = np.nonzero(labels == component)
    scale = image.width / thumbnail.width
    box = [
        int(np.percentile(xs, 0.5) * scale),
        int(np.percentile(ys, 0.5) * scale),
        int(np.percentile(xs, 99.5) * scale),
        int(np.percentile(ys, 99.5) * scale),
    ]
    cropped = image.crop(box)
    if cropped.width > 2400:
        cropped = cropped.resize((2400, int(cropped.height * 2400 / cropped.width)), Image.LANCZOS)
    return cropped


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    for filename in sorted((LAB / "data/photos").glob("*.jpg")):
        name = "P" + filename.stem[-6:]
        crop_screen(filename).save(WORK / f"{name}.png")
