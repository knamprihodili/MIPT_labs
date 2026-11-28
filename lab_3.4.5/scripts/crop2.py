import sys

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

from report_style import LAB, WORK

WORK.mkdir(parents=True, exist_ok=True)
for t in sys.argv[1:]:
    filename = LAB / "data/photos" / f"IMG_20261127_{t}.jpg"
    image = ImageOps.exif_transpose(Image.open(filename)).convert("RGB")
    thumbnail = image.copy()
    thumbnail.thumbnail((600, 600))
    pixels = np.asarray(thumbnail).astype(int)
    red, blue = pixels[..., 0], pixels[..., 2]
    mask = red <= blue + 25
    mask = ndi.binary_opening(mask, iterations=2)
    labels, _ = ndi.label(mask)
    height, width = mask.shape
    component = labels[height // 2, width // 2]
    ys, xs = np.nonzero(labels == component)
    scale = image.width / thumbnail.width
    box = [
        int(np.percentile(xs, 1) * scale),
        int(np.percentile(ys, 1) * scale),
        int(np.percentile(xs, 99) * scale),
        int(np.percentile(ys, 99) * scale),
    ]
    cropped = image.crop(box)
    cropped = cropped.resize((2400, int(cropped.height * 2400 / cropped.width)), Image.LANCZOS)
    cropped.save(WORK / f"C{t}.png")
    print(t, box, cropped.size)
