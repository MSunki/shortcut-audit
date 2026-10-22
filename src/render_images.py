"""
Render every image + foreground mask listed in manifest.csv.

    python render_images.py --manifest data/manifest/manifest.csv --root data

No randomness here: every pixel is determined by the manifest row, so re-running
always produces identical files. Backgrounds are grayscale so color can't leak
the label; the mask is drawn from the exact same geometry as the shape.
"""

import argparse
import csv
import math
import os

import numpy as np
from PIL import Image, ImageDraw

IMG = 64


# ---------------------------------------------------------------- backgrounds
def background(texture, phase):
    """Grayscale texture as an (IMG, IMG, 3) uint8 array."""
    y, x = np.mgrid[0:IMG, 0:IMG]
    if texture == "stripes":          # diagonal stripes, period 8
        on = ((x + y + phase) // 4) % 2 == 0
    elif texture == "dots":           # dot grid, spacing 8
        on = (((x + phase) % 8 - 3.5) ** 2 + ((y + phase) % 8 - 3.5) ** 2) < 4
    elif texture == "checker":        # 8x8 checkerboard
        on = (((x + phase) // 8) + ((y + phase) // 8)) % 2 == 0
    else:
        raise ValueError(texture)
    g = np.where(on, 170, 90).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


# --------------------------------------------------------------------- shapes
def shape_polygon(shape, size, cx, cy, rotation):
    """Vertices for square/triangle; None for circle."""
    if shape == "circle":
        return None
    n = 4 if shape == "square" else 3
    r = size * (math.sqrt(2) if shape == "square" else 1.2)
    r = min(r, size + 1)              # keep inside the margin the manifest reserved
    start = math.radians(rotation)
    return [(cx + r * math.cos(start + 2 * math.pi * k / n),
             cy + r * math.sin(start + 2 * math.pi * k / n)) for k in range(n)]


def draw_mask(shape, size, cx, cy, rotation):
    m = Image.new("L", (IMG, IMG), 0)
    d = ImageDraw.Draw(m)
    poly = shape_polygon(shape, size, cx, cy, rotation)
    if poly is None:
        d.ellipse([cx - size, cy - size, cx + size, cy + size], fill=255)
    else:
        d.polygon(poly, fill=255)
    return np.array(m) > 0


def render(row, bg_texture=None, texture_phase=None):
    """Return (rgb uint8 array, bool mask). Optional overrides make background swaps."""
    tex = bg_texture or row["bg_texture"]
    phase = int(texture_phase if texture_phase is not None else row["texture_phase"])
    img = background(tex, phase)
    mask = draw_mask(row["shape"], int(row["size"]), int(row["cx"]),
                     int(row["cy"]), float(row["rotation"]))
    c = row["fg_color"].lstrip("#")
    img[mask] = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    return img, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest/manifest.csv")
    ap.add_argument("--root", default="data")
    ap.add_argument("--limit", type=int, default=None, help="render only first N rows")
    a = ap.parse_args()

    with open(a.manifest) as f:
        rows = list(csv.DictReader(f))[: a.limit]
    os.makedirs(os.path.join(a.root, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.root, "masks"), exist_ok=True)

    empty = 0
    for i, r in enumerate(rows):
        img, mask = render(r)
        empty += mask.sum() == 0
        Image.fromarray(img).save(os.path.join(a.root, r["image_path"]))
        Image.fromarray((mask * 255).astype(np.uint8)).save(os.path.join(a.root, r["mask_path"]))
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(rows)}")
    assert empty == 0, f"{empty} images have empty masks"
    print(f"Rendered {len(rows)} images and masks into {a.root}/")


if __name__ == "__main__":
    main()
