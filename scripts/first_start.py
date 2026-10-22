"""
First-start experiment: 10 pairs with identical shapes and different backgrounds.
Checks that label and foreground mask are unchanged, writes pairs.csv and a grid figure.

    python first_start.py --manifest data/manifest/manifest.csv --out data/first_start
"""

import argparse
import csv
import os

import numpy as np
from PIL import Image

from src.render_images import render

TEXTURES = ["stripes", "dots", "checker"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest/manifest.csv")
    ap.add_argument("--out", default="data/first_start")
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with open(a.manifest) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"][: a.n]

    pairs, tiles = [], []
    for r in rows:
        # Swap to a different texture; keep shape, size, position, color, rotation.
        new_tex = TEXTURES[(TEXTURES.index(r["bg_texture"]) + 1) % 3]
        img_a, mask_a = render(r)
        img_b, mask_b = render(r, bg_texture=new_tex)

        same_mask = np.array_equal(mask_a, mask_b)
        same_fg = np.array_equal(img_a[mask_a], img_b[mask_b])
        bg_changed = not np.array_equal(img_a[~mask_a], img_b[~mask_b])
        ok = same_mask and same_fg and bg_changed
        pairs.append(dict(source_id=r["image_id"], shape=r["shape"], label=r["label"],
                          orig_bg=r["bg_texture"], new_bg=new_tex,
                          mask_identical=same_mask, foreground_identical=same_fg,
                          background_changed=bg_changed, passed=ok))

        overlay = img_a.copy()
        overlay[mask_a] = (0.5 * overlay[mask_a] + [0, 127, 0]).astype(np.uint8)
        tiles.append(np.concatenate([img_a, img_b, overlay], axis=1))

    with open(os.path.join(a.out, "pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
        w.writeheader()
        w.writerows(pairs)

    grid = np.concatenate(tiles, axis=0)
    Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3),
                                 Image.NEAREST).save(os.path.join(a.out, "pairs_grid.png"))

    n_ok = sum(p["passed"] for p in pairs)
    print(f"{n_ok}/{len(pairs)} pairs passed (columns in grid: original | swapped | mask overlay)")
    assert n_ok == len(pairs), "Some pairs failed — see pairs.csv"


if __name__ == "__main__":
    main()
