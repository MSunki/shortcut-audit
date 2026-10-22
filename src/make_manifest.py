"""
Build and freeze the split manifest for the shape/background-shortcut project.

Run once, before any training:
    python make_manifest.py --out data/manifest

Outputs:
    manifest.csv           one row per image, with every generation parameter
    manifest_summary.json  config, seed ranges, class balance, actual correlations,
                           and a SHA-256 of manifest.csv (so you can prove it never changed)

The image generator later reads manifest.csv and renders each row deterministically.
"""

import argparse
import csv
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

# --------------------------------------------------------------------------
# 1. Configuration: decide everything here, before generating anything.
# --------------------------------------------------------------------------
IMG_SIZE = 64
SHAPES = ["circle", "square", "triangle"]
TEXTURES = ["stripes", "dots", "checker"]

# The shortcut: each shape has one "matching" background texture.
MATCH = {"circle": "stripes", "square": "dots", "triangle": "checker"}

SIZE_RANGE = (10, 22)  # shape "radius" in pixels (half-width for squares/triangles)

# Each split/environment: number of images, P(background matches shape), seed start.
# Seed ranges are disjoint by construction and checked below.
SPLITS = [
    # split,  env,        n,      p_match, seed_start
    ("train", "biased",   10_000, 0.90,    100_000),
    ("dev",   "weak",      2_000, 0.60,    200_000),
    ("test",  "aligned",   1_000, 0.90,    300_000),
    ("test",  "reversed",  1_000, 0.00,    310_000),
]

# Separate seed for *assigning* labels/backgrounds, so that the assignment does
# not reuse any per-image generation seed.
ASSIGNMENT_SEED = 12345


# --------------------------------------------------------------------------
# 2. Per-image parameters, drawn from that image's own seed.
# --------------------------------------------------------------------------
def sample_image_params(seed):
    rng = random.Random(seed)
    size = rng.randint(*SIZE_RANGE)
    margin = size + 2                      # keep the whole shape inside the image
    cx = rng.randint(margin, IMG_SIZE - 1 - margin)
    cy = rng.randint(margin, IMG_SIZE - 1 - margin)
    # Foreground color: saturated random RGB. Backgrounds should be rendered in
    # grayscale so color carries no label information.
    fg = [rng.randint(60, 255) for _ in range(3)]
    fg[rng.randrange(3)] = rng.randint(0, 60)  # force some saturation
    fg_hex = "#{:02x}{:02x}{:02x}".format(*fg)
    rotation = rng.uniform(0, 360)        # irrelevant for circles; varies squares/triangles
    texture_phase = rng.randint(0, 7)      # shifts stripes/dots so backgrounds vary
    return dict(size=size, cx=cx, cy=cy, fg_color=fg_hex,
                rotation=round(rotation, 2), texture_phase=texture_phase)


# --------------------------------------------------------------------------
# 3. Label + background assignment with exact class balance and exact p_match.
# --------------------------------------------------------------------------
def assign_labels_and_backgrounds(n, p_match, rng):
    # 10,000 isn't divisible by 3, so spread the remainder over the first classes
    # (e.g. 3334/3333/3333). Record the result in the summary.
    rows = []
    for c, shape in enumerate(SHAPES):
        per_class = n // len(SHAPES) + (1 if c < n % len(SHAPES) else 0)
        n_match = round(p_match * per_class)
        for i in range(per_class):
            if i < n_match:
                bg = MATCH[shape]
            else:
                bg = rng.choice([t for t in TEXTURES if t != MATCH[shape]])
            rows.append((shape, bg))
    rng.shuffle(rows)
    return rows


def build(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    assign_rng = random.Random(ASSIGNMENT_SEED)

    # Check seed ranges are disjoint before doing anything else.
    ranges = [(s, e, start, start + n - 1) for s, e, n, _, start in SPLITS]
    for i, a in enumerate(ranges):
        for b in ranges[i + 1:]:
            assert a[3] < b[2] or b[3] < a[2], f"Seed overlap: {a} vs {b}"

    rows = []
    prefix = {"train": "tr", "dev": "dv", "test": "te"}
    counters = defaultdict(int)
    for split, env, n, p_match, seed_start in SPLITS:
        labels = assign_labels_and_backgrounds(n, p_match, assign_rng)
        for k, (shape, bg) in enumerate(labels):
            seed = seed_start + k
            counters[split] += 1
            image_id = f"{prefix[split]}_{counters[split]:05d}"
            params = sample_image_params(seed)
            rows.append(dict(
                image_id=image_id, split=split, env=env, seed=seed,
                shape=shape, label=SHAPES.index(shape),
                bg_texture=bg, bg_matches_shape=int(bg == MATCH[shape]),
                **params,
                image_path=f"images/{image_id}.png",
                mask_path=f"masks/{image_id}.png",
            ))

    # Write the manifest.
    csv_path = os.path.join(out_dir, "manifest.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # ----------------------------------------------------------------------
    # 4. Verify and summarize from the file itself, not from the config.
    # ----------------------------------------------------------------------
    with open(csv_path) as f:
        loaded = list(csv.DictReader(f))

    seeds = [int(r["seed"]) for r in loaded]
    ids = [r["image_id"] for r in loaded]
    assert len(set(seeds)) == len(seeds), "Duplicate seeds"
    assert len(set(ids)) == len(ids), "Duplicate image ids"

    summary = {"config": {
        "img_size": IMG_SIZE, "shapes": SHAPES, "textures": TEXTURES,
        "match": MATCH, "size_range": SIZE_RANGE,
        "assignment_seed": ASSIGNMENT_SEED,
        "splits": [dict(split=s, env=e, n=n, p_match=p, seed_start=st)
                   for s, e, n, p, st in SPLITS]},
        "groups": {}}
    groups = defaultdict(list)
    for r in loaded:
        groups[f'{r["split"]}/{r["env"]}'].append(r)
    for name, g in groups.items():
        s = [int(r["seed"]) for r in g]
        summary["groups"][name] = {
            "n": len(g),
            "seed_min": min(s), "seed_max": max(s),
            "class_counts": dict(Counter(r["shape"] for r in g)),
            "actual_p_match": round(
                sum(int(r["bg_matches_shape"]) for r in g) / len(g), 4),
            "texture_counts": dict(Counter(r["bg_texture"] for r in g)),
        }

    with open(csv_path, "rb") as f:
        summary["manifest_sha256"] = hashlib.sha256(f.read()).hexdigest()

    with open(os.path.join(out_dir, "manifest_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {len(loaded)} rows to {csv_path}")
    for name, g in summary["groups"].items():
        print(f"  {name:14s} n={g['n']:5d}  seeds {g['seed_min']}-{g['seed_max']}  "
              f"p_match={g['actual_p_match']:.3f}  classes={g['class_counts']}")
    print(f"  sha256={summary['manifest_sha256'][:16]}...")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/manifest")
    build(ap.parse_args().out)
