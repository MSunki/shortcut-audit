"""
Intervention-based shortcut criterion: the ground truth the auditor is scored against.

For every correctly classified image, re-render it with each *other* background texture at
each texture phase EXCEPT the image's own (2 textures x 7 phases = 14 swaps). Shape, size,
position, colour and rotation stay pixel-identical, so only the background changes.

A correct prediction is labelled SHORTCUT-RELIANT if
    any swap changes the predicted class, OR
    the largest drop in true-class probability exceeds --threshold (declared: 0.5).

The auditor's background-sensitivity feature uses the 2 other textures at the image's OWN
phase. Excluding that phase here makes the two swap sets disjoint, so the auditor is never
scored against the very swaps it measured (a flip it sees does not label the image by itself).

Usage:
    python -m src.shortcut_criterion --checkpoint .../biased_seed0.pt \
        --ids .../dev_audit_scores.csv --out .../biased_seed0_criterion.csv

Output: one row per image in --ids with
    image_id, true_label, predicted_label, correct, mask_area,
    n_swaps, n_flips, any_flip, max_drop, mean_drop, shortcut_reliant
plus a <out>.meta.json with settings, timing and peak GPU memory.
"""

import argparse
import csv
import json
import time

import numpy as np

from src.render_images import render

TEXTURES = ["stripes", "dots", "checker"]
PHASES = list(range(8))
COLUMNS = ["image_id", "true_label", "predicted_label", "correct", "mask_area",
           "n_swaps", "n_flips", "any_flip", "max_drop", "mean_drop", "shortcut_reliant"]


def read_ids(path):
    with open(path) as f:
        return [r["image_id"] for r in csv.DictReader(f)]


def swap_images(row):
    """All object-preserving background swaps for one manifest row."""
    out = []
    own_phase = int(row["texture_phase"])
    for tex in TEXTURES:
        if tex == row["bg_texture"]:
            continue
        for ph in PHASES:
            if ph == own_phase:  # reserved for the auditor's own swaps
                continue
            img, _ = render(row, bg_texture=tex, texture_phase=ph)
            out.append(img)
    return out


def criterion_for_rows(predict_fn, rows, threshold, chunk=100):
    """predict_fn: uint8 array (N,64,64,3) -> class probabilities (N,3) as numpy.
    Kept separate from PyTorch so the logic can be tested with a fake model."""
    results = []
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        originals, areas = [], []
        for r in part:
            img, mask = render(r)
            originals.append(img)
            areas.append(float(mask.mean()))
        p0 = predict_fn(np.stack(originals))
        for r, p, area in zip(part, p0, areas):
            y = int(r["label"])
            pred = int(np.argmax(p))
            rec = {"image_id": r["image_id"], "true_label": y, "predicted_label": pred,
                   "correct": int(pred == y), "mask_area": round(area, 6)}
            if pred != y:  # criterion is defined for correct predictions only
                rec.update({k: "" for k in COLUMNS[5:]})
            else:
                ps = predict_fn(np.stack(swap_images(r)))
                drops = p[y] - ps[:, y]
                flips = int((ps.argmax(1) != y).sum())
                rec.update({"n_swaps": len(ps), "n_flips": flips, "any_flip": int(flips > 0),
                            "max_drop": round(float(drops.max()), 6),
                            "mean_drop": round(float(drops.mean()), 6),
                            "shortcut_reliant": int(flips > 0 or drops.max() > threshold)})
            results.append(rec)
    return results


def main():
    import torch
    import torch.nn.functional as F
    from src.train_pilot import SmallCNN, load_rows

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest/manifest.csv")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--ids", required=True, help="CSV with an image_id column (e.g. the auditor output)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN(width=a.width).to(device)
    model.load_state_dict(torch.load(a.checkpoint, map_location=device))
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def predict_fn(batch_uint8):
        x = torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).float().div(255.0).to(device)
        return F.softmax(model(x), dim=1).cpu().numpy()

    manifest = {r["image_id"]: r for r in load_rows(a.manifest)}
    rows = [manifest[i] for i in read_ids(a.ids)]

    t0 = time.time()
    results = criterion_for_rows(predict_fn, rows, a.threshold)
    sec = time.time() - t0

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(results)

    correct = [r for r in results if r["correct"]]
    meta = {"checkpoint": a.checkpoint, "n_images": len(results), "n_correct": len(correct),
            "n_shortcut_reliant": sum(r["shortcut_reliant"] for r in correct),
            "threshold": a.threshold, "textures": TEXTURES, "phases": PHASES,
            "swaps_per_image": 2 * (len(PHASES) - 1),
            "excluded": "the image's own texture phase (used by the auditor)", "seconds": round(sec, 2),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if device.type == "cuda" else None}
    with open(a.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
