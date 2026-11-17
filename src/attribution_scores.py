import argparse
import csv
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, Saliency

from src.attribution_methods import make_baseline
from src.grad_cam_auditor import gradcam_batch
from src.train_pilot import SmallCNN, build_tensor, load_rows


def dilate(masks, px):
    if px == 0:
        return masks
    k = 2 * px + 1
    return F.max_pool2d(masks[:, None].float(), kernel_size=k, stride=1, padding=px)[:, 0] > 0


def mass(maps, masks):
    total = maps.flatten(1).sum(1)
    out = (maps * masks).flatten(1).sum(1) / total.clamp_min(1e-12)
    out[total <= 1e-12] = float("nan")
    return out.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest/manifest.csv")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--baselines", default="black,gray,blur")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--dilate", default="0,1,2")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN(width=a.width).to(device)
    model.load_state_dict(torch.load(a.checkpoint, map_location=device, weights_only=True))
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    manifest = {r["image_id"]: r for r in load_rows(a.manifest)}
    with open(a.ids) as f:
        ids = [r["image_id"] for r in csv.DictReader(f)]
    x_all, _, m_all = build_tensor([manifest[i] for i in ids])
    baselines = [b.strip() for b in a.baselines.split(",") if b.strip()]
    widths = [int(d) for d in a.dilate.split(",")]
    ig, sal = IntegratedGradients(model), Saliency(model)

    cols = {"image_id": ids}
    t0 = time.time()
    for start in range(0, len(ids), a.bs):
        x = x_all[start:start + a.bs].to(device)
        masks = m_all[start:start + a.bs].to(device)
        with torch.no_grad():
            pred = model(x).argmax(1)
        grown = {d: dilate(masks, d).float() for d in widths}
        maps = {"gradcam": gradcam_batch(model, x, pred)[0]}
        for b in baselines:
            base = make_baseline(x, b)
            att, delta = ig.attribute(x, baselines=base, target=pred, n_steps=a.steps,
                                      internal_batch_size=a.bs, return_convergence_delta=True)
            maps[f"ig_{b}"] = att.detach().abs().sum(1)
            with torch.no_grad():
                gap = (model(x) - model(base)).gather(1, pred[:, None])[:, 0].abs().clamp_min(1e-8)
            cols.setdefault(f"ig_{b}_reldelta", []).extend((delta.detach().abs() / gap).cpu().numpy().tolist())
        maps["saliency"] = sal.attribute(x, target=pred, abs=True).detach().abs().sum(1)
        cols.setdefault("attr_predicted_label", []).extend(pred.cpu().numpy().tolist())
        for d, gm in grown.items():
            cols.setdefault(f"mask_area_d{d}", []).extend(gm.flatten(1).mean(1).cpu().numpy().tolist())
            for name, mp in maps.items():
                cols.setdefault(f"{name}_mass_d{d}", []).extend(mass(mp, gm).tolist())

    df = pd.DataFrame(cols)
    df.to_csv(a.out, index=False)
    meta = {"checkpoint": a.checkpoint, "n": len(df), "baselines": baselines, "steps": a.steps,
            "dilate": widths, "seconds": round(time.time() - t0, 1),
            "ig_reldelta_median": {b: round(float(df[f"ig_{b}_reldelta"].median()), 4) for b in baselines},
            "ig_reldelta_p95": {b: round(float(df[f"ig_{b}_reldelta"].quantile(0.95)), 4) for b in baselines},
            "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if device.type == "cuda" else None}
    with open(a.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
