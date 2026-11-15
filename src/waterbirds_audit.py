"""
Audit a trained Waterbirds model on a balanced subset of one split (val or test).

Per image, it records:
  prediction, confidence
  foreground_mass for Grad-CAM (layer4), Integrated Gradients (one or more baselines) and Saliency,
      measured inside the CUB bird mask, plus the mask's area (chance level)
  auditor swap features: 2 opposite-place backgrounds from the AUDITOR pool
      background_sensitivity = mean drop in predicted-class probability, swap_flip_fraction
  shortcut criterion (ground truth, correct predictions only): K opposite-place backgrounds from
      the CRITERION pool (disjoint from the auditor's); shortcut-reliant if any swap changes the
      prediction or the true-class probability drops by more than --threshold
  artifact check: swaps onto SAME-place criterion backgrounds. These keep the background type, so
      flips here come from pasting/inpainting artifacts or background details, not the shortcut.

Usage:
    python -m src.waterbirds_audit --root /content/wb --checkpoint .../wb_biased_resnet50_seed0.pt \
        --split val --n 600 --out .../wb_biased_seed0_val.csv
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, Saliency

from src.attribution_methods import make_baseline
from src.waterbirds_data import (balanced_subset, build_pools, load_image, load_mask, load_metadata,
                                 prepare, swaps)
from src.waterbirds_train import build_model


def to_tensor(imgs, device):
    return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255.0).to(device)


@torch.no_grad()
def probs_of(model, imgs, device, bs=64):
    out = []
    for i in range(0, len(imgs), bs):
        out.append(F.softmax(model(to_tensor(imgs[i:i + bs], device)), dim=1).cpu())
    return torch.cat(out).numpy()


def gradcam(model, x, target):
    """Grad-CAM on the last ResNet stage, upsampled to the input size. Returns (N, H, W) >= 0."""
    acts = []
    h = model.gradcam_layer.register_forward_hook(lambda m, i, o: acts.append(o))
    try:
        logits = model(x)
        grads = torch.autograd.grad(logits.gather(1, target[:, None]).sum(), acts[0])[0]
        cam = torch.relu((grads.mean(dim=(2, 3), keepdim=True) * acts[0]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return cam[:, 0].detach()
    finally:
        h.remove()


def mass_in_mask(maps, masks):
    """Share of (non-negative) attribution inside each mask; NaN if the map is all zero."""
    total = maps.flatten(1).sum(1)
    inside = (maps * masks).flatten(1).sum(1)
    out = inside / total.clamp_min(1e-12)
    out[total <= 1e-12] = float("nan")
    return out.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--n", type=int, default=600, help="balanced subset size (n/4 per group)")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--pool-seed", type=int, default=0)
    ap.add_argument("--k-criterion", type=int, default=8)
    ap.add_argument("--k-same", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--ig-baselines", default="black", help="comma list of black,gray,blur")
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(a.arch, pretrained=False).to(device)
    model.load_state_dict(torch.load(a.checkpoint, map_location=device, weights_only=True))
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    wb_dir, seg_dir = prepare(a.root)
    meta = load_metadata(wb_dir, seg_dir)
    rows = balanced_subset(meta, a.split, a.n, seed=a.subset_seed)
    t0 = time.time()
    # Control backgrounds are not needed here. The auditor and criterion pools are taken first from
    # the same seeded shuffle, so they are identical to the pools built in the notebook.
    pools = build_pools(meta, n_control=0, seed=a.pool_seed)
    t_pools = time.time() - t0
    ig = IntegratedGradients(model)
    sal = Saliency(model)
    baselines = [b.strip() for b in a.ig_baselines.split(",") if b.strip()]

    records, t0 = [], time.time()
    for start in range(0, len(rows), a.bs):
        part = rows.iloc[start:start + a.bs]
        imgs = [load_image(p) for p in part["img_path"]]
        masks = [load_mask(p) for p in part["mask_path"]]
        x = to_tensor(imgs, device)
        m = torch.from_numpy(np.stack(masks)).float().to(device)

        with torch.no_grad():
            p0 = F.softmax(model(x), dim=1)
        pred = p0.argmax(1)

        attr = {"foreground_mass": mass_in_mask(gradcam(model, x, pred), m)}
        for b in baselines:
            att = ig.attribute(x, baselines=make_baseline(x, b), target=pred, n_steps=a.ig_steps,
                               internal_batch_size=a.bs)
            attr[f"ig_{b}_mass"] = mass_in_mask(att.detach().abs().sum(1), m)
        att = sal.attribute(x, target=pred, abs=True)
        attr["saliency_mass"] = mass_in_mask(att.detach().abs().sum(1), m)

        p0, pred = p0.cpu().numpy(), pred.cpu().numpy()
        for k, (_, r) in enumerate(part.iterrows()):
            y, place, pk = int(r["y"]), int(r["place"]), int(pred[k])
            other = 1 - place
            rec = {"image_id": r["image_id"], "split": a.split, "y": y, "place": place,
                   "group": r["group"], "predicted_label": pk, "correct": pk == y,
                   "confidence": float(p0[k, pk]), "mask_area": float(masks[k].mean()),
                   **{name: float(v[k]) for name, v in attr.items()}}
            rec["zero_gradcam"] = bool(np.isnan(rec["foreground_mass"]))

            # auditor: 2 opposite-place swaps from the auditor pool
            pa = probs_of(model, swaps(imgs[k], masks[k], pools["auditor"], other, 2, r["image_id"]), device)
            rec["background_sensitivity"] = float(np.clip(p0[k, pk] - pa[:, pk], 0, None).mean())
            rec["swap_flip_fraction"] = float((pa.argmax(1) != pk).mean())

            if pk == y:
                pc = probs_of(model, swaps(imgs[k], masks[k], pools["criterion"], other,
                                           a.k_criterion, r["image_id"]), device)
                drops = p0[k, y] - pc[:, y]
                flips = int((pc.argmax(1) != y).sum())
                ps = probs_of(model, swaps(imgs[k], masks[k], pools["criterion"], place,
                                           a.k_same, r["image_id"]), device)
                rec.update({"n_crit_swaps": len(pc), "crit_flips": flips,
                            "max_drop": float(drops.max()),
                            "shortcut_reliant": int(flips > 0 or drops.max() > a.threshold),
                            "same_place_flip_fraction": float((ps.argmax(1) != y).mean()),
                            "same_place_max_drop": float((p0[k, y] - ps[:, y]).max())})
            records.append(rec)
        print(f"  {min(start + a.bs, len(rows))}/{len(rows)} images", flush=True)

    df = pd.DataFrame(records)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    c = df[df["correct"]]
    meta_out = {"checkpoint": a.checkpoint, "split": a.split, "n": len(df),
                "accuracy": round(float(df["correct"].mean()), 4),
                "n_correct": int(len(c)), "n_shortcut_reliant": int(c["shortcut_reliant"].sum()),
                "same_place_flip_rate": round(float(c["same_place_flip_fraction"].mean()), 4),
                "opposite_place_reliant_rate": round(float(c["shortcut_reliant"].mean()), 4),
                "k_criterion": a.k_criterion, "k_same": a.k_same, "threshold": a.threshold,
                "ig_baselines": baselines, "ig_steps": a.ig_steps,
                "donor_ids": pools["donor_ids"], "pool_seconds": round(t_pools, 1),
                "audit_seconds": round(time.time() - t0, 1),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)
                if device.type == "cuda" else None}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta_out, indent=2))
    print(json.dumps({k: v for k, v in meta_out.items() if k != "donor_ids"}, indent=2))


if __name__ == "__main__":
    main()
