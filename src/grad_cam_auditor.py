import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.train_pilot import SmallCNN, build_tensor
from src.render_images import render

TEXTURES = ("stripes", "dots", "checker")


def gradcam_batch(model, xb, classes):
    activations = []
    handle = model.last_conv.register_forward_hook(
        lambda module, inputs, output: activations.append(output)
    )
    try:
        logits = model(xb)
        selected = logits.gather(1, classes[:, None]).sum()
        grads = torch.autograd.grad(selected, activations[0])[0]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        heat = torch.relu((weights * activations[0]).sum(dim=1, keepdim=True))
        heat = F.interpolate(heat, size=xb.shape[-2:], mode="bilinear", align_corners=False)
        return heat[:, 0].detach(), logits.detach()
    finally:
        handle.remove()


@torch.no_grad()
def predict_probs(model, tensor, device, batch_size=128):
    model.eval()
    return torch.cat([
        F.softmax(model(tensor[j:j+batch_size].to(device)), dim=1).cpu()
        for j in range(0, len(tensor), batch_size)
    ])


def audit_dev(model, rows, device, batch_size=64):
    model.eval()
    records, examples = [], []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start+batch_size]
        x, y, masks = build_tensor(batch_rows)
        probs = predict_probs(model, x, device)
        pred = probs.argmax(dim=1)
        confidence = probs.gather(1, pred[:, None]).squeeze(1)

        maps, _ = gradcam_batch(model, x.to(device), pred.to(device))
        maps = maps.cpu()
        mask_float = masks.float()
        cam_sum = maps.flatten(1).sum(dim=1)
        localization = (maps * mask_float).flatten(1).sum(dim=1) / cam_sum.clamp_min(1e-12)
        zero_cam = cam_sum <= 1e-12
        localization[zero_cam] = float("nan")  

        alternative_textures = []
        for r in batch_rows:
            alternatives = [t for t in TEXTURES if t != r["bg_texture"]]
            alternative_textures.extend(alternatives)
        swapped_rows = [r for r in batch_rows for _ in range(2)]
        swapped_x, _, _ = build_tensor(swapped_rows, textures=alternative_textures)
        swapped_probs = predict_probs(model, swapped_x, device).reshape(len(batch_rows), 2, 3)
        cls = pred[:, None, None].expand(-1, 2, 1)
        swapped_class_p = swapped_probs.gather(2, cls).squeeze(2)
        original_class_p = confidence[:, None]
        sensitivity = (original_class_p - swapped_class_p).clamp(min=0).mean(dim=1)
        flip_rate = (swapped_probs.argmax(2) != pred[:, None]).float().mean(dim=1)

        hybrid = 0.5 * (1.0 - localization) + 0.5 * sensitivity
        for k, r in enumerate(batch_rows):
            records.append({
                "image_id": r["image_id"], "split": r["split"], "env": r["env"],
                "true_label": int(y[k]), "predicted_label": int(pred[k]),
                "correct": bool(pred[k] == y[k]),
                "confidence": float(confidence[k]),
                "confidence_risk": float(1.0 - confidence[k]),
                "foreground_mass": float(localization[k]),
                "attribution_risk": float(1.0 - localization[k]),
                "background_sensitivity": float(sensitivity[k]),
                "swap_flip_fraction": float(flip_rate[k]),
                "hybrid_risk": float(hybrid[k]),
                "zero_gradcam": bool(zero_cam[k]),
            })
            if len(examples) < 8:
                examples.append((r["image_id"], x[k].permute(1, 2, 0).numpy(),
                                 masks[k].numpy(), maps[k].numpy()))
    return pd.DataFrame(records), examples


def save_examples(examples, out_dir):
    example_dir = out_dir / "examples"
    example_dir.mkdir(parents=True, exist_ok=True)
    for image_id, rgb, mask, cam in examples:
        Image.fromarray((rgb * 255).clip(0, 255).astype(np.uint8)).save(example_dir / f"{image_id}_image.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(example_dir / f"{image_id}_mask.png")
        if cam.max() > 0:
            cam = cam / cam.max()
        Image.fromarray((cam * 255).astype(np.uint8)).save(example_dir / f"{image_id}_gradcam.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifest/manifest.csv")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--out", default="results/week2/biased_seed0")
    a = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN(width=a.width).to(device)
    model.load_state_dict(torch.load(a.checkpoint, map_location=device, weights_only=True))
    model.eval()

    with open(a.manifest, newline="") as f:
        if a.split == "dev":
            rows = [r for r in csv.DictReader(f) if r["split"] == "dev" and r["env"] == "weak"]
        else:
            rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    assert rows, f"No {a.split} examples in manifest"
    rows = rows[:a.limit]

    df, examples = audit_dev(model, rows, device)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{a.split}_audit_scores.csv", index=False)
    save_examples(examples, out_dir)
    summary = {
        "checkpoint": a.checkpoint,
        "device": str(device),
        "split": a.split,
        "n_images": len(df),
        "n_dev_images": len(df),
        "accuracy": float(df.correct.mean()),
        "dev_accuracy": float(df.correct.mean()),
        "mean_foreground_mass": float(df.foreground_mass.mean()),
        "mean_swap_flip_fraction": float(df.swap_flip_fraction.mean()),
        "n_zero_gradcam": int(df.zero_gradcam.sum()),
        "note": "Auditor features only; flagging thresholds are chosen elsewhere, on dev data.",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Saved", out_dir / f"{a.split}_audit_scores.csv")


if __name__ == "__main__":
    main()
