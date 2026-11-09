
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.train_pilot import SmallCNN
from src.attribution_methods import (
    attribution_map,
    foreground_mass,
    chance_adjusted_localization,
)


def index_files(directory):
    """Index images by filename stem, checking for duplicate IDs."""
    paths = {}
    for p in Path(directory).rglob("*.png"):
        if p.stem in paths:
            raise ValueError(f"Duplicate image ID: {p.stem}")
        paths[p.stem] = p
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--audit-csv", required=True)
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--masks", default="data/masks")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    state = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model = SmallCNN().to(device)
    model.load_state_dict(state)
    model.eval()

    audit = pd.read_csv(args.audit_csv)
    assert "image_id" in audit.columns, audit.columns.tolist()
    assert audit["image_id"].is_unique, "Duplicate audit image IDs"

    if args.limit is not None:
        audit = audit.head(args.limit)

    images = index_files(args.images)
    masks = index_files(args.masks)

    records = []

    for i, image_id in enumerate(audit["image_id"]):
        if image_id not in images or image_id not in masks:
            raise FileNotFoundError(
                f"Missing image or mask for {image_id}"
            )

        rgb = np.asarray(
            Image.open(images[image_id]).convert("RGB"),
            dtype=np.float32,
        ) / 255.0

        mask = np.asarray(
            Image.open(masks[image_id]).convert("L")
        ) > 0

        x = (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device)
        )

        with torch.no_grad():
            probs = model(x).softmax(dim=1)
            target = int(probs.argmax(dim=1).item())
            confidence = float(probs[0, target].item())

        record = {
            "image_id": image_id,
            "prediction": target,
            "confidence": confidence,
            "foreground_area_fraction": float(mask.mean()),
        }

        for method, prefix in [
            ("ig", "ig"),
            ("saliency", "saliency"),
        ]:
            attribution = attribution_map(
                model, x, target, method=method
            )

            mass = foreground_mass(attribution, mask)
            adjusted = chance_adjusted_localization(mass, mask)

            record[f"{prefix}_foreground_mass"] = mass
            record[f"{prefix}_localization_adj"] = adjusted

        records.append(record)

        if (i + 1) % 100 == 0:
            print(
                f"Processed {i + 1}/{len(audit)}",
                flush=True,
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    results = pd.DataFrame(records)
    results.to_csv(out, index=False)

    print(f"Saved {len(results)} rows to {out}")


if __name__ == "__main__":
    main()
