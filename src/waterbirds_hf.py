"""
Rebuild the official Waterbirds folder (waterbird_complete95_forest2water2/ with metadata.csv)
when the Stanford download is unavailable.

Sources:
  images + labels : Hugging Face copy of Waterbirds (salman53/waterbirds): same 11,788 composites,
                    same train/val/test splits, labels for bird type, background place and species,
                    but no file names
  file names/masks: CUB-200-2011 images and segmentations from Caltech

Each Waterbirds image is a CUB photo whose bird pixels were kept and whose background was replaced.
So for every Hugging Face image, the matching CUB photo is the one (same species, same size) whose
pixels inside its bird mask agree with the composite. The match gives the CUB file name, so the CUB
segmentation mask lines up with the bird exactly, as in the official release.

The result has the same layout as the official tarball, so waterbirds_data.prepare/load_metadata
and everything downstream work unchanged. Match quality is saved for the report.
"""

import io
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.waterbirds_data import SEG_URL, WB_DIRNAME, _download, _extract

HF_DATASET = "salman53/waterbirds"
CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
HF_SPLITS = {"train": 0, "validation": 1, "test": 2}


def _cub_tables(cub_dir):
    imgs = pd.read_csv(cub_dir / "images.txt", sep=" ", names=["img_id", "img_filename"])
    imgs["class_folder"] = imgs["img_filename"].str.split("/").str[0]
    return imgs


def _species_key(name):
    """'001.Black_footed_Albatross' and 'Black_footed_Albatross' -> 'black_footed_albatross'."""
    name = name.split(".", 1)[1] if name[:3].isdigit() and "." in name[:5] else name
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _eroded(mask, px=3):
    return cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=px).astype(bool)


def match_and_build(root, hf=None, log=print):
    """Build root/waterbird_complete95_forest2water2 from the Hugging Face copy + CUB.

    hf: optional already-loaded DatasetDict (used by tests); otherwise loaded from the Hub.
    Returns (wb_dir, match_report DataFrame).
    """
    root = Path(root)
    wb_dir = root / WB_DIRNAME
    if (wb_dir / "metadata.csv").exists():
        log("Waterbirds folder already built:", wb_dir)
        rep = wb_dir / "match_report.csv"
        return wb_dir, (pd.read_csv(rep) if rep.exists() else None)

    if not (root / "segmentations").exists():
        _extract(_download(SEG_URL, root / "segmentations.tgz"), root)
    cub_dir = root / "CUB_200_2011"
    if not (cub_dir / "images.txt").exists():
        _extract(_download(CUB_URL, root / "CUB_200_2011.tgz"), root)
    cub = _cub_tables(cub_dir)
    folder_of = {_species_key(f): f for f in cub["class_folder"].unique()}

    if hf is None:
        from datasets import load_dataset
        hf = load_dataset(HF_DATASET)
    from datasets import Image as HFImage

    names = hf["train"].features["bird"].names
    by_index = sorted(cub["class_folder"].unique())
    species_folder = {}
    for i, n in enumerate(names):
        species_folder[i] = folder_of.get(_species_key(n), by_index[i] if i < len(by_index) else None)
        if _species_key(n) not in folder_of:
            log(f"  species name '{n}' not found by name; using CUB class order -> {species_folder[i]}")

    # Pass 1: index every Hugging Face image by (species, size) without decoding pixels.
    raw = {s: hf[s].cast_column("image", HFImage(decode=False)) for s in HF_SPLITS}
    items = []
    for s in HF_SPLITS:
        d = raw[s]
        for i in range(len(d)):
            ex = d[i]
            w, h = Image.open(io.BytesIO(ex["image"]["bytes"])).size
            items.append({"hf_split": s, "hf_index": i, "species": int(ex["bird"]),
                          "y": int(ex["label"]), "place": int(ex["place"]), "w": w, "h": h})
    items = pd.DataFrame(items)
    log(f"Hugging Face copy: {len(items)} images "
        f"({', '.join(f'{s}={(items.hf_split == s).sum()}' for s in HF_SPLITS)})")

    cub["size"] = [Image.open(cub_dir / "images" / f).size for f in cub["img_filename"]]

    # Pass 2: per species, compare each composite with same-size CUB photos inside the bird mask.
    results = []
    for sp, group in items.groupby("species"):
        folder = species_folder[sp]
        cands = cub[cub["class_folder"] == folder]
        cache = {}

        def load(cid, fn):
            if cid not in cache:
                img = np.asarray(Image.open(cub_dir / "images" / fn).convert("RGB"), dtype=np.int16)
                m = np.asarray(Image.open(root / "segmentations" / fn.replace(".jpg", ".png")).convert("L")) > 127
                cache[cid] = (img, _eroded(m))
            return cache[cid]

        for _, it in group.iterrows():
            comp = np.asarray(Image.open(io.BytesIO(raw[it.hf_split][int(it.hf_index)]["image"]["bytes"]))
                              .convert("RGB"), dtype=np.int16)
            same = cands[cands["size"] == (it.w, it.h)]
            scores = []
            for _, c in same.iterrows():
                img, m = load(c.img_id, c.img_filename)
                if m.sum() == 0 or img.shape != comp.shape:
                    continue
                scores.append((float(np.abs(comp[m] - img[m]).mean()), int(c.img_id), c.img_filename))
            scores.sort()
            best = scores[0] if scores else (np.nan, None, None)
            second = scores[1][0] if len(scores) > 1 else np.nan
            results.append({**it.to_dict(), "img_id": best[1], "img_filename": best[2],
                            "match_score": best[0], "second_best": second,
                            "n_candidates": len(scores)})
        log(f"  species {sp + 1}/{len(names)} matched ({len(group)} images)")

    rep = pd.DataFrame(results)
    rep["matched"] = rep["img_id"].notna()
    dup = rep[rep["matched"]].duplicated("img_id", keep=False)
    rep.loc[rep[rep["matched"]][dup].index, "matched"] = False  # never map two images to one CUB photo
    log(f"matched {rep['matched'].sum()}/{len(rep)} images; median score "
        f"{rep['match_score'].median():.2f} (mean |pixel difference| inside the bird, 0-255)")

    # Write the official layout: images under their CUB file names + metadata.csv
    wb_dir.mkdir(parents=True, exist_ok=True)
    ok = rep[rep["matched"]]
    for _, r in ok.iterrows():
        out = wb_dir / r.img_filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw[r.hf_split][int(r.hf_index)]["image"]["bytes"])  # original bytes, no re-encoding
    meta = pd.DataFrame({"img_id": ok["img_id"].astype(int), "img_filename": ok["img_filename"],
                         "y": ok["y"], "split": ok["hf_split"].map(HF_SPLITS), "place": ok["place"],
                         "place_filename": ""}).sort_values("img_id")
    meta.to_csv(wb_dir / "metadata.csv", index=False)
    rep.to_csv(wb_dir / "match_report.csv", index=False)
    log(f"wrote {len(meta)} images and metadata.csv to {wb_dir}")
    return wb_dir, rep
