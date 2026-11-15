"""
Waterbirds data: download, metadata, bird masks, background inpainting and background swaps.

Waterbirds (Sagawa et al., 2020) pastes CUB-200-2011 birds onto Places backgrounds. In the
training split, 95% of landbirds are on land and 95% of waterbirds on water; validation and test
are balanced. Each composite has the same size as its CUB image, so the CUB segmentation mask
marks the bird's pixels exactly: that mask is the intended evidence (like the shape masks).

Everything is processed at 224x224 (the model input size), so images, masks and swapped
backgrounds stay pixel-aligned.

Background swaps:
  1. a "donor" training image has its bird removed by inpainting the (dilated) bird mask;
  2. the evaluated bird is pasted onto the donor background using its own mask.
Bird pixels are copied unchanged, so only the background differs (checked in the notebook).
Donor backgrounds come from the TRAIN split only and are split into disjoint pools:
  auditor   - the 2 swaps the auditor measures
  criterion - the swaps that define the ground-truth label
  control   - backgrounds for the randomized-background control training set
"""

import os
import tarfile
import urllib.request
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

WB_URL = "https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz"
SEG_URL = "https://data.caltech.edu/records/w9d68-gec53/files/segmentations.tgz?download=1"
WB_DIRNAME = "waterbird_complete95_forest2water2"
SIZE = 224
SPLITS = {0: "train", 1: "val", 2: "test"}
LABELS = {0: "landbird", 1: "waterbird"}
PLACES = {0: "land", 1: "water"}


# ------------------------------------------------------------------ download
def _download(url, dest, attempts=3):
    """Stream a file to dest. Sends a browser-like User-Agent: some data portals (e.g. Caltech's)
    answer 403 Forbidden to Python's default client."""
    import shutil
    import time
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"already downloaded: {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/124.0 Safari/537.36",
        "Accept": "*/*"})
    for i in range(1, attempts + 1):
        try:
            print(f"downloading {url} (attempt {i})")
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            tmp.rename(dest)
            print(f"  saved {dest.name} ({dest.stat().st_size / 2**20:.0f} MB)")
            return dest
        except Exception as e:  # network hiccup or refusal: retry, then give up with a clear message
            print(f"  failed: {e}")
            if i == attempts:
                raise RuntimeError(f"Could not download {url}. Try opening it in a browser, upload the "
                                   f"file to Drive, and place it at {dest}.") from e
            time.sleep(5 * i)


def _extract(archive, out_dir):
    with tarfile.open(archive) as t:
        try:
            t.extractall(out_dir, filter="data")  # Python 3.12+: refuses unsafe paths
        except TypeError:
            t.extractall(out_dir)


def prepare(root):
    """Download and extract Waterbirds and the CUB segmentations. Returns (wb_dir, seg_dir)."""
    root = Path(root)
    wb_dir, seg_dir = root / WB_DIRNAME, root / "segmentations"
    if not (wb_dir / "metadata.csv").exists():
        _extract(_download(WB_URL, root / "waterbirds.tar.gz"), root)
    if not seg_dir.exists():
        _extract(_download(SEG_URL, root / "segmentations.tgz"), root)
    assert (wb_dir / "metadata.csv").exists(), f"metadata.csv not found in {wb_dir}"
    assert seg_dir.exists(), f"segmentations not found in {root}"
    return wb_dir, seg_dir


# ------------------------------------------------------------------ metadata
def load_metadata(wb_dir, seg_dir):
    """One row per image with labels, group, split and file paths."""
    wb_dir, seg_dir = Path(wb_dir), Path(seg_dir)
    df = pd.read_csv(wb_dir / "metadata.csv")
    need = {"img_id", "img_filename", "y", "split", "place"}
    missing = need - set(df.columns)
    assert not missing, f"metadata.csv is missing columns {missing}; found {list(df.columns)}"
    df["image_id"] = df["img_id"].map(lambda i: f"wb_{int(i):05d}")
    df["split_name"] = df["split"].map(SPLITS)
    df["group"] = df["y"].map(LABELS) + "_" + df["place"].map(PLACES)
    df["img_path"] = df["img_filename"].map(lambda f: str(wb_dir / f))
    df["mask_path"] = df["img_filename"].map(lambda f: str(seg_dir / f.replace(".jpg", ".png")))
    return df


def balanced_subset(df, split, n, seed=0):
    """n images from one split, equally many from each of the 4 groups (fixed seed)."""
    part = df[df["split_name"] == split]
    per = n // 4
    out = [g.sample(n=min(per, len(g)), random_state=seed) for _, g in part.groupby("group")]
    return pd.concat(out).sort_values("img_id").reset_index(drop=True)


# ------------------------------------------------------------------ images and masks
def load_image(path, size=SIZE):
    """RGB uint8 array, resized to size x size."""
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR))


def load_mask(path, size=SIZE):
    """Boolean bird mask, resized with nearest neighbour so it stays binary and aligned."""
    m = Image.open(path).convert("L").resize((size, size), Image.NEAREST)
    return np.asarray(m) > 127


def original_sizes_match(row):
    """True if the full-resolution image and mask have the same size (alignment check)."""
    return Image.open(row["img_path"]).size == Image.open(row["mask_path"]).size


def inpaint_background(img, mask, dilate=5, radius=5):
    """Remove the bird: inpaint a slightly dilated mask so no bird outline remains."""
    m = mask.astype(np.uint8) * 255
    if dilate:
        m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return cv2.inpaint(img, m, radius, cv2.INPAINT_TELEA)


def composite(bird_img, bird_mask, background):
    """Bird pixels from bird_img, everything else from background (all size x size)."""
    return np.where(bird_mask[..., None], bird_img, background)


# ------------------------------------------------------------------ background pools
def build_pools(df, n_auditor=10, n_criterion=20, n_control=300, seed=0, log=print):
    """Disjoint pools of inpainted TRAIN backgrounds, per place (0 land, 1 water).

    Returns {"auditor": {0: [...], 1: [...]}, "criterion": {...}, "control": {...},
             "donor_ids": {pool: [image_id, ...]}}.
    """
    rng = np.random.default_rng(seed)
    train = df[df["split_name"] == "train"]
    sizes = {"auditor": n_auditor, "criterion": n_criterion, "control": n_control}
    pools = {k: {0: [], 1: []} for k in sizes}
    pools["donor_ids"] = {k: [] for k in sizes}
    for place in (0, 1):
        rows = train[train["place"] == place]
        order = rng.permutation(len(rows))
        start = 0
        for name, n in sizes.items():
            chosen = rows.iloc[order[start:start + n]]
            start += n
            for _, r in chosen.iterrows():
                pools[name][place].append(inpaint_background(load_image(r["img_path"]),
                                                             load_mask(r["mask_path"])))
                pools["donor_ids"][name].append(r["image_id"])
        log(f"place={PLACES[place]}: inpainted {start} donor backgrounds")
    return pools


def pick_backgrounds(pool, place, k, key):
    """k backgrounds of the given place, chosen deterministically from the image key."""
    bgs = pool[place]
    # zlib.crc32 is stable across runs (Python's hash() of a string is randomised per process)
    rng = np.random.default_rng(zlib.crc32(str(key).encode()))
    idx = rng.choice(len(bgs), size=min(k, len(bgs)), replace=False)
    return [bgs[i] for i in idx]


def swaps(bird_img, bird_mask, pool, place, k, key):
    return [composite(bird_img, bird_mask, bg) for bg in pick_backgrounds(pool, place, k, key)]


# ------------------------------------------------------------------ control training set
def build_control_trainset(df, pools, out_dir, seed=0, log=print):
    """Re-paste every training bird onto a random control-pool background (land or water with
    probability 1/2, independent of the label). Saves JPEGs; returns a manifest DataFrame."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    train = df[df["split_name"] == "train"]
    rows = []
    for i, (_, r) in enumerate(train.iterrows()):
        place = int(rng.integers(0, 2))
        bg = pools["control"][place][int(rng.integers(0, len(pools["control"][place])))]
        img = composite(load_image(r["img_path"]), load_mask(r["mask_path"]), bg)
        path = out_dir / f"{r['image_id']}.jpg"
        Image.fromarray(img).save(path, quality=95)
        rows.append({"image_id": r["image_id"], "y": int(r["y"]), "place": place,
                     "img_path": str(path)})
        if (i + 1) % 1000 == 0:
            log(f"  control set: {i + 1}/{len(train)}")
    out = pd.DataFrame(rows)
    match = (out["y"] == out["place"]).mean()
    log(f"control training set: {len(out)} images, label/background match rate {match:.3f} "
        f"(biased training set: {(train['y'] == train['place']).mean():.3f})")
    return out
