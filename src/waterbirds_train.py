"""
Train a Waterbirds classifier (landbird vs waterbird) from an ImageNet-pretrained ResNet.

  biased  - the standard Waterbirds training set (95% of birds on their "matching" background)
  control - the same birds re-pasted onto random backgrounds (background carries no label
            information); built by waterbirds_data.build_control_trainset

The model takes images in [0, 1]; ImageNet normalisation happens inside the model, so attribution
baselines (black / gray / blur) are defined on the same scale as the synthetic experiments.

Usage (from the repo root):
    python -m src.waterbirds_train --model biased  --root /content/wb --out /content/drive/.../models
    python -m src.waterbirds_train --model control --root /content/wb --control-csv ctrl.csv --out ...
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.waterbirds_data import SIZE, load_metadata, prepare

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Normalized(nn.Module):
    """ImageNet normalisation inside the model, so inputs are plain [0, 1] images."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", MEAN.clone())
        self.register_buffer("std", STD.clone())

    @property
    def gradcam_layer(self):
        return self.net.layer4  # last convolutional stage: 7x7 feature map at 224x224

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def build_model(arch="resnet50", pretrained=True):
    if arch == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
    elif arch == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    else:
        raise ValueError(arch)
    net.fc = nn.Linear(net.fc.in_features, 2)
    return Normalized(net)


class WBDataset(Dataset):
    """Images resized to 224x224 first (same as evaluation), then light augmentation if train."""

    def __init__(self, paths, labels, train):
        self.paths, self.labels = list(paths), list(labels)
        aug = [transforms.RandomResizedCrop(SIZE, scale=(0.7, 1.0)),
               transforms.RandomHorizontalFlip()] if train else []
        self.tf = transforms.Compose([transforms.Resize((SIZE, SIZE))] + aug + [transforms.ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for x, _ in loader:
        out.append(F.softmax(model(x.to(device)), dim=1).cpu())
    return torch.cat(out)


def group_report(df, probs):
    """Accuracy per (label, place) group, mean accuracy and worst-group accuracy."""
    pred = probs.argmax(1).numpy()
    d = df.assign(correct=(pred == df["y"].values))
    per = d.groupby("group")["correct"].mean().round(4).to_dict()
    return {"accuracy": round(float(d["correct"].mean()), 4),
            "worst_group_accuracy": round(min(per.values()), 4), "group_accuracy": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["biased", "control"], required=True)
    ap.add_argument("--root", required=True, help="folder for Waterbirds + CUB segmentations")
    ap.add_argument("--control-csv", help="manifest from build_control_trainset (control only)")
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wb_dir, seg_dir = prepare(a.root)
    meta = load_metadata(wb_dir, seg_dir)

    if a.model == "biased":
        tr = meta[meta["split_name"] == "train"][["img_path", "y", "place"]]
    else:
        assert a.control_csv, "--control-csv is required for the control model"
        tr = pd.read_csv(a.control_csv)[["img_path", "y", "place"]]
    p_match = float((tr["y"] == tr["place"]).mean())
    print(f"model={a.model} arch={a.arch} n_train={len(tr)} label/background match={p_match:.3f}")

    g = torch.Generator().manual_seed(a.seed)
    train_dl = DataLoader(WBDataset(tr["img_path"], tr["y"], True), batch_size=a.bs, shuffle=True,
                          num_workers=a.workers, generator=g, drop_last=True,
                          worker_init_fn=lambda w: np.random.seed(a.seed * 100 + w))
    evals = {}
    for split in ("val", "test"):
        d = meta[meta["split_name"] == split].reset_index(drop=True)
        evals[split] = (d, DataLoader(WBDataset(d["img_path"], d["y"], False), batch_size=128,
                                      num_workers=a.workers))

    model = build_model(a.arch).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(train_dl))
    use_amp = device.type == "cuda" and not a.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history, t_start = [], time.time()
    for ep in range(a.epochs):
        model.train()
        t0, seen, correct, loss_sum = time.time(), 0, 0, 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        rep = group_report(evals["val"][0], predict(model, evals["val"][1], device))
        history.append({"epoch": ep + 1, "loss": round(loss_sum / seen, 4),
                        "train_acc": round(correct / seen, 4), "sec": round(time.time() - t0, 1),
                        "val_acc": rep["accuracy"], "val_worst_group": rep["worst_group_accuracy"]})
        print(history[-1])

    # Final model = last epoch (no early stopping, so no group labels are used for selection).
    results = {"model": a.model, "arch": a.arch, "seed": a.seed, "epochs": a.epochs,
               "n_train": len(tr), "train_label_background_match": round(p_match, 4),
               "lr": a.lr, "wd": a.wd, "batch_size": a.bs, "amp": use_amp,
               "train_minutes": round((time.time() - t_start) / 60, 2), "history": history,
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)
               if device.type == "cuda" else None, "torch": torch.__version__}
    for split, (d, dl) in evals.items():
        results[split] = group_report(d, predict(model, dl, device))
        print(split, results[split])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"wb_{a.model}_{a.arch}_seed{a.seed}"
    torch.save(model.state_dict(), out / f"{tag}.pt")
    (out / f"{tag}.json").write_text(json.dumps(results, indent=2))
    print(f"saved {out / tag}.pt and .json")


if __name__ == "__main__":
    main()
