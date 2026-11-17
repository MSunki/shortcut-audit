import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.render_images import render

TEXTURES = ["stripes", "dots", "checker"]
CONTROL_SALT = 7_777_777  
STRENGTH_SALT = 9_999_991  
MATCH = {"circle": "stripes", "square": "dots", "triangle": "checker"}


def load_rows(manifest):
    with open(manifest) as f:
        return list(csv.DictReader(f))


def control_texture(row):
    return random.Random(int(row["seed"]) + CONTROL_SALT).choice(TEXTURES)


def strength_textures(rows, p_match):
    rng = random.Random(STRENGTH_SALT)
    tex = [None] * len(rows)
    for shape in sorted({r["shape"] for r in rows}):
        idx = sorted((i for i, r in enumerate(rows) if r["shape"] == shape), key=lambda i: int(rows[i]["seed"]))
        rng.shuffle(idx)
        k = round(p_match * len(idx))
        for j, i in enumerate(idx):
            tex[i] = MATCH[shape] if j < k else rng.choice([t for t in TEXTURES if t != MATCH[shape]])
    return tex


def build_tensor(rows, textures=None):
    imgs, masks = [], []
    for i, r in enumerate(rows):
        img, m = render(r, bg_texture=None if textures is None else textures[i])
        imgs.append(img)
        masks.append(m)
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255.0
    y = torch.tensor([int(r["label"]) for r in rows])
    return x, y, torch.from_numpy(np.stack(masks))


class SmallCNN(nn.Module):

    def __init__(self, n_classes=3, width=32):
        super().__init__()
        w = width

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        self.b1 = block(3, w)          
        self.b2 = block(w, 2 * w)      
        self.b3 = block(2 * w, 4 * w)  
        self.last_conv = nn.Conv2d(4 * w, 4 * w, 3, padding=1) 
        self.bn4 = nn.BatchNorm2d(4 * w)
        self.fc = nn.Linear(4 * w, n_classes)

    def forward(self, x):
        x = F.max_pool2d(self.b1(x), 2)
        x = F.max_pool2d(self.b2(x), 2)
        x = F.max_pool2d(self.b3(x), 2)
        x = F.relu(self.bn4(self.last_conv(x)))
        return self.fc(x.mean(dim=(2, 3)))


@torch.no_grad()
def predict(model, x, device, bs=512):
    model.eval()
    probs = []
    for i in range(0, len(x), bs):
        probs.append(F.softmax(model(x[i:i + bs].to(device)), dim=1).cpu())
    return torch.cat(probs)


def train(model, x, y, device, epochs, bs, lr, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * ((len(x) + bs - 1) // bs))
    epoch_times = []
    for ep in range(epochs):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        perm = torch.randperm(len(x), generator=g)
        total, correct, loss_sum = 0, 0, 0.0
        for i in range(0, len(x), bs):
            idx = perm[i:i + bs]
            xb, yb = x[idx].to(device), y[idx].to(device)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(idx)
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_times.append(time.time() - t0)
        print(f"  epoch {ep + 1}/{epochs}  loss {loss_sum / total:.4f}  "
              f"train acc {correct / total:.4f}  ({epoch_times[-1]:.1f}s)")
    return epoch_times


def swap_sensitivity(model, rows, x, y, device):
    p = predict(model, x, device)
    correct = (p.argmax(1) == y).nonzero().flatten().tolist()
    flips, drops, n = 0, [], 0
    for tex in TEXTURES:
        sel = [i for i in correct if rows[i]["bg_texture"] != tex]
        if not sel:
            continue
        xs, _, _ = build_tensor([rows[i] for i in sel], textures=[tex] * len(sel))
        ps = predict(model, xs, device)
        ys = y[sel]
        flips += (ps.argmax(1) != ys).sum().item()
        drops += (p[sel, ys] - ps[torch.arange(len(sel)), ys]).tolist()
        n += len(sel)
    return {"n_swaps": n, "flip_rate": flips / max(n, 1),
            "mean_true_prob_drop": float(np.mean(drops)) if drops else 0.0,
            "n_correct_source": len(correct)}


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    rows = load_rows(args.manifest)
    groups = {}
    for r in rows:
        groups.setdefault(f'{r["split"]}/{r["env"]}', []).append(r)
    train_rows = groups["train/biased"][: args.n_train]

    t0 = time.time()
    if args.model == "control":
        tex = [control_texture(r) for r in train_rows]
    elif args.p_match is not None:
        tex = strength_textures(train_rows, args.p_match)
    else:
        tex = None
    xtr, ytr, _ = build_tensor(train_rows, tex)
    if tex is not None:
        p_match = np.mean([t == MATCH[r["shape"]] for t, r in zip(tex, train_rows)])
    else:
        p_match = np.mean([int(r["bg_matches_shape"]) for r in train_rows])
    print(f"model={args.model}  n_train={len(train_rows)}  "
          f"train background/shape match rate={p_match:.3f}  (render {time.time() - t0:.1f}s)")

    model = SmallCNN(width=args.width).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    epoch_times = train(model, xtr, ytr, device, args.epochs, args.bs, args.lr, args.seed)

    results = {"model": args.model, "seed": args.seed, "epochs": args.epochs,
               "n_train": len(train_rows), "train_p_match": float(p_match),
               "n_params": n_params, "device": str(device),
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "sec_per_epoch": float(np.mean(epoch_times)), "groups": {}}

    for name in ["dev/weak", "test/aligned", "test/reversed"]:
        g = groups[name]
        x, y, _ = build_tensor(g)
        t0 = time.time()
        p = predict(model, x, device)
        acc = (p.argmax(1) == y).float().mean().item()
        results["groups"][name] = {"n": len(g), "accuracy": acc,
                                   "eval_sec": time.time() - t0}
        print(f"  {name:14s} acc {acc:.4f}")

    ga = groups["test/aligned"]
    xa, ya, _ = build_tensor(ga)
    t0 = time.time()
    results["swap_test_aligned"] = swap_sensitivity(model, ga, xa, ya, device)
    results["swap_test_aligned"]["sec"] = time.time() - t0
    s = results["swap_test_aligned"]
    print(f"  background swap on correct test/aligned: flip rate {s['flip_rate']:.3f}, "
          f"mean true-class prob drop {s['mean_true_prob_drop']:.3f} ({s['n_swaps']} swaps)")

    os.makedirs(args.out, exist_ok=True)
    name = args.model if args.p_match is None else f"biased_p{round(args.p_match * 100):02d}"
    results["model"] = name
    tag = f"{name}_seed{args.seed}"
    torch.save(model.state_dict(), os.path.join(args.out, f"{tag}.pt"))
    with open(os.path.join(args.out, f"{tag}.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {args.out}/{tag}.pt and .json")


def summarize(out):
    res = []
    for fn in sorted(os.listdir(out)):
        if fn.endswith(".json") and not fn.startswith("summary"):
            with open(os.path.join(out, fn)) as f:
                res.append(json.load(f))
    if not res:
        print("no results yet")
        return
    lines = ["| model | seed | train match | dev acc | aligned acc | reversed acc | "
             "gap (aligned-reversed) | swap flip rate | swap prob drop | s/epoch |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        g = r["groups"]
        a, rv = g["test/aligned"]["accuracy"], g["test/reversed"]["accuracy"]
        s = r["swap_test_aligned"]
        lines.append(f'| {r["model"]} | {r["seed"]} | {r["train_p_match"]:.2f} | '
                     f'{g["dev/weak"]["accuracy"]:.3f} | {a:.3f} | {rv:.3f} | {a - rv:+.3f} | '
                     f'{s["flip_rate"]:.3f} | {s["mean_true_prob_drop"]:.3f} | '
                     f'{r["sec_per_epoch"]:.1f} |')

    spe = float(np.mean([r["sec_per_epoch"] for r in res]))
    epochs = max(r["epochs"] for r in res)
    plan = {"main models (biased + control) x 3 seeds": 6,
            "shortcut-strength ablation (e.g. 4 strengths x 3 seeds)": 12}
    n_runs = sum(plan.values())
    train_h = n_runs * epochs * spe / 3600
    lines += ["", f"GPU: {res[0].get('gpu') or res[0]['device']}",
              f"Mean seconds per epoch: {spe:.1f}  ({epochs} epochs per run)",
              "Planned training runs: " + "; ".join(f"{k}: {v}" for k, v in plan.items()),
              f"Estimated training time: {n_runs} runs x {epochs} epochs x {spe:.1f}s "
              f"= {train_h:.2f} GPU-hours (add Grad-CAM/auditor passes on top)"]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest/manifest.csv")
    ap.add_argument("--model", choices=["biased", "control"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_train", type=int, default=None, help="e.g. 5000 for the fallback")
    ap.add_argument("--p-match", type=float, default=None,
                    help="shortcut-strength ablation: training background/shape match rate "
                         "(biased model only, e.g. 0.6); default uses the manifest's 0.9")
    ap.add_argument("--out", default="results/pilot")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.out)
    else:
        assert a.model, "--model biased|control is required"
        assert a.p_match is None or a.model == "biased", "--p-match applies to the biased model only"
        run(a)
