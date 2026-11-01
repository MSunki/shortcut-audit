"""
Week 3: end-to-end auditor evaluation on development data.

Inputs (per model): the auditor's per-image CSV (src.grad_cam_auditor) and the
shortcut-criterion CSV (src.shortcut_criterion) for the same images.

Protocol
  * Only correctly classified images are audited.
  * Dev is split by image number: dev-A (dv_00001-dv_01000) is used to fit the hybrid's
    weights and choose every flagging threshold; dev-B (dv_01001-dv_02000) is used only to
    report the initial comparison. The test split is not touched.
  * Ground truth = shortcut_reliant from the criterion.

Scores (higher = more likely shortcut-reliant)
  confidence_only   1 - confidence                                  (baseline)
  attribution_only  1 - lift, lift = (mass - area) / (1 - area),    (baseline)
                    clipped to [0, 1]; all-zero Grad-CAM -> lift 0
  swap_only         background_sensitivity                          (baseline)
  hybrid_equal      0.5 attribution_only + 0.5 swap_only            (week-2 auditor, rescaled)
  hybrid_fitted     logistic regression on [attribution_only, swap_only], fit on dev-A
                                                                    (proposed auditor)
Ablations of the proposed auditor
  ablate_localization    logistic regression on [swap_only]        (dev-A fit)
  ablate_sensitivity     logistic regression on [attribution_only] (dev-A fit)
  ablate_rescaling       hybrid_fitted with the unscaled week-2 term 1 - foreground_mass

Metrics on dev-B: AP and AUROC (threshold-free), precision/recall/F1 at the dev-A threshold
with bootstrap 95% CIs, flag rate per model (the control should be ~0), and AP/AUROC within
the biased model only, which removes credit for merely telling the two models apart.

Usage:
    python -m src.audit_eval \
      --biased-audit  A.csv --biased-criterion  B.csv \
      --control-audit C.csv --control-criterion D.csv --out results/week3
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

SPLIT_AT = 1000
BOOTSTRAP = 1000
RNG_SEED = 0


def load(audit_csv, criterion_csv, model):
    a = pd.read_csv(audit_csv)
    c = pd.read_csv(criterion_csv)
    df = a.merge(c[["image_id", "correct", "predicted_label", "mask_area", "n_swaps",
                    "n_flips", "max_drop", "shortcut_reliant"]],
                 on="image_id", suffixes=("", "_crit"), validate="one_to_one")
    # The criterion re-runs the model; both must agree on every prediction.
    mismatch = (df["predicted_label"] != df["predicted_label_crit"]).sum()
    if mismatch:
        raise ValueError(f"{model}: auditor and criterion disagree on {mismatch} predictions "
                         "- different checkpoint or nondeterministic model?")
    df["model"] = model
    df["number"] = df["image_id"].str.split("_").str[1].astype(int)
    df["dev_part"] = np.where(df["number"] <= SPLIT_AT, "A", "B")
    return df


def add_scores(df):
    mass = df["foreground_mass"]
    area = df["mask_area"]
    lift = ((mass - area) / (1 - area)).clip(0, 1).fillna(0.0)  # NaN = all-zero Grad-CAM
    df["confidence_only"] = 1 - df["confidence"]
    df["attribution_only"] = 1 - lift
    df["attribution_unscaled"] = (1 - mass).fillna(1.0)
    df["swap_only"] = df["background_sensitivity"].clip(lower=0)
    df["hybrid_equal"] = 0.5 * df["attribution_only"] + 0.5 * df["swap_only"]
    return df


def fit_logistic(train, features):
    m = LogisticRegression(class_weight="balanced", C=1.0)
    m.fit(train[features].values, train["shortcut_reliant"].astype(int).values)
    return m


def best_threshold(y, s):
    """Threshold maximising F1 on the given (dev-A) data."""
    best_t, best_f1 = None, -1.0
    for t in np.unique(s):
        f1 = f1_score(y, (s >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def bootstrap_ci(y, s, t, rng):
    n = len(y)
    ap, f1 = [], []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        ap.append(average_precision_score(y[i], s[i]))
        f1.append(f1_score(y[i], (s[i] >= t).astype(int), zero_division=0))
    q = lambda v: (round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3))
    return q(ap), q(f1)


def main():
    ap = argparse.ArgumentParser()
    for m in ("biased", "control"):
        ap.add_argument(f"--{m}-audit", required=True)
        ap.add_argument(f"--{m}-criterion", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure", action="store_true", help="also save precision-recall curves")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    full = pd.concat([load(a.biased_audit, a.biased_criterion, "biased"),
                      load(a.control_audit, a.control_criterion, "control")], ignore_index=True)
    full = add_scores(full)
    df = full[full["correct"].astype(bool)].copy()
    df["shortcut_reliant"] = df["shortcut_reliant"].astype(int)
    A, B = df[df["dev_part"] == "A"].copy(), df[df["dev_part"] == "B"].copy()

    # ---- fit on dev-A
    fits = {
        "hybrid_fitted": ["attribution_only", "swap_only"],
        "ablate_localization": ["swap_only"],
        "ablate_sensitivity": ["attribution_only"],
        "ablate_rescaling": ["attribution_unscaled", "swap_only"],
    }
    weights = {}
    for name, feats in fits.items():
        m = fit_logistic(A, feats)
        weights[name] = {"features": feats, "coef": [round(float(c), 4) for c in m.coef_[0]],
                         "intercept": round(float(m.intercept_[0]), 4)}
        for part in (A, B, df):
            part[name] = m.predict_proba(part[feats].values)[:, 1]

    scores = ["confidence_only", "attribution_only", "swap_only", "hybrid_equal",
              "hybrid_fitted", "ablate_localization", "ablate_sensitivity", "ablate_rescaling"]
    role = {"confidence_only": "baseline", "attribution_only": "baseline", "swap_only": "baseline",
            "hybrid_equal": "week-2 auditor (rescaled)", "hybrid_fitted": "proposed",
            "ablate_localization": "ablation", "ablate_sensitivity": "ablation",
            "ablate_rescaling": "ablation"}

    # ---- thresholds on dev-A, report on dev-B
    rng = np.random.default_rng(RNG_SEED)
    yB = B["shortcut_reliant"].values
    rows, thresholds = [], {}
    for s in scores:
        t, f1A = best_threshold(A["shortcut_reliant"].values, A[s].values)
        thresholds[s] = t
        sB = B[s].values
        flag = (sB >= t).astype(int)
        (ap_lo, ap_hi), (f1_lo, f1_hi) = bootstrap_ci(yB, sB, t, rng)
        bias = B["model"] == "biased"
        ctrl = ~bias
        # Within-biased ranking: can the score separate reliant from non-reliant correct
        # predictions of the SAME model? (Pooled metrics also reward telling models apart.)
        yb, sb = yB[bias.values], sB[bias.values]
        ap_b = round(average_precision_score(yb, sb), 3) if 0 < yb.sum() < len(yb) else None
        auc_b = round(roc_auc_score(yb, sb), 3) if 0 < yb.sum() < len(yb) else None
        rows.append({
            "score": s, "role": role[s], "threshold_devA": round(t, 4), "f1_devA": round(f1A, 3),
            "AP": round(average_precision_score(yB, sB), 3), "AP_95CI": f"[{ap_lo}, {ap_hi}]",
            "AUROC": round(roc_auc_score(yB, sB), 3),
            "precision": round(precision_score(yB, flag, zero_division=0), 3),
            "recall": round(recall_score(yB, flag, zero_division=0), 3),
            "F1": round(f1_score(yB, flag, zero_division=0), 3), "F1_95CI": f"[{f1_lo}, {f1_hi}]",
            "flag_rate_biased": round(flag[bias.values].mean(), 3),
            "flag_rate_control": round(flag[ctrl.values].mean(), 3),
            "AP_within_biased": ap_b, "AUROC_within_biased": auc_b,
        })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(a.out, "metrics_devB.csv"), index=False)

    # ---- operational double correctness on dev-B (all predictions, incl. wrong ones)
    fB = full[full["dev_part"] == "B"]
    dc = []
    for m, g in fB.groupby("model"):
        corr = g["correct"].astype(bool)
        ok = corr & (g["shortcut_reliant"].fillna(1).astype(int) == 0)
        dc.append({"model": m, "n": len(g), "accuracy": round(corr.mean(), 3),
                   "shortcut_reliant_among_correct": round(1 - ok.sum() / max(corr.sum(), 1), 3),
                   "double_correct_rate": round(ok.mean(), 3)})
    dc = pd.DataFrame(dc)
    dc.to_csv(os.path.join(a.out, "double_correctness_devB.csv"), index=False)

    # ---- per-image scores + frozen settings
    keep = ["image_id", "model", "dev_part", "true_label", "predicted_label", "confidence",
            "foreground_mass", "mask_area", "background_sensitivity", "n_flips", "max_drop",
            "shortcut_reliant"] + scores
    df[keep].to_csv(os.path.join(a.out, "per_image_scores.csv"), index=False)

    counts = df.groupby(["model", "dev_part"])["shortcut_reliant"].agg(["count", "sum"])
    config = {"protocol": {"split_at": SPLIT_AT, "fit_and_threshold_on": "dev-A",
                           "report_on": "dev-B", "audited": "correct predictions only",
                           "bootstrap_resamples": BOOTSTRAP, "rng_seed": RNG_SEED},
              "inputs": vars(a), "weights_devA": weights, "thresholds_devA": thresholds,
              "label_counts": {f"{m}/{p}": {"n": int(r["count"]), "reliant": int(r["sum"])}
                               for (m, p), r in counts.iterrows()}}
    with open(os.path.join(a.out, "auditor_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    if a.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import precision_recall_curve
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        for s in ["confidence_only", "attribution_only", "swap_only", "hybrid_fitted"]:
            p, r, _ = precision_recall_curve(yB, B[s].values)
            ax.plot(r, p, label=f"{s} (AP {average_precision_score(yB, B[s].values):.2f})")
        ax.axhline(yB.mean(), color="grey", ls=":", lw=1, label=f"chance ({yB.mean():.2f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Flagging shortcut-reliant correct predictions (dev-B)")
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "pr_curves_devB.png"), dpi=200)

    pd.set_option("display.width", 200)
    print("Label counts (correct predictions):")
    print(counts.rename(columns={"count": "n", "sum": "shortcut_reliant"}).to_string())
    print("\nDev-B comparison (thresholds and weights chosen on dev-A):")
    print(metrics.to_string(index=False))
    print("\nOperational double correctness on dev-B:")
    print(dc.to_string(index=False))
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
