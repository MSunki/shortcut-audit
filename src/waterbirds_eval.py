"""
Evaluate auditors on Waterbirds: choose weights and thresholds on VAL, report on TEST.

Inputs: waterbirds_audit CSVs for the biased and control models on val and test.
Only correctly classified images are audited; ground truth = shortcut_reliant.

Scores (higher = more likely shortcut-reliant)
  confidence_only     1 - confidence
  gradcam_only        1 - lift(Grad-CAM mass)       lift = (mass - area) / (1 - area), clipped
  ig_<baseline>_only  1 - lift(IG mass)
  saliency_only       1 - lift(Saliency mass)
  swap_only           background_sensitivity (2 auditor swaps)
  hybrid_fitted       logistic regression on [gradcam_only, swap_only], fit on val   (proposed)
  swapfree_fitted     logistic regression on [gradcam_only, confidence_only], fit on val
                      (what can be audited without any intervention)

Usage:
    python -m src.waterbirds_eval --biased-val A --biased-test B --control-val C --control-test D \
        --out results/waterbirds
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

from src.audit_eval import best_threshold, bootstrap_ci, fit_logistic


def lift(mass, area):
    return ((mass - area) / (1 - area)).clip(0, 1).fillna(0.0)  # NaN (all-zero map) -> no evidence


def add_scores(df):
    df["confidence_only"] = 1 - df["confidence"]
    df["gradcam_only"] = 1 - lift(df["foreground_mass"], df["mask_area"])
    for col in [c for c in df.columns if c.startswith("ig_") and c.endswith("_mass")]:
        df[col.replace("_mass", "_only")] = 1 - lift(df[col], df["mask_area"])
    df["saliency_only"] = 1 - lift(df["saliency_mass"], df["mask_area"])
    df["swap_only"] = df["background_sensitivity"].clip(lower=0)
    return df


def paired_bootstrap(y, a, b, rng, n_boot=2000):
    """Difference (a - b) in AP and AUROC on the SAME resampled test images.
    Returns point estimates, 95% CIs and a one-sided p-value: share of resamples where a <= b."""
    d_ap, d_auc = [], []
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        d_ap.append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
        d_auc.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d_ap, d_auc = np.array(d_ap), np.array(d_auc)
    return {"delta_AP": round(average_precision_score(y, a) - average_precision_score(y, b), 4),
            "delta_AP_95CI": f"[{np.percentile(d_ap, 2.5):.4f}, {np.percentile(d_ap, 97.5):.4f}]",
            "p_AP_not_better": round(float((d_ap <= 0).mean()), 4),
            "delta_AUROC": round(roc_auc_score(y, a) - roc_auc_score(y, b), 4),
            "delta_AUROC_95CI": f"[{np.percentile(d_auc, 2.5):.4f}, {np.percentile(d_auc, 97.5):.4f}]",
            "p_AUROC_not_better": round(float((d_auc <= 0).mean()), 4)}


PAIRED = [("hybrid_fitted", "swap_only"), ("hybrid_fitted", "gradcam_only"),
          ("swapfree_fitted", "gradcam_only"), ("gradcam_only", "saliency_only")]


def load(path, model):
    df = pd.read_csv(path)
    df["model"] = model
    return df


def safe(fn, y, s):
    return round(float(fn(y, s)), 3) if 0 < y.sum() < len(y) else None


def main():
    ap = argparse.ArgumentParser()
    for m in ("biased", "control"):
        for s in ("val", "test"):
            ap.add_argument(f"--{m}-{s}", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    full = {s: add_scores(pd.concat([load(getattr(a, f"biased_{s}"), "biased"),
                                     load(getattr(a, f"control_{s}"), "control")],
                                    ignore_index=True)) for s in ("val", "test")}
    val = full["val"][full["val"]["correct"]].copy()
    test = full["test"][full["test"]["correct"]].copy()
    for d in (val, test):
        d["shortcut_reliant"] = d["shortcut_reliant"].astype(int)

    fits = {"hybrid_fitted": ["gradcam_only", "swap_only"],
            "swapfree_fitted": ["gradcam_only", "confidence_only"]}
    weights = {}
    for name, feats in fits.items():
        mdl = fit_logistic(val, feats)
        weights[name] = {"features": feats, "coef": [round(float(c), 4) for c in mdl.coef_[0]],
                         "intercept": round(float(mdl.intercept_[0]), 4)}
        for d in (val, test):
            d[name] = mdl.predict_proba(d[feats].values)[:, 1]

    ig_scores = sorted(c for c in test.columns if c.startswith("ig_") and c.endswith("_only"))
    scores = ["confidence_only", "gradcam_only", *ig_scores, "saliency_only", "swap_only",
              "hybrid_fitted", "swapfree_fitted"]
    rng = np.random.default_rng(0)
    yT = test["shortcut_reliant"].values
    bias = (test["model"] == "biased").values
    rows, thresholds = [], {}
    for s in scores:
        t, f1v = best_threshold(val["shortcut_reliant"].values, val[s].values)
        thresholds[s] = t
        sT = test[s].values
        flag = (sT >= t).astype(int)
        (ap_lo, ap_hi), (f1_lo, f1_hi) = bootstrap_ci(yT, sT, t, rng)
        rows.append({"score": s, "threshold_val": round(t, 4), "f1_val": round(f1v, 3),
                     "AP": safe(average_precision_score, yT, sT), "AP_95CI": f"[{ap_lo}, {ap_hi}]",
                     "AUROC": safe(roc_auc_score, yT, sT),
                     "precision": round(precision_score(yT, flag, zero_division=0), 3),
                     "recall": round(recall_score(yT, flag, zero_division=0), 3),
                     "F1": round(f1_score(yT, flag, zero_division=0), 3), "F1_95CI": f"[{f1_lo}, {f1_hi}]",
                     "flag_rate_biased": round(flag[bias].mean(), 3),
                     "flag_rate_control": round(flag[~bias].mean(), 3),
                     "AUROC_within_biased": safe(roc_auc_score, yT[bias], sT[bias])})
    base = yT.mean()
    rows.append({"score": "chance / flag everything", "AP": round(base, 3), "AUROC": 0.5,
                 "F1": round(2 * base / (1 + base), 3), "flag_rate_biased": 1.0,
                 "flag_rate_control": 1.0, "AUROC_within_biased": 0.5})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(a.out, "metrics_test.csv"), index=False)

    # Paired comparisons on the same test images (pooled, and within the biased model only)
    pairs = PAIRED + [(s, "gradcam_only") for s in ig_scores]
    paired = []
    for sa, sb in pairs:
        for scope, sel in (("pooled", np.ones(len(yT), bool)), ("within_biased", bias)):
            if 0 < yT[sel].sum() < sel.sum():
                paired.append({"comparison": f"{sa} vs {sb}", "scope": scope,
                               **paired_bootstrap(yT[sel], test[sa].values[sel], test[sb].values[sel],
                                                  np.random.default_rng(1))})
    paired = pd.DataFrame(paired)
    paired.to_csv(os.path.join(a.out, "paired_tests_test.csv"), index=False)

    # Reliance and "correct and background-robust" rate, overall and per group, on test
    groups = []
    for (m, g), d in full["test"].groupby(["model", "group"]):
        c = d["correct"].astype(bool)
        ok = c & (d["shortcut_reliant"].fillna(1).astype(int) == 0)
        groups.append({"model": m, "group": g, "n": len(d), "accuracy": round(c.mean(), 3),
                       "shortcut_reliant_among_correct": round(1 - ok.sum() / max(c.sum(), 1), 3),
                       "correct_and_robust_rate": round(ok.mean(), 3),
                       "same_place_flip_rate": round(d.loc[c, "same_place_flip_fraction"].mean(), 3)})
    for m, d in full["test"].groupby("model"):
        c = d["correct"].astype(bool)
        ok = c & (d["shortcut_reliant"].fillna(1).astype(int) == 0)
        groups.append({"model": m, "group": "ALL", "n": len(d), "accuracy": round(c.mean(), 3),
                       "shortcut_reliant_among_correct": round(1 - ok.sum() / max(c.sum(), 1), 3),
                       "correct_and_robust_rate": round(ok.mean(), 3),
                       "same_place_flip_rate": round(d.loc[c, "same_place_flip_fraction"].mean(), 3)})
    groups = pd.DataFrame(groups)
    groups.to_csv(os.path.join(a.out, "reliance_by_group_test.csv"), index=False)

    # Localization (chance-adjusted) per model and method, all audited test images
    loc = []
    for m, d in full["test"].groupby("model"):
        for col in ["foreground_mass", *[c for c in d.columns if c.startswith("ig_") and c.endswith("_mass")],
                    "saliency_mass"]:
            loc.append({"model": m, "method": col.replace("_mass", "").replace("foreground", "gradcam"),
                        "mean_mass": round(d[col].mean(), 3), "mean_mask_area": round(d["mask_area"].mean(), 3),
                        "mean_adjusted_localization": round(lift(d[col], d["mask_area"]).mean(), 3)})
    loc = pd.DataFrame(loc)
    loc.to_csv(os.path.join(a.out, "localization_test.csv"), index=False)

    keep = ["image_id", "model", "group", "y", "place", "predicted_label", "confidence",
            "mask_area", "foreground_mass", "background_sensitivity", "crit_flips", "max_drop",
            "same_place_flip_fraction", "shortcut_reliant"] + scores
    test[keep].to_csv(os.path.join(a.out, "per_image_scores_test.csv"), index=False)
    counts = {f"{m}/{s}": {"n_correct": int(len(d[d['model'] == m])),
                           "reliant": int(d[d["model"] == m]["shortcut_reliant"].sum())}
              for s, d in (("val", val), ("test", test)) for m in ("biased", "control")}
    with open(os.path.join(a.out, "waterbirds_protocol.json"), "w") as f:
        json.dump({"fit_and_thresholds_on": "val (balanced subset)", "report_on": "test (balanced subset)",
                   "audited": "correct predictions only", "inputs": vars(a), "weights_val": weights,
                   "thresholds_val": thresholds, "label_counts": counts}, f, indent=2)

    pd.set_option("display.width", 220)
    print("Label counts (correct predictions):", json.dumps(counts))
    print("\nTest comparison (weights and thresholds chosen on val):")
    print(metrics.to_string(index=False))
    print("\nPaired bootstrap on the same test images (delta = first minus second):")
    print(paired.to_string(index=False))
    print("\nReliance by group (test):")
    print(groups.to_string(index=False))
    print("\nLocalization (test):")
    print(loc.to_string(index=False))
    print("\nFitted weights:", json.dumps(weights))


if __name__ == "__main__":
    main()
