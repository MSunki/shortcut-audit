import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

from src.audit_eval import best_threshold, bootstrap_ci, fit_logistic
from src.waterbirds_eval import lift, paired_bootstrap


def load(run_dir, model, split):
    a = pd.read_csv(os.path.join(run_dir, f"{model}_{split}_audit.csv"))
    c = pd.read_csv(os.path.join(run_dir, f"{model}_{split}_criterion.csv"))
    t = pd.read_csv(os.path.join(run_dir, f"{model}_{split}_attr.csv"))
    df = a.merge(c[["image_id", "predicted_label", "mask_area", "n_flips", "max_drop", "shortcut_reliant"]],
                 on="image_id", suffixes=("", "_crit"), validate="one_to_one")
    df = df.merge(t, on="image_id", validate="one_to_one")
    for other in ("predicted_label_crit", "attr_predicted_label"):
        bad = int((df["predicted_label"] != df[other]).sum())
        if bad:
            raise ValueError(f"{model}/{split}: {other} disagrees with the auditor on {bad} images")
    gc_gap = float((df["foreground_mass"] - df["gradcam_mass_d0"]).abs().max(skipna=True))
    df["model"] = model
    df["split"] = split
    return df, gc_gap


def add_scores(df):
    df["confidence_only"] = 1 - df["confidence"]
    df["swap_only"] = df["background_sensitivity"].clip(lower=0)
    df["gradcam_only"] = 1 - lift(df["foreground_mass"], df["mask_area_d0"])
    df["attribution_unscaled"] = (1 - df["foreground_mass"]).fillna(1.0)
    for col in [c for c in df.columns if c.endswith("_mass_d0") and not c.startswith("gradcam")]:
        df[col.replace("_mass_d0", "_only")] = 1 - lift(df[col], df["mask_area_d0"])
    for col in [c for c in df.columns if c.endswith("_mass_d2")]:
        df[col.replace("_mass_d2", "_d2_only")] = 1 - lift(df[col], df["mask_area_d2"])
    df["hybrid_equal"] = 0.5 * df["gradcam_only"] + 0.5 * df["swap_only"]
    return df


def score_metrics(dev, test, s, rng):
    t, f1d = best_threshold(dev["shortcut_reliant"].values, dev[s].values)
    y, sc = test["shortcut_reliant"].values, test[s].values
    bias = (test["model_role"] == "biased").values
    flag = (sc >= t).astype(int)
    (ap_lo, ap_hi), (f1_lo, f1_hi) = bootstrap_ci(y, sc, t, rng)
    safe = lambda fn, yy, ss: round(float(fn(yy, ss)), 3) if 0 < yy.sum() < len(yy) else None
    row = {"score": s, "threshold_dev": round(t, 4), "f1_dev": round(f1d, 3),
           "AP": safe(average_precision_score, y, sc), "AP_95CI": f"[{ap_lo}, {ap_hi}]",
           "AUROC": safe(roc_auc_score, y, sc),
           "precision": round(precision_score(y, flag, zero_division=0), 3),
           "recall": round(recall_score(y, flag, zero_division=0), 3),
           "F1": round(f1_score(y, flag, zero_division=0), 3), "F1_95CI": f"[{f1_lo}, {f1_hi}]",
           "flag_rate_biased": round(flag[bias].mean(), 3), "flag_rate_control": round(flag[~bias].mean(), 3),
           "AUROC_within_biased": safe(roc_auc_score, y[bias], sc[bias])}
    for env in ("aligned", "reversed"):
        e = (test["env"] == env).values & bias
        row[f"AUROC_within_biased_{env}"] = safe(roc_auc_score, y[e], sc[e])
    return row, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--biased", default="biased")
    ap.add_argument("--control", default="control")
    ap.add_argument("--out", required=True)
    ap.add_argument("--light", action="store_true",
                    help="for the shortcut-strength ablation: main scores only, fewer bootstrap resamples, "
                         "and only the hybrid-vs-swap paired test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    parts, gaps = [], {}
    for role, model in (("biased", a.biased), ("control", a.control)):
        for split in ("dev", "test"):
            d, gap = load(a.run_dir, model, split)
            d["model_role"] = role
            parts.append(d)
            gaps[f"{model}/{split}"] = round(gap, 6)
    full = add_scores(pd.concat(parts, ignore_index=True))
    corr = full[full["correct"].astype(bool)].copy()
    corr["shortcut_reliant"] = corr["shortcut_reliant"].astype(int)
    dev, test = corr[corr["split"] == "dev"].copy(), corr[corr["split"] == "test"].copy()

    fits = {"hybrid_fitted": ["gradcam_only", "swap_only"],
            "swapfree_fitted": ["gradcam_only", "confidence_only"],
            "ablate_localization": ["swap_only"],
            "ablate_sensitivity": ["gradcam_only"],
            "ablate_rescaling": ["attribution_unscaled", "swap_only"]}
    weights = {}
    for name, feats in fits.items():
        m = fit_logistic(dev, feats)
        weights[name] = {"features": feats, "coef": [round(float(c), 4) for c in m.coef_[0]],
                         "intercept": round(float(m.intercept_[0]), 4)}
        for d in (dev, test):
            d[name] = m.predict_proba(d[feats].values)[:, 1]

    ig = sorted(c for c in test.columns if c.startswith("ig_") and c.endswith("_only") and "_d2" not in c)
    d2 = sorted(c for c in test.columns if c.endswith("_d2_only"))
    scores = (["confidence_only", "gradcam_only", *ig, "saliency_only", "swap_only", "hybrid_equal",
               "hybrid_fitted", "swapfree_fitted", "ablate_localization", "ablate_sensitivity",
               "ablate_rescaling"] + d2)
    if a.light:
        scores = ["confidence_only", "gradcam_only", "saliency_only", "swap_only", "hybrid_fitted",
                  "swapfree_fitted"]
        import src.audit_eval as _ae
        _ae.BOOTSTRAP = 200
    rng = np.random.default_rng(0)
    rows, thresholds = [], {}
    for s in scores:
        row, thresholds[s] = score_metrics(dev, test, s, rng)
        rows.append(row)
    base = test["shortcut_reliant"].mean()
    rows.append({"score": "chance / flag everything", "AP": round(base, 3), "AUROC": 0.5,
                 "F1": round(2 * base / (1 + base), 3), "flag_rate_biased": 1.0, "flag_rate_control": 1.0,
                 "AUROC_within_biased": 0.5})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(a.out, "metrics_test.csv"), index=False)

    y = test["shortcut_reliant"].values
    bias = (test["model_role"] == "biased").values
    paired = []
    pairs = [("hybrid_fitted", "swap_only")] if a.light else [
        ("hybrid_fitted", "swap_only"), ("hybrid_fitted", "gradcam_only"), ("swapfree_fitted", "gradcam_only"),
        ("gradcam_only", "saliency_only"), *[("gradcam_only", s) for s in ig]]
    for sa, sb in pairs:
        for scope, sel in (("pooled", np.ones(len(y), bool)), ("within_biased", bias)):
            if 0 < y[sel].sum() < sel.sum():
                paired.append({"comparison": f"{sa} vs {sb}", "scope": scope,
                               **paired_bootstrap(y[sel], test[sa].values[sel], test[sb].values[sel],
                                                  np.random.default_rng(1), n_boot=500 if a.light else 2000)})
    paired = pd.DataFrame(paired)
    paired.to_csv(os.path.join(a.out, "paired_tests_test.csv"), index=False)

    rel = []
    for (role, env), d in full[full["split"] == "test"].groupby(["model_role", "env"]):
        c = d["correct"].astype(bool)
        ok = c & (d["shortcut_reliant"].fillna(1).astype(int) == 0)
        rel.append({"model": role, "env": env, "n": len(d), "accuracy": round(c.mean(), 3),
                    "shortcut_reliant_among_correct": round(1 - ok.sum() / max(c.sum(), 1), 3),
                    "correct_and_robust_rate": round(ok.mean(), 3)})
    rel = pd.DataFrame(rel)
    rel.to_csv(os.path.join(a.out, "reliance_by_env_test.csv"), index=False)

    loc, conv = [], []
    t_all = full[full["split"] == "test"]
    methods = ["gradcam", *[c.replace("_mass_d0", "") for c in t_all.columns
                            if c.startswith("ig_") and c.endswith("_mass_d0")], "saliency"]
    for role, d in t_all.groupby("model_role"):
        for mth in methods:
            r = {"model": role, "method": mth}
            for w in (0, 1, 2):
                if f"{mth}_mass_d{w}" in d:
                    r[f"adjusted_localization_d{w}"] = round(lift(d[f"{mth}_mass_d{w}"], d[f"mask_area_d{w}"]).mean(), 3)
            loc.append(r)
        for c in [c for c in d.columns if c.endswith("_reldelta")]:
            conv.append({"model": role, "baseline": c.replace("ig_", "").replace("_reldelta", ""),
                         "median_rel_error": round(d[c].median(), 4), "p95_rel_error": round(d[c].quantile(.95), 4),
                         "share_above_5pct": round((d[c] > 0.05).mean(), 3)})
    pd.DataFrame(loc).to_csv(os.path.join(a.out, "localization_test.csv"), index=False)
    pd.DataFrame(conv).to_csv(os.path.join(a.out, "ig_convergence_test.csv"), index=False)

    keep = ["image_id", "model_role", "env", "true_label", "predicted_label", "confidence", "foreground_mass",
            "mask_area_d0", "background_sensitivity", "n_flips", "max_drop", "shortcut_reliant",
            "zero_gradcam"] + scores
    test[[k for k in keep if k in test.columns]].to_csv(os.path.join(a.out, "per_image_scores_test.csv"), index=False)
    counts = {f"{r}/{s}": {"n_correct": int(((corr.model_role == r) & (corr.split == s)).sum()),
                           "reliant": int(corr[(corr.model_role == r) & (corr.split == s)]["shortcut_reliant"].sum())}
              for r in ("biased", "control") for s in ("dev", "test")}
    with open(os.path.join(a.out, "eval_settings.json"), "w") as f:
        json.dump({"models": {"biased": a.biased, "control": a.control},
                   "fit_and_thresholds_on": "all dev images (dev/weak, 60% background match)",
                   "report_on": "test (aligned + reversed)", "audited": "correct predictions only",
                   "weights_dev": weights, "thresholds_dev": thresholds, "label_counts": counts,
                   "max_gradcam_mass_difference_auditor_vs_attribution_scores": gaps}, f, indent=2)

    pd.set_option("display.width", 240)
    print("Label counts:", json.dumps(counts))
    print("Grad-CAM consistency (auditor vs attribution_scores, max |difference|):", json.dumps(gaps))
    cols = ["score", "AUROC", "AP", "F1", "flag_rate_control", "AUROC_within_biased",
            "AUROC_within_biased_aligned", "AUROC_within_biased_reversed"]
    print("\nTest comparison (fit on dev):")
    print(metrics[cols].to_string(index=False))
    print("\nPaired tests:")
    print(paired.to_string(index=False))
    print("\nReliance by environment (test):")
    print(rel.to_string(index=False))


if __name__ == "__main__":
    main()
