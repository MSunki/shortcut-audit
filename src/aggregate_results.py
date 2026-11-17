import argparse
import os

import numpy as np
import pandas as pd

MAIN_SCORES = ["confidence_only", "gradcam_only", "ig_black_only", "ig_gray_only", "ig_blur_only",
               "saliency_only", "swap_only", "hybrid_equal", "hybrid_fitted", "swapfree_fitted",
               "ablate_localization", "ablate_sensitivity", "ablate_rescaling",
               "gradcam_d2_only", "ig_black_d2_only", "ig_gray_d2_only", "ig_blur_d2_only",
               "saliency_d2_only", "chance / flag everything"]
METRICS = ["AUROC", "AP", "F1", "flag_rate_control", "AUROC_within_biased",
           "AUROC_within_biased_aligned", "AUROC_within_biased_reversed"]


def fmt(m, s):
    return "" if pd.isna(m) else (f"{m:.3f}" if pd.isna(s) else f"{m:.3f} ± {s:.3f}")


def mean_sd(frames, keys, cols):
    d = pd.concat(frames, ignore_index=True)
    cols = [c for c in cols if c in d.columns]
    g = d.groupby(keys, sort=False)[cols]
    m, s = g.mean(), g.std(ddof=1)
    out = pd.DataFrame({c: [fmt(a, b) for a, b in zip(m[c], s[c])] for c in cols}, index=m.index)
    return out.reset_index(), m.reset_index(), s.reset_index()


def read(eval_dir, seeds, setting, name):
    frames = []
    for s in seeds:
        p = os.path.join(eval_dir, f"seed{s}", setting, name)
        if os.path.exists(p):
            frames.append(pd.read_csv(p).assign(seed=s))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--strengths", type=int, nargs="*", default=[60, 75, 97])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    frames = read(a.eval_dir, a.seeds, "main", "metrics_test.csv")
    n_seeds = len(frames)
    met, met_m, met_s = mean_sd(frames, "score", METRICS)
    order = {s: i for i, s in enumerate(MAIN_SCORES)}
    met = met.sort_values("score", key=lambda c: c.map(lambda x: order.get(x, 99)))
    met.to_csv(os.path.join(a.out, "main_metrics_mean_sd.csv"), index=False)

    rel, _, _ = mean_sd(read(a.eval_dir, a.seeds, "main", "reliance_by_env_test.csv"), ["model", "env"],
                        ["accuracy", "shortcut_reliant_among_correct", "correct_and_robust_rate"])
    rel.to_csv(os.path.join(a.out, "main_reliance_mean_sd.csv"), index=False)
    loc, _, _ = mean_sd(read(a.eval_dir, a.seeds, "main", "localization_test.csv"), ["model", "method"],
                        ["adjusted_localization_d0", "adjusted_localization_d1", "adjusted_localization_d2"])
    loc.to_csv(os.path.join(a.out, "main_localization_mean_sd.csv"), index=False)
    conv_frames = read(a.eval_dir, a.seeds, "main", "ig_convergence_test.csv")
    if conv_frames:
        conv, _, _ = mean_sd(conv_frames, ["model", "baseline"], ["median_rel_error", "p95_rel_error", "share_above_5pct"])
        conv.to_csv(os.path.join(a.out, "main_ig_convergence_mean_sd.csv"), index=False)
    pt = pd.concat(read(a.eval_dir, a.seeds, "main", "paired_tests_test.csv"), ignore_index=True)
    pt.to_csv(os.path.join(a.out, "main_paired_tests_all_seeds.csv"), index=False)
    pt_sum = (pt.groupby(["comparison", "scope"])
                .agg(delta_AUROC_mean=("delta_AUROC", "mean"), delta_AUROC_sd=("delta_AUROC", "std"),
                     seeds_better_p05=("p_AUROC_not_better", lambda p: int((p < 0.05).sum())),
                     n_seeds=("seed", "nunique")).round(4).reset_index())
    pt_sum.to_csv(os.path.join(a.out, "main_paired_tests_summary.csv"), index=False)

    rows = []
    settings = [(p, f"p{p}") for p in a.strengths] + [(90, "main")]
    for p, setting in sorted(settings):
        mf = read(a.eval_dir, a.seeds, setting, "metrics_test.csv")
        rf = read(a.eval_dir, a.seeds, setting, "reliance_by_env_test.csv")
        if not mf:
            continue
        for m, r in zip(mf, rf):
            b = r[r["model"] == "biased"].set_index("env")
            get = lambda s, c="AUROC_within_biased": m.loc[m["score"] == s, c].iloc[0] if (m["score"] == s).any() else np.nan
            rows.append({"p_match": p / 100, "seed": int(m["seed"].iloc[0]),
                         "reversed_accuracy": b.loc["reversed", "accuracy"],
                         "aligned_accuracy": b.loc["aligned", "accuracy"],
                         "reliant_among_correct_aligned": b.loc["aligned", "shortcut_reliant_among_correct"],
                         "reliant_among_correct_reversed": b.loc["reversed", "shortcut_reliant_among_correct"],
                         "auroc_gradcam": get("gradcam_only"), "auroc_swap": get("swap_only"),
                         "auroc_hybrid": get("hybrid_fitted"), "auroc_swapfree": get("swapfree_fitted")})
    strength = pd.DataFrame(rows)
    if len(strength):
        strength["hybrid_minus_swap"] = strength["auroc_hybrid"] - strength["auroc_swap"]
        st, st_m, st_s = mean_sd([strength], "p_match", [c for c in strength.columns if c not in ("p_match", "seed")])
        st.to_csv(os.path.join(a.out, "strength_ablation_mean_sd.csv"), index=False)
        strength.to_csv(os.path.join(a.out, "strength_ablation_per_seed.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = ["confidence_only", "saliency_only", "ig_black_only", "gradcam_only", "swapfree_fitted",
            "swap_only", "hybrid_fitted"]
    mm = met_m.set_index("score").reindex(show)
    ss = met_s.set_index("score").reindex(show)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, col in enumerate(["AUROC_within_biased", "flag_rate_control"]):
        ax[k].barh(range(len(show)), mm[col], xerr=ss[col].fillna(0), color="#4C72B0", capsize=3)
        ax[k].set_yticks(range(len(show)))
        ax[k].set_yticklabels(show if k == 0 else [])
        ax[k].set_xlabel({"AUROC_within_biased": "AUROC within biased model (test)",
                          "flag_rate_control": "Share of control predictions flagged"}[col])
        if col == "AUROC_within_biased":
            ax[k].axvline(0.5, color="grey", ls=":", lw=1)
    fig.suptitle(f"Synthetic shapes: auditor comparison (mean ± SD over {n_seeds} seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_main_comparison.png"), dpi=200)

    if len(strength):
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        x = st_m["p_match"]
        for col, lab in [("reversed_accuracy", "reversed-test accuracy"),
                         ("reliant_among_correct_aligned", "reliant among correct (aligned)")]:
            ax[0].errorbar(x, st_m[col], yerr=st_s[col].fillna(0), marker="o", capsize=3, label=lab)
        ax[0].set_xlabel("training background/shape match rate")
        ax[0].legend(fontsize=8)
        ax[0].set_ylim(0, 1.02)
        for col, lab in [("auroc_gradcam", "Grad-CAM only"), ("auroc_swap", "swap only"),
                         ("auroc_hybrid", "hybrid (proposed)"), ("auroc_swapfree", "swap-free")]:
            ax[1].errorbar(x, st_m[col], yerr=st_s[col].fillna(0), marker="o", capsize=3, label=lab)
        ax[1].axhline(0.5, color="grey", ls=":", lw=1)
        ax[1].set_xlabel("training background/shape match rate")
        ax[1].set_ylabel("AUROC within biased model")
        ax[1].legend(fontsize=8)
        fig.suptitle("Shortcut-strength ablation (test, mean ± SD over seeds)")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "fig_strength_ablation.png"), dpi=200)

    pd.set_option("display.width", 240)
    print(f"Main comparison, mean ± SD over {n_seeds} seeds:")
    print(met[["score", "AUROC", "AP", "F1", "flag_rate_control", "AUROC_within_biased"]].to_string(index=False))
    print("\nReliance by environment:")
    print(rel.to_string(index=False))
    print("\nPaired tests (seeds with p < 0.05 for an AUROC improvement):")
    print(pt_sum.to_string(index=False))
    if len(strength):
        print("\nShortcut-strength ablation:")
        print(st.to_string(index=False))
    print(f"\nSaved tables and figures to {a.out}")


if __name__ == "__main__":
    main()
