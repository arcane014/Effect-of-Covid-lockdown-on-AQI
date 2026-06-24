"""
03_hypothesis.py -- Triangulated hypothesis test of H0: mu_D = 0 vs H1: mu_D > 0.

All tests operate on the single D vector from state_differences.csv.
Every n comes from len(D) -- no hard-coded literals.

Inputs:
  outputs/tables/state_differences.csv   (from 02_aggregate.py)

Outputs:
  outputs/tables/hypothesis_results.csv         -- triangulation table
  outputs/figures/D_diagnostic.png              -- histogram + Q-Q of D vector
  outputs/figures/permutation_null_dist.png     -- permutation null distribution

Run:
    python src/03_hypothesis.py
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT       = pathlib.Path(__file__).resolve().parent.parent
OUT_TABLES  = ROOT / "outputs" / "tables"
OUT_FIGURES = ROOT / "outputs" / "figures"
OUT_TABLES.mkdir(parents=True, exist_ok=True)
OUT_FIGURES.mkdir(parents=True, exist_ok=True)

RNG_SEED       = 42
N_PERMUTATIONS = 10_000


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_D():
    path = OUT_TABLES / "state_differences.csv"
    if not path.exists():
        print(f"[!] {path} not found -- run src/02_aggregate.py first.")
        sys.exit(1)
    df = pd.read_csv(path)
    return df["D_i"].values, df["state_code"].values


def cohens_d_label(d):
    d = abs(d)
    if d < 0.2:   return "small"
    if d < 0.5:   return "medium"
    if d < 0.8:   return "medium-large"
    return "large"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def permutation_test(D, n_perm=N_PERMUTATIONS, seed=RNG_SEED):
    """Sign-flip permutation test. Returns (p-value, null distribution array)."""
    rng = np.random.default_rng(seed)
    observed_mean = D.mean()
    n = len(D)
    null_means = np.empty(n_perm)
    for k in range(n_perm):
        signs = rng.choice(np.array([-1, 1]), size=n)
        null_means[k] = (D * signs).mean()
    p = (null_means >= observed_mean).mean()
    return p, null_means


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_D_diagnostic(D, states, mean_D, ci_lo, ci_hi):
    """Figure 3: left = histogram of D with mean/CI/H0 lines; right = normal Q-Q."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("Diagnostic Plots for D_i Vector", fontsize=13, fontweight="bold")

    # --- Left: histogram ---
    ax = axes[0]
    n_bins = max(6, len(D) // 4)
    ax.hist(D, bins=n_bins, color="#4a90d9", edgecolor="white", alpha=0.85, zorder=3)
    ax.axvline(mean_D, color="#e74c3c", lw=2, ls="--", label=f"Mean D = {mean_D:.2f}", zorder=4)
    ax.axvline(0, color="#2c3e50", lw=1.5, ls=":", label="H0: D = 0", zorder=4)
    ax.axvspan(ci_lo, ci_hi, alpha=0.12, color="#e74c3c", label=f"95% CI [{ci_lo:.1f}, {ci_hi:.1f}]")

    # Annotate extreme states
    for state, val in zip(states, D):
        if abs(val) > 20:
            ax.annotate(
                state, xy=(val, 0.5),
                xytext=(val, 1.2),
                ha="center", fontsize=8, color="#555",
                arrowprops=dict(arrowstyle="->", color="#999", lw=0.8)
            )

    ax.set_xlabel("D_i (AQI units)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Distribution of State-Level AQI Differences", fontsize=10)
    ax.legend(fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    # --- Right: normal Q-Q ---
    ax2 = axes[1]
    (osm, osr), (slope, intercept, r) = stats.probplot(D, dist="norm")
    ax2.scatter(osm, osr, color="#4a90d9", s=45, zorder=3, label=f"n={len(D)}")
    lo, hi = min(osm), max(osm)
    ax2.plot([lo, hi], [slope * lo + intercept, slope * hi + intercept],
             "r--", lw=1.5, label=f"Ref line (r={r:.3f})")

    # Label outlier states
    z_scores = (D - D.mean()) / D.std(ddof=1)
    for i, (x, y, z, st) in enumerate(zip(osm, osr, z_scores, states)):
        if abs(z) > 1.5:
            ax2.annotate(st, (x, y), textcoords="offset points",
                         xytext=(6, 2), fontsize=7.5, color="#555")

    ax2.set_xlabel("Theoretical Normal Quantiles", fontsize=11)
    ax2.set_ylabel("Sample Quantiles (D_i)", fontsize=11)
    ax2.set_title("Normal Q-Q Plot of D_i", fontsize=10)
    ax2.legend(fontsize=8.5)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = OUT_FIGURES / "D_diagnostic.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_permutation_plot(null_means, observed_mean, perm_p):
    """Figure 4: permutation null distribution with observed statistic shaded."""
    fig, ax = plt.subplots(figsize=(9, 4.5))

    n_bins = 60
    counts, bins, patches = ax.hist(
        null_means, bins=n_bins,
        color="#7fb3d3", edgecolor="white", alpha=0.85, zorder=3,
        label="Null distribution (B=10,000)"
    )

    # Shade the tail
    for patch, left in zip(patches, bins[:-1]):
        if left >= observed_mean:
            patch.set_facecolor("#e74c3c")
            patch.set_alpha(0.75)

    ax.axvline(observed_mean, color="#c0392b", lw=2.2, zorder=5,
               label=f"Observed T_obs = {observed_mean:.2f}")

    # Shade area under curve for tail region
    tail_x = null_means[null_means >= observed_mean]
    if len(tail_x):
        ax.hist(tail_x, bins=bins, color="#e74c3c", alpha=0.6, zorder=4)

    ymax = ax.get_ylim()[1]
    ax.text(
        observed_mean + (null_means.max() - observed_mean) * 0.08,
        ymax * 0.82,
        f"p = {perm_p:.4f}\n({int(perm_p * len(null_means)):,} / {len(null_means):,})",
        fontsize=10, color="#c0392b",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#c0392b", alpha=0.9)
    )

    ax.set_xlabel("Permuted mean T_k", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title(
        f"Permutation Null Distribution (B={len(null_means):,}, seed={RNG_SEED})\n"
        "Sign-flip test: H1: mu_D > 0",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = OUT_FIGURES / "permutation_null_dist.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Phase 3 -- Hypothesis Testing")
    print("=" * 60)

    D, states = load_D()
    n      = len(D)
    mean_D = D.mean()
    sd_D   = D.std(ddof=1)
    se     = sd_D / np.sqrt(n)

    print(f"\n  D vector loaded: n={n}, mean={mean_D:.4f}, sd={sd_D:.4f}")

    # 1. Shapiro-Wilk
    sw_stat, sw_p = stats.shapiro(D)

    # 2. One-sample t-test (one-sided, H1: mu > 0)
    t_stat, t_p = stats.ttest_1samp(D, popmean=0, alternative="greater")
    t_crit = stats.t.ppf(0.975, df=n - 1)
    ci_lo  = mean_D - t_crit * se
    ci_hi  = mean_D + t_crit * se

    # 3. Wilcoxon signed-rank (one-sided)
    wil_stat, wil_p = stats.wilcoxon(D, alternative="greater")

    # 4. Permutation test
    print(f"\n  Running permutation test (B={N_PERMUTATIONS:,}, seed={RNG_SEED}) ...")
    perm_p, null_means = permutation_test(D)

    # 5. Cohen's d
    d_cohen = mean_D / sd_D
    d_label = cohens_d_label(d_cohen)

    alpha   = 0.05
    results = [
        {
            "Test":      "Shapiro-Wilk (normality)",
            "Statistic": round(sw_stat, 4),
            "p_value":   round(sw_p,   4),
            "Reject_H0": "N/A (normality check)",
        },
        {
            "Test":      "One-sample t-test (one-sided)",
            "Statistic": round(t_stat,   4),
            "p_value":   round(t_p,      4),
            "Reject_H0": "Yes" if t_p   < alpha else "No",
        },
        {
            "Test":      "Wilcoxon signed-rank (one-sided)",
            "Statistic": round(wil_stat, 4),
            "p_value":   round(wil_p,   4),
            "Reject_H0": "Yes" if wil_p < alpha else "No",
        },
        {
            "Test":      "Permutation (sign-flip, B=10000)",
            "Statistic": round(mean_D,   4),
            "p_value":   round(perm_p,   4),
            "Reject_H0": "Yes" if perm_p < alpha else "No",
        },
    ]

    pd.DataFrame(results).to_csv(OUT_TABLES / "hypothesis_results.csv", index=False)

    # Figures
    print("\n  Generating diagnostic figures ...")
    diag_path = make_D_diagnostic(D, states, mean_D, ci_lo, ci_hi)
    perm_path = make_permutation_plot(null_means, mean_D, perm_p)
    print(f"  Saved: {diag_path.name}")
    print(f"  Saved: {perm_path.name}")

    # Checkpoint printout
    print("\n" + "=" * 60)
    print("PHASE 3 CHECKPOINT")
    print("=" * 60)
    print(f"\n  n = {n}  (from len(D) -- no hard-coded literals)")
    print(f"  mean(D)    = {mean_D:.4f}    sd(D)  = {sd_D:.4f}")
    print(f"  95% CI     = [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"  Cohen's d  = {d_cohen:.4f}  ({d_label})")
    sw_ok = "normal" if sw_p > 0.05 else "non-normal"
    print(f"  Shapiro-Wilk: W={sw_stat:.4f}  p={sw_p:.4f} -> {sw_ok}")

    print("\n  Triangulation table:")
    print(f"\n  {'Test':<40}  {'Statistic':>10}  {'p-value':>8}  {'Reject H0?':>10}")
    print(f"  {'-'*40}  {'-'*10}  {'-'*8}  {'-'*10}")
    for row in results:
        print(
            f"  {row['Test']:<40}  {str(row['Statistic']):>10}  "
            f"{str(row['p_value']):>8}  {row['Reject_H0']:>10}"
        )

    print(f"\n  Saved: {OUT_TABLES / 'hypothesis_results.csv'}")
    print("\nNext step: python src/04_regression.py")


if __name__ == "__main__":
    main()
