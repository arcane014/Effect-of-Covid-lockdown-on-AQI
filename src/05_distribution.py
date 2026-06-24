"""
05_distribution.py -- Exponential vs Gamma distribution fitting per pollutant per period.

Honestly reports AIC/BIC and Q-Q R-values rather than a blanket "Gamma wins".
Adds a caveat about pseudoreplication in the LRT.

Inputs:
  outputs/tables/monthly_station_aqi.csv   (used to identify the 195 valid stations)
  data/stations/                           (raw per-station CSVs for concentration data)

Outputs:
  outputs/tables/distribution_results.csv
  outputs/figures/qqplot_{pollutant}_{period}.png   (for PM2.5 and CO)

Run:
    python src/05_distribution.py
"""

import pathlib
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT          = pathlib.Path(__file__).resolve().parent.parent
DATA_STATIONS = ROOT / "data" / "stations"
OUT_TABLES    = ROOT / "outputs" / "tables"
OUT_FIGURES   = ROOT / "outputs" / "figures"
OUT_TABLES.mkdir(parents=True, exist_ok=True)
OUT_FIGURES.mkdir(parents=True, exist_ok=True)

POLLUTANTS    = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]
QQ_POLLUTANTS = ["PM2.5", "CO"]

COL_ALIASES = {
    "pm2.5": "PM2.5", "pm25": "PM2.5",
    "pm10":  "PM10",
    "no2":   "NO2",
    "so2":   "SO2",
    "co":    "CO",
    "o3":    "O3",
    "ozone": "O3",
    "nh3":   "NH3",
    "timestamp": "Timestamp",
    "datetime":  "Timestamp",
    "date/time": "Timestamp",
    "date_time": "Timestamp",
    "time":      "Timestamp",
}


# ---------------------------------------------------------------------------
# Data loading: stream raw CSVs, keep only the 195 valid (paired) stations
# ---------------------------------------------------------------------------

def load_valid_station_codes():
    """Return the set of station codes that survived Phase 1 validity filter."""
    path = OUT_TABLES / "monthly_station_aqi.csv"
    if not path.exists():
        print(f"[!] {path} not found -- run src/01_preprocess.py first.")
        sys.exit(1)
    df = pd.read_csv(path, usecols=["station_code"])
    codes = set(df["station_code"].str.upper().unique())
    print(f"  Valid (paired) stations from Phase 1 : {len(codes)}")
    return codes


def load_concentration_data(valid_codes):
    """Stream per-station CSVs, restrict to valid stations, return monthly means.

    Using only the 195 paired stations ensures the concentration sample sizes
    are consistent with the AQI analysis and avoids inflating n with stations
    that have only pre- or only post-period data.
    """
    csv_files = sorted(DATA_STATIONS.rglob("*.csv"))
    csv_files = [f for f in csv_files if f.name.lower() != "stations.csv"]

    if not csv_files:
        print(f"[!] No station CSVs found under {DATA_STATIONS}")
        sys.exit(1)

    monthly_frames = []
    loaded = 0
    for csv_path in csv_files:
        code = csv_path.stem.upper()
        if code not in valid_codes:
            continue   # skip stations that failed the Phase 1 validity filter

        try:
            df = pd.read_csv(csv_path, low_memory=False)
        except Exception:
            continue

        df.columns = [COL_ALIASES.get(c.strip().lower(), c.strip()) for c in df.columns]
        df["station_code"] = code

        if "Timestamp" not in df.columns:
            continue
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df = df.dropna(subset=["Timestamp"])
        df["year"]  = df["Timestamp"].dt.year
        df["month"] = df["Timestamp"].dt.month

        df = df[df["year"] != 2020].copy()
        df["period"] = np.where(df["year"] <= 2019, "pre",
                       np.where(df["year"] >= 2021, "post", None))
        df = df.dropna(subset=["period"])
        if df.empty:
            continue

        pollutant_cols = [p for p in POLLUTANTS if p in df.columns]
        if not pollutant_cols:
            continue

        agg_cols = ["station_code", "year", "month", "period"] + pollutant_cols
        monthly = (
            df[agg_cols]
            .groupby(["station_code", "year", "month", "period"], observed=True)[pollutant_cols]
            .mean()
            .reset_index()
        )
        monthly_frames.append(monthly)
        loaded += 1
        if loaded % 50 == 0:
            print(f"    Loaded {loaded} valid stations ...")

    if not monthly_frames:
        print("[!] No usable station CSVs loaded.")
        sys.exit(1)

    print(f"  Loaded {loaded} station CSVs successfully")
    return pd.concat(monthly_frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Model fitting utilities
# ---------------------------------------------------------------------------

def log_likelihood_exponential(data, lam):
    n = len(data)
    return n * np.log(lam) - lam * data.sum()


def log_likelihood_gamma(data, alpha, scale):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stats.gamma.logpdf(data, a=alpha, scale=scale).sum()


def aic(log_lik, k):
    return 2 * k - 2 * log_lik


def bic(log_lik, k, n):
    return k * np.log(n) - 2 * log_lik


def qq_r_squared(data, dist, *params):
    """Pearson R2 between empirical and theoretical quantiles."""
    n     = len(data)
    emp_q = np.sort(data)
    p     = (np.arange(1, n + 1) - 0.5) / n
    theo_q = dist.ppf(p, *params)
    valid  = np.isfinite(theo_q) & np.isfinite(emp_q)
    if valid.sum() < 3:
        return np.nan
    r, _ = stats.pearsonr(emp_q[valid], theo_q[valid])
    return r ** 2


def verdict_from_metrics(r_exp, r_gamma, aic_exp, aic_gamma):
    """Derive verdict from R2 and AIC -- no blanket 'Gamma wins'."""
    r_diff   = (r_gamma or 0) - (r_exp or 0)
    aic_diff = (aic_exp  or 0) - (aic_gamma or 0)   # positive = Gamma is better

    if r_diff < 0.005 and abs(aic_diff) < 10:
        return "Equivalent fit"
    elif r_gamma > r_exp and aic_diff > 10:
        return "Gamma better (AIC + R2)"
    elif r_gamma > r_exp and aic_diff <= 0:
        return "Gamma higher R2 but Exponential wins on AIC"
    elif r_exp >= r_gamma:
        return "Exponential >= Gamma (R2)"
    else:
        return "Gamma marginally better"


# ---------------------------------------------------------------------------
# Q-Q plot: side-by-side Exponential vs Gamma with styled reference lines
# ---------------------------------------------------------------------------

def make_qq_plot(data, pollutant, period, lam_mle, gamma_alpha, gamma_scale):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        f"Q-Q Plots: {pollutant} ({period}-COVID)  |  n={len(data):,}",
        fontsize=13, fontweight="bold"
    )

    n     = len(data)
    emp_q = np.sort(data)
    p     = (np.arange(1, n + 1) - 0.5) / n

    # --- Exponential panel ---
    theo_exp = stats.expon.ppf(p, scale=1.0 / lam_mle)
    valid_e  = np.isfinite(theo_exp)
    emp_v, theo_v = emp_q[valid_e], theo_exp[valid_e]
    if len(emp_v) > 2:
        r_e_val, _ = stats.pearsonr(emp_v, theo_v)
        r_e_sq = r_e_val ** 2
    else:
        r_e_sq = np.nan

    axes[0].scatter(theo_v, emp_v, s=6, alpha=0.45, color="#4a90d9", zorder=3)
    mn, mx = emp_v.min(), emp_v.max()
    axes[0].plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Ideal fit", zorder=4)
    r2_label = f"R2 = {r_e_sq:.4f}" if not np.isnan(r_e_sq) else "R2 = N/A"
    axes[0].set_title(f"Exponential  ({r2_label})", fontsize=11)
    axes[0].set_xlabel("Theoretical quantiles", fontsize=10)
    axes[0].set_ylabel("Sample quantiles", fontsize=10)
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)
    axes[0].spines[["top", "right"]].set_visible(False)

    # --- Gamma panel ---
    theo_gamma = stats.gamma.ppf(p, a=gamma_alpha, scale=gamma_scale)
    valid_g    = np.isfinite(theo_gamma)
    emp_vg, theo_vg = emp_q[valid_g], theo_gamma[valid_g]
    if len(emp_vg) > 2:
        r_g_val, _ = stats.pearsonr(emp_vg, theo_vg)
        r_g_sq = r_g_val ** 2
    else:
        r_g_sq = np.nan

    axes[1].scatter(theo_vg, emp_vg, s=6, alpha=0.45, color="#e67e22", zorder=3)
    if len(emp_vg):
        mn2, mx2 = emp_vg.min(), emp_vg.max()
        axes[1].plot([mn2, mx2], [mn2, mx2], "g--", lw=1.5, label="Ideal fit", zorder=4)
    r2_label2 = f"R2 = {r_g_sq:.4f}" if not np.isnan(r_g_sq) else "R2 = N/A"
    axes[1].set_title(f"Gamma  ({r2_label2})", fontsize=11)
    axes[1].set_xlabel("Theoretical quantiles", fontsize=10)
    axes[1].set_ylabel("Sample quantiles", fontsize=10)
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    fname = OUT_FIGURES / f"qqplot_{pollutant.replace('.', '')}_{period}.png"
    plt.savefig(fname, dpi=150)
    plt.close(fig)
    return r_e_sq, r_g_sq, fname


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Phase 5 -- Distribution Fitting")
    print("=" * 60)

    print("\n[1] Loading valid station codes from Phase 1 ...")
    valid_codes = load_valid_station_codes()

    print("\n[2] Loading raw concentration data (valid stations only) ...")
    raw = load_concentration_data(valid_codes)
    print(f"  Total monthly rows: {len(raw):,}")

    rows = []

    for pollutant in POLLUTANTS:
        if pollutant not in raw.columns:
            print(f"  [SKIP] {pollutant} not in data")
            continue

        for period in ["pre", "post"]:
            sub = raw[raw["period"] == period][
                ["station_code", "year", "month", pollutant]
            ].copy()

            monthly_means = (
                sub.groupby(["station_code", "year", "month"])[pollutant]
                .mean()
                .dropna()
                .values
            )

            data = monthly_means[monthly_means > 0]
            data = data[np.isfinite(data)]
            n    = len(data)

            if n < 30:
                print(f"  [SKIP] {pollutant}/{period}: only {n} valid monthly means")
                continue

            # Exponential MLE and UMVUE
            lam_mle   = 1.0 / data.mean()
            lam_umvue = (n - 1) / data.sum()
            bias      = lam_mle - lam_umvue

            # Gamma MLE
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    gamma_alpha, _, gamma_scale = stats.gamma.fit(data, floc=0)
                except Exception:
                    print(f"  [WARN] Gamma fit failed for {pollutant}/{period}")
                    continue

            # Log-likelihoods
            ll_exp   = log_likelihood_exponential(data, lam_mle)
            ll_gamma = log_likelihood_gamma(data, gamma_alpha, gamma_scale)

            # LRT
            Lambda = -2 * (ll_exp - ll_gamma)
            lrt_p  = stats.chi2.sf(Lambda, df=1)

            # AIC / BIC
            aic_exp   = aic(ll_exp,   k=1)
            aic_gamma = aic(ll_gamma, k=2)
            bic_exp   = bic(ll_exp,   k=1, n=n)
            bic_gamma = bic(ll_gamma, k=2, n=n)

            # Q-Q R2
            r_exp_sq   = qq_r_squared(data, stats.expon, 0, 1.0 / lam_mle)
            r_gamma_sq = qq_r_squared(data, stats.gamma, gamma_alpha, 0, gamma_scale)

            verdict = verdict_from_metrics(r_exp_sq, r_gamma_sq, aic_exp, aic_gamma)

            rows.append({
                "pollutant":    pollutant,
                "period":       period,
                "n":            n,
                "mean_x":       round(1.0 / lam_mle, 4),
                "lambda_MLE":   round(lam_mle,   6),
                "lambda_UMVUE": round(lam_umvue, 6),
                "bias":         f"{bias:.2e}",
                "gamma_alpha":  round(gamma_alpha, 4),
                "LRT_Lambda":   round(Lambda, 4),
                "LRT_p":        round(lrt_p, 6),
                "AIC_exp":      round(aic_exp,   2),
                "AIC_gamma":    round(aic_gamma, 2),
                "BIC_exp":      round(bic_exp,   2),
                "BIC_gamma":    round(bic_gamma, 2),
                "R2_exp":       round(r_exp_sq,   4) if np.isfinite(r_exp_sq)   else np.nan,
                "R2_gamma":     round(r_gamma_sq, 4) if np.isfinite(r_gamma_sq) else np.nan,
                "verdict":      verdict,
            })

            if pollutant in QQ_POLLUTANTS:
                r_e, r_g, fpath = make_qq_plot(
                    data, pollutant, period, lam_mle, gamma_alpha, gamma_scale
                )
                print(f"  Q-Q plot saved: {fpath.name}  (R2_exp={r_e:.4f}, R2_gamma={r_g:.4f})")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(OUT_TABLES / "distribution_results.csv", index=False)

    print("\n" + "=" * 60)
    print("PHASE 5 CHECKPOINT")
    print("=" * 60)
    print(
        "\n  NOTE: With large, autocorrelated n the LRT rejects alpha=1 almost mechanically.\n"
        "  Read LRT results alongside R2 and AIC/BIC.\n"
    )

    hdr  = f"  {'Pollutant':<8} {'Period':<6} {'n':>6}  {'x_bar':>7}  "
    hdr += f"{'lam_MLE':>8}  {'lam_UMVUE':>9}  {'alpha':>7}  "
    hdr += f"{'LRT':>8}  {'AIC_exp':>9}  {'AIC_gam':>9}  {'R2_exp':>7}  {'R2_gam':>7}  Verdict"
    print(hdr)
    print("  " + "-" * (len(hdr) + 15))
    for _, r in results_df.iterrows():
        print(
            f"  {r['pollutant']:<8} {r['period']:<6} {r['n']:>6}  "
            f"{r['mean_x']:>7.2f}  "
            f"{r['lambda_MLE']:>8.5f}  {r['lambda_UMVUE']:>9.5f}  "
            f"{r['gamma_alpha']:>7.3f}  "
            f"{r['LRT_Lambda']:>8.2f}  "
            f"{r['AIC_exp']:>9.1f}  {r['AIC_gamma']:>9.1f}  "
            f"{r['R2_exp']:>7.4f}  {r['R2_gamma']:>7.4f}  {r['verdict']}"
        )

    print(f"\n  Saved: {OUT_TABLES / 'distribution_results.csv'}")
    print(f"  Q-Q figures saved to: {OUT_FIGURES}")
    print("\nPipeline complete. README.md contains the final headline results.")


if __name__ == "__main__":
    main()
