"""
04_regression.py -- Trend-controlled regression + sensitivity analysis.

Model: AQI ~ Post + Year + C(State)
  Post  = 1 if period == 'post', 0 if 'pre'
  Year  = calendar year (continuous) -- controls for secular time trend
  State = fixed effects (absorbs cross-state level differences)

If the Post coefficient remains significant after controlling for Year, the
lasting-effect claim holds. If it shrinks toward zero, this is reported honestly.

Sensitivity: re-runs the core t-test on symmetric windows
  pre  = 2017-2019  (3 years)
  post = 2021-2023  (3 years)

Inputs:
  outputs/tables/state_monthly_panel.csv   (from 02_aggregate.py)
  outputs/tables/monthly_station_aqi.csv   (for symmetric-window sensitivity)
  data/stations.csv

Outputs:
  outputs/tables/regression_results.csv

Run:
    python src/04_regression.py
"""

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)


def load_panel():
    path = OUT_TABLES / "state_monthly_panel.csv"
    if not path.exists():
        print(f"[!] {path} not found -- run src/02_aggregate.py first.")
        sys.exit(1)
    return pd.read_csv(path)


def run_regression(panel):
    """Fit AQI ~ Post + Year + C(State) via OLS."""
    df = panel.copy()
    df["Post"] = (df["period"] == "post").astype(int)
    df["Year"] = df["year"].astype(float)
    # Statsmodels formula interface; C(state_code) adds dummy variables
    formula = "state_aqi ~ Post + Year + C(state_code)"
    model = smf.ols(formula=formula, data=df).fit()
    return model


def sensitivity_symmetric_window():
    """Re-run t-test on symmetric 3-year windows: pre=2017-2019, post=2021-2023."""
    monthly_path = OUT_TABLES / "monthly_station_aqi.csv"
    stations_path = ROOT / "data" / "stations.csv"
    if not monthly_path.exists():
        return None, None

    monthly = pd.read_csv(monthly_path)
    stations = pd.read_csv(stations_path)

    df = monthly.merge(
        stations[["station_code", "city", "state_code"]], on="station_code", how="inner"
    )

    pre_sym  = df[df["year"].between(2017, 2019)].copy()
    post_sym = df[df["year"].between(2021, 2023)].copy()
    pre_sym["period"]  = "pre"
    post_sym["period"] = "post"
    sym = pd.concat([pre_sym, post_sym], ignore_index=True)

    # Re-aggregate to state means
    state_means = (
        sym.groupby(["state_code", "period"])["monthly_aqi"]
        .mean()
        .reset_index()
    )
    pivot = state_means.pivot(index="state_code", columns="period", values="monthly_aqi").dropna()
    D_sym = pivot["pre"] - pivot["post"]

    if len(D_sym) < 3:
        return None, D_sym

    t_stat, t_p = stats.ttest_1samp(D_sym.values, popmean=0, alternative="greater")
    return {"n": len(D_sym), "mean_D": D_sym.mean(), "t_stat": t_stat, "p_value": t_p}, D_sym


def main():
    print("=" * 60)
    print("Phase 4 -- Trend-Controlled Regression + Sensitivity")
    print("=" * 60)

    print("\n[1] Loading state x year x month panel ...")
    panel = load_panel()
    print(f"  Panel rows: {len(panel):,}  |  States: {panel['state_code'].nunique()}")

    print("\n[2] Fitting OLS: AQI ~ Post + Year + C(State) ...")
    model = run_regression(panel)

    # Extract key coefficients
    params  = model.params
    conf    = model.conf_int()
    pvalues = model.pvalues

    post_coef   = params.get("Post", np.nan)
    post_ci_lo  = conf.loc["Post", 0] if "Post" in conf.index else np.nan
    post_ci_hi  = conf.loc["Post", 1] if "Post" in conf.index else np.nan
    post_p      = pvalues.get("Post", np.nan)

    year_coef   = params.get("Year", np.nan)
    year_p      = pvalues.get("Year", np.nan)

    # Interpretation
    if post_p < 0.05 and post_coef < 0:
        interpretation = (
            "Post coefficient is negative and significant after controlling for Year. "
            "The lasting post-COVID improvement holds beyond any secular time trend."
        )
    elif post_p < 0.05 and post_coef > 0:
        interpretation = (
            "Post coefficient is positive and significant -- AQI was higher post-COVID "
            "after trend control. Check data carefully."
        )
    elif post_p >= 0.05 and year_p < 0.05:
        interpretation = (
            "Post coefficient is NOT significant after controlling for Year. "
            "The pre-existing downward time trend (Year coef significant) explains most "
            "of the observed AQI drop. Causal attribution to the lockdown is not supported."
        )
    else:
        interpretation = (
            "Neither Post nor Year is significant at alpha=0.05. "
            "No strong evidence of a systematic trend or post-COVID effect in this model."
        )

    # Save results
    results_rows = [
        {"term": "Post",         "coef": post_coef,  "ci_lo": post_ci_lo, "ci_hi": post_ci_hi, "p_value": post_p},
        {"term": "Year (trend)", "coef": year_coef,  "ci_lo": conf.loc["Year", 0] if "Year" in conf.index else np.nan,
                                                      "ci_hi": conf.loc["Year", 1] if "Year" in conf.index else np.nan,
                                                      "p_value": year_p},
        {"term": "R-squared",    "coef": model.rsquared, "ci_lo": np.nan, "ci_hi": np.nan, "p_value": np.nan},
        {"term": "N (obs)",      "coef": int(model.nobs), "ci_lo": np.nan, "ci_hi": np.nan, "p_value": np.nan},
    ]

    print("\n[3] Sensitivity analysis: symmetric windows (2017-2019 vs 2021-2023) ...")
    sym_result, D_sym = sensitivity_symmetric_window()

    print("\n" + "=" * 60)
    print("PHASE 4 CHECKPOINT")
    print("=" * 60)
    print(f"\n  Model: AQI ~ Post + Year + C(State)")
    print(f"  N observations : {int(model.nobs):,}")
    print(f"  R-squared      : {model.rsquared:.4f}")
    print(f"\n  Key coefficients:")
    print(f"  {'Term':<20}  {'Coef':>8}  {'95% CI':>18}  {'p-value':>8}")
    print(f"  {'-'*20}  {'-'*8}  {'-'*18}  {'-'*8}")
    print(f"  {'Post':<20}  {post_coef:>8.4f}  [{post_ci_lo:>7.4f}, {post_ci_hi:>7.4f}]  {post_p:>8.4f}")
    print(f"  {'Year (trend)':<20}  {year_coef:>8.4f}  "
          f"[{conf.loc['Year',0] if 'Year' in conf.index else float('nan'):>7.4f}, "
          f"{conf.loc['Year',1] if 'Year' in conf.index else float('nan'):>7.4f}]  {year_p:>8.4f}")

    print(f"\n  Interpretation: {interpretation}")

    if sym_result:
        print(f"\n  Sensitivity (symmetric 2017-2019 vs 2021-2023):")
        print(f"    n={sym_result['n']}, mean D={sym_result['mean_D']:.4f}, "
              f"t={sym_result['t_stat']:.4f}, p={sym_result['p_value']:.4f} "
              f"-> {'direction holds' if sym_result['p_value'] < 0.05 else 'NOT significant -- direction weaker on symmetric window'}")
    else:
        print("  [WARN] Symmetric-window sensitivity could not be computed (insufficient data).")

    pd.DataFrame(results_rows).to_csv(OUT_TABLES / "regression_results.csv", index=False)
    print(f"\n  Saved: {OUT_TABLES / 'regression_results.csv'}")
    print("\nNext step: python src/05_distribution.py")


if __name__ == "__main__":
    main()
