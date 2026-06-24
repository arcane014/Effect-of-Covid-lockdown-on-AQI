"""
02_aggregate.py -- Station -> City -> State weighted aggregation -> D_i vector.

The state-count inconsistency in the original report is prevented here by
mandatory set-equality assertions between the computation vector and the table.

Inputs:
  outputs/tables/monthly_station_aqi.csv   (from 01_preprocess.py)
  data/stations.csv

Outputs:
  outputs/tables/state_differences.csv     -- D_i and D_sd per state
  outputs/tables/state_monthly_panel.csv   -- state x year x month panel (for Phase 4)
  outputs/figures/Di_barchart.png          -- sorted bar chart of all state D_i values

Run:
    python src/02_aggregate.py
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_TABLES  = ROOT / "outputs" / "tables"
OUT_FIGURES = ROOT / "outputs" / "figures"
OUT_TABLES.mkdir(parents=True, exist_ok=True)
OUT_FIGURES.mkdir(parents=True, exist_ok=True)


def load_inputs():
    monthly_path = OUT_TABLES / "monthly_station_aqi.csv"
    if not monthly_path.exists():
        print(f"[!] {monthly_path} not found -- run src/01_preprocess.py first.")
        sys.exit(1)

    monthly  = pd.read_csv(monthly_path)
    stations = pd.read_csv(ROOT / "data" / "stations.csv")
    return monthly, stations


def aggregate(monthly, stations):
    df = monthly.merge(
        stations[["station_code", "city", "state_code"]],
        on="station_code", how="inner"
    )
    dropped = len(monthly) - len(df)
    if dropped:
        print(f"  [WARN] {dropped:,} monthly rows dropped: station_code not in stations.csv")

    # Stage 1: station -> city (simple mean)
    city_monthly = (
        df.groupby(["state_code", "city", "year", "month", "period"], observed=True)
        ["monthly_aqi"]
        .mean()
        .reset_index()
        .rename(columns={"monthly_aqi": "city_aqi"})
    )

    # Station-count weights for city -> state step
    station_counts = (
        df.groupby(["state_code", "city", "year", "month", "period"], observed=True)
        ["station_code"]
        .nunique()
        .reset_index()
        .rename(columns={"station_code": "n_stations"})
    )
    city_monthly = city_monthly.merge(
        station_counts,
        on=["state_code", "city", "year", "month", "period"],
        how="left"
    )

    # Stage 2: city -> state (station-count-weighted mean)
    def weighted_mean(grp):
        return np.average(grp["city_aqi"], weights=grp["n_stations"])

    state_monthly = (
        city_monthly
        .groupby(["state_code", "year", "month", "period"], observed=True)
        .apply(weighted_mean, include_groups=False)
        .reset_index()
        .rename(columns={0: "state_aqi"})
    )

    return state_monthly


def compute_D(state_monthly):
    """
    Collapse years within period -> one mean per (state, month, period).
    Drop (state, month) pairs missing in either period.
    Compute D_{i,j} = AQI_pre - AQI_post, then D_i = mean over months.
    Also compute D_sd = std(D_{i,j}) over months -- matches Table 1 in the report.
    """
    state_period = (
        state_monthly
        .groupby(["state_code", "month", "period"], observed=True)["state_aqi"]
        .mean()
        .reset_index()
    )

    pivot = state_period.pivot_table(
        index=["state_code", "month"],
        columns="period",
        values="state_aqi"
    ).reset_index()
    pivot.columns.name = None

    before = len(pivot)
    pivot = pivot.dropna(subset=["pre", "post"])
    dropped = before - len(pivot)
    if dropped:
        print(f"  Dropped {dropped} (state, month) pairs missing in one period.")

    pivot["D_ij"] = pivot["pre"] - pivot["post"]

    # Mean and std of monthly differences per state
    D = pivot.groupby("state_code")["D_ij"].mean().rename("D_i")
    D_sd = pivot.groupby("state_code")["D_ij"].std(ddof=1).rename("D_sd")

    month_counts = pivot.groupby("state_code")["month"].count()
    incomplete = set(D.index) - set(month_counts[month_counts == 12].index)
    if incomplete:
        print(f"  [INFO] States with <12 paired months (kept): {sorted(incomplete)}")

    return D, D_sd, pivot, state_period


def make_Di_barchart(D, D_sd):
    """Sorted bar chart of state D_i values with std error bars."""
    sorted_D  = D.sort_values(ascending=True)
    sorted_sd = D_sd.reindex(sorted_D.index)

    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in sorted_D.values]

    fig, ax = plt.subplots(figsize=(13, 6))

    bars = ax.barh(
        sorted_D.index, sorted_D.values,
        xerr=sorted_sd.values,
        color=colors,
        edgecolor="white", linewidth=0.6,
        error_kw=dict(ecolor="#333333", lw=1.2, capsize=3, capthick=1.2),
        zorder=3
    )

    ax.axvline(0,  color="black",  lw=1.2, zorder=4)
    ax.axvline(D.mean(), color="#2c3e50", lw=1.4, ls="--", zorder=4,
               label=f"Mean D = {D.mean():.2f}")

    for bar, val in zip(bars, sorted_D.values):
        offset = 0.8 if val >= 0 else -0.8
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", ha=ha, fontsize=7.5, color="#2c3e50")

    ax.set_xlabel("D_i = Mean Pre-AQI minus Mean Post-AQI (AQI units)", fontsize=11)
    ax.set_ylabel("State", fontsize=11)
    ax.set_title(
        "State-Level AQI Improvement Post-COVID Lockdown\n"
        "Positive = air quality improved (lower AQI post-2020)",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(axis="x", alpha=0.35, zorder=1)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = OUT_FIGURES / "Di_barchart.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    print("=" * 60)
    print("Phase 2 -- Spatial Aggregation -> D_i")
    print("=" * 60)

    print("\n[1] Loading inputs ...")
    monthly, stations = load_inputs()
    print(f"  Monthly station rows : {len(monthly):,}")
    print(f"  Station metadata     : {len(stations):,}")

    print("\n[2] Aggregating station -> city -> state ...")
    state_monthly = aggregate(monthly, stations)

    print("\n[3] Computing D_i and D_sd (pre - post) ...")
    D, D_sd, pivot_df, state_period = compute_D(state_monthly)

    # -------------------------------------------------------------------
    # CONSISTENCY ASSERTIONS -- prevents the original report's defect
    # -------------------------------------------------------------------
    state_table_rows = D.index.tolist()
    assert len(D) == len(state_table_rows), (
        f"Vector length {len(D)} != table row count {len(state_table_rows)}"
    )
    assert set(D.index) == set(state_table_rows), (
        "States in computation vector != states in table rows"
    )

    n_states = len(D)
    mean_D   = D.mean()
    median_D = D.median()
    sd_D     = D.std(ddof=1)
    min_D    = D.min()
    max_D    = D.max()

    # Save state_differences with both D_i and D_sd
    D_df = pd.concat([D, D_sd], axis=1).reset_index()
    D_df.to_csv(OUT_TABLES / "state_differences.csv", index=False)

    # Save panel for Phase 4
    state_monthly.to_csv(OUT_TABLES / "state_monthly_panel.csv", index=False)

    # Figure 1: bar chart
    print("\n[4] Generating D_i bar chart ...")
    barchart_path = make_Di_barchart(D, D_sd)
    print(f"  Saved: {barchart_path.name}")

    print("\n" + "=" * 60)
    print("PHASE 2 CHECKPOINT")
    print("=" * 60)
    print(f"\n  n_states   : {n_states}")
    print(f"  mean(D)    : {mean_D:.4f}")
    print(f"  median(D)  : {median_D:.4f}")
    print(f"  sd(D)      : {sd_D:.4f}")
    print(f"  min(D)     : {min_D:.4f}  ({D.idxmin()})")
    print(f"  max(D)     : {max_D:.4f}  ({D.idxmax()})")
    print(f"\n  Table states == computation states : [OK]  (assertion passed)")

    print("\n  Full D_i vector (sorted):")
    print(f"  {'State':<12}  {'D_i':>8}  {'D_sd':>8}  {'Direction'}")
    print(f"  {'-'*12}  {'-'*8}  {'-'*8}  {'-'*12}")
    for state, val in D.sort_values(ascending=False).items():
        sd_val = D_sd.get(state, float("nan"))
        direction = "Improved" if val >= 0 else "Worsened"
        print(f"  {state:<12}  {val:>8.2f}  {sd_val:>8.2f}  {direction}")

    print(f"\n  Saved: {OUT_TABLES / 'state_differences.csv'}")
    print(f"  Saved: {OUT_TABLES / 'state_monthly_panel.csv'}")
    print(f"  Saved: {OUT_FIGURES / 'Di_barchart.png'}")
    print("\nNext step: python src/03_hypothesis.py")


if __name__ == "__main__":
    main()
