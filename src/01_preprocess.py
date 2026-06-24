"""
01_preprocess.py -- Load raw station CSVs, compute AQI, apply temporal filter,
                    enforce station validity, emit cleaning audit.

Outputs:
  outputs/tables/monthly_station_aqi.csv   -- (station_code, year, month, period, aqi)
  outputs/tables/cleaning_summary.csv      -- row counts at each pipeline stage
  data/column_map.md                       -- only if column names differ (then script exits)

Run after 00_download.py:
    python src/01_preprocess.py
"""

import pathlib
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_STATIONS = ROOT / "data" / "stations"
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# CPCB AQI breakpoint table  (Appendix Table 6 from the CPCB AQI manual)
# Each entry: list of (C_low, C_high, I_low, I_high) tuples
# ---------------------------------------------------------------------------
BREAKPOINTS = {
    "PM2.5": [
        (0,   30,   0,  50),
        (30,  60,  51, 100),
        (60,  90, 101, 200),
        (90, 120, 201, 300),
        (120, 250, 301, 400),
        (250, 500, 401, 500),
    ],
    "PM10": [
        (0,    50,   0,  50),
        (50,  100,  51, 100),
        (100, 250, 101, 200),
        (250, 350, 201, 300),
        (350, 430, 301, 400),
        (430, 600, 401, 500),
    ],
    "NO2": [
        (0,   40,   0,  50),
        (40,  80,  51, 100),
        (80, 180, 101, 200),
        (180, 280, 201, 300),
        (280, 400, 301, 400),
        (400, 800, 401, 500),
    ],
    "SO2": [
        (0,   40,   0,  50),
        (40,  80,  51, 100),
        (80, 380, 101, 200),
        (380, 800, 201, 300),
        (800, 1600, 301, 400),
        (1600, 2400, 401, 500),
    ],
    "CO": [
        (0,    1.0,   0,  50),
        (1.0,  2.0,  51, 100),
        (2.0, 10.0, 101, 200),
        (10.0, 17.0, 201, 300),
        (17.0, 34.0, 301, 400),
        (34.0, 50.0, 401, 500),
    ],
    "O3": [
        (0,   50,   0,  50),
        (50, 100,  51, 100),
        (100, 168, 101, 200),
        (168, 208, 201, 300),
        (208, 748, 301, 400),
        (748, 1000, 401, 500),
    ],
    "NH3": [
        (0,   200,   0,  50),
        (200, 400,  51, 100),
        (400, 800, 101, 200),
        (800, 1200, 201, 300),
        (1200, 1800, 301, 400),
        (1800, 2400, 401, 500),
    ],
}

POLLUTANTS = list(BREAKPOINTS.keys())

# Column name aliases: maps possible raw names -> canonical names
COL_ALIASES = {
    "pm2.5":    "PM2.5",
    "pm25":     "PM2.5",
    "pm 2.5":   "PM2.5",
    "pm10":     "PM10",
    "pm 10":    "PM10",
    "no2":      "NO2",
    "so2":      "SO2",
    "co":       "CO",
    "o3":       "O3",
    "ozone":    "O3",
    "nh3":      "NH3",
    # timestamp variants
    "timestamp":  "Timestamp",
    "datetime":   "Timestamp",
    "date/time":  "Timestamp",
    "date_time":  "Timestamp",
    "time":       "Timestamp",
}


# ---------------------------------------------------------------------------
# Sub-index computation
# ---------------------------------------------------------------------------

def concentration_to_subindex(C, pollutant):
    """Scalar version (used only in unit checks). Returns NaN for invalid input."""
    if C is None or (isinstance(C, float) and np.isnan(C)):
        return np.nan
    if C < 0:
        return np.nan
    bps = BREAKPOINTS[pollutant]
    for C_lo, C_hi, I_lo, I_hi in bps:
        if C_lo <= C <= C_hi:
            return I_lo + (C - C_lo) * (I_hi - I_lo) / (C_hi - C_lo)
    return 500.0


def vectorized_subindex(series, pollutant):
    """Vectorized sub-index computation for an entire column at once."""
    C = pd.to_numeric(series, errors="coerce").values
    result = np.full(len(C), np.nan)
    for C_lo, C_hi, I_lo, I_hi in BREAKPOINTS[pollutant]:
        mask = np.isfinite(C) & (C >= C_lo) & (C <= C_hi)
        result[mask] = I_lo + (C[mask] - C_lo) * (I_hi - I_lo) / (C_hi - C_lo)
    above = np.isfinite(C) & (C > BREAKPOINTS[pollutant][-1][1])
    result[above] = 500.0
    neg = np.isfinite(C) & (C < 0)
    result[neg] = np.nan
    return result


def compute_aqi_vectorized(df):
    """Compute hourly AQI for all rows at once.

    AQI = max(sub-indices); NaN if fewer than 3 valid sub-indices.
    No row-by-row Python loop -- ~100x faster than df.apply.
    """
    si_cols = []
    for p in POLLUTANTS:
        if p in df.columns:
            col = f"_si_{p}"
            df[col] = vectorized_subindex(df[p], p)
            si_cols.append(col)
    si_df = df[si_cols]
    valid_count = si_df.notna().sum(axis=1)
    aqi = si_df.max(axis=1)
    aqi[valid_count < 3] = np.nan
    df.drop(columns=si_cols, inplace=True)
    return aqi


# ---------------------------------------------------------------------------
# Inline unit assertions (hand-verified)
# ---------------------------------------------------------------------------

def _run_unit_checks():
    # PM2.5 = 45 ug/m3  -> sub-index should be 75  (midpoint of 30-60 -> 51-100)
    si = concentration_to_subindex(45, "PM2.5")
    expected = 51 + (45 - 30) * (100 - 51) / (60 - 30)
    assert abs(si - expected) < 0.01, f"PM2.5 sub-index check failed: {si} != {expected}"

    # CO = 5 mg/m3  -> sub-index in bracket (2-10 -> 101-200)
    si_co = concentration_to_subindex(5.0, "CO")
    expected_co = 101 + (5.0 - 2.0) * (200 - 101) / (10.0 - 2.0)
    assert abs(si_co - expected_co) < 0.01, f"CO sub-index check failed: {si_co} != {expected_co}"

    # Negative input -> NaN
    assert np.isnan(concentration_to_subindex(-1.0, "SO2")), "Negative input should return NaN"

    print("  [[OK]] Unit checks passed: PM2.5 sub-index, CO sub-index, negative-input guard")


# ---------------------------------------------------------------------------
# Column validation + mapping
# ---------------------------------------------------------------------------

def normalise_columns(df):
    """Lowercase and strip column names, apply aliases, return renamed df."""
    rename = {}
    for col in df.columns:
        normalised = col.strip().lower()
        if normalised in COL_ALIASES:
            rename[col] = COL_ALIASES[normalised]
    return df.rename(columns=rename)


def validate_columns(df, station_csv_path):
    """Check that required columns are present after normalisation.

    If any are missing, write data/column_map.md and exit.
    """
    required = {"Timestamp"} | set(POLLUTANTS)
    present = set(df.columns)
    missing = required - present
    if not missing:
        return df  # all good

    col_map_path = ROOT / "data" / "column_map.md"
    lines = [
        "# Column Map -- Action Required\n",
        "The following required columns were **not found** in the station CSV files.\n",
        "Please map the raw column names below and update `COL_ALIASES` in `src/01_preprocess.py`.\n\n",
        "## Missing columns\n\n",
        "| Required | Found in CSV (closest match?) |\n",
        "|----------|-------------------------------|\n",
    ]
    for col in sorted(missing):
        lines.append(f"| `{col}` | ??? |\n")
    lines += [
        "\n## Raw columns found in sample CSV\n\n",
        "```\n",
        "\n".join(sorted(present)),
        "\n```\n",
        f"\nSample file: `{station_csv_path}`\n",
    ]
    col_map_path.write_text("".join(lines), encoding="utf-8")
    print(f"\n[!] Missing columns: {sorted(missing)}")
    print(f"    Column map written to {col_map_path}")
    print("    Please edit COL_ALIASES in src/01_preprocess.py and re-run.")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Per-station processing (stream to avoid memory overflow on 546 CSVs)
# ---------------------------------------------------------------------------

def process_one_station(csv_path):
    """Load one station CSV, compute AQI, aggregate to monthly. Returns (DataFrame|None, error|None)."""
    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception as e:
        return None, f"read error: {e}"

    df = normalise_columns(df)
    df["station_code"] = csv_path.stem.upper()

    if "Timestamp" not in df.columns:
        return None, "no Timestamp column after normalisation"

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    if df.empty:
        return None, "all timestamps unparseable"

    df["year"]  = df["Timestamp"].dt.year
    df["month"] = df["Timestamp"].dt.month

    df = df[df["year"] != 2020]
    df["period"] = np.where(df["year"] <= 2019, "pre",
                   np.where(df["year"] >= 2021, "post", None))
    df = df.dropna(subset=["period"])
    if df.empty:
        return None, "no data outside 2020"

    pollutant_cols = [p for p in POLLUTANTS if p in df.columns]
    if not pollutant_cols:
        return None, "no pollutant columns found"
    df = df.dropna(subset=pollutant_cols, how="all")
    if df.empty:
        return None, "all rows NaN for every pollutant"

    df["aqi"] = compute_aqi_vectorized(df)
    df = df.dropna(subset=["aqi"])
    if df.empty:
        return None, "no rows with >=3 valid sub-indices"

    monthly = (
        df.groupby(["station_code", "year", "month", "period"], observed=True)["aqi"]
        .mean()
        .reset_index()
        .rename(columns={"aqi": "monthly_aqi"})
    )
    return monthly, None


# ---------------------------------------------------------------------------
# Cleaning pipeline with audit log
# ---------------------------------------------------------------------------

def run_pipeline():
    csv_files = sorted(DATA_STATIONS.rglob("*.csv"))
    csv_files = [f for f in csv_files if f.name.lower() != "stations.csv"]

    if not csv_files:
        print(f"\n[!] No CSV files found under {DATA_STATIONS}")
        print("    Run  python src/00_download.py  first.")
        sys.exit(1)

    n_files = len(csv_files)
    print(f"  Found {n_files} station CSVs")

    # Validate columns on the first file before processing
    sample = pd.read_csv(csv_files[0], nrows=5)
    sample = normalise_columns(sample)
    validate_columns(sample, csv_files[0])

    cleaning_log = []
    raw_rows_total = 0
    skipped = 0
    monthly_frames = []

    print(f"\n--- Stage: Stream-process stations ---")
    for i, csv_path in enumerate(csv_files):
        if (i + 1) % 50 == 0:
            print(f"    Processed {i+1}/{n_files} stations ...")

        try:
            raw_count = sum(1 for _ in open(csv_path, encoding="utf-8", errors="replace")) - 1
        except Exception:
            raw_count = 0
        raw_rows_total += max(raw_count, 0)

        result, err = process_one_station(csv_path)
        if result is None:
            skipped += 1
            continue
        monthly_frames.append(result)

    cleaning_log.append({"stage": "raw_rows_estimated",  "rows": raw_rows_total})
    cleaning_log.append({"stage": "stations_skipped",    "rows": skipped})
    cleaning_log.append({"stage": "stations_processed",  "rows": n_files - skipped})

    if not monthly_frames:
        print("[!] No stations produced valid monthly AQI data.")
        sys.exit(1)

    print(f"\n--- Stage: Combine monthly data ---")
    monthly = pd.concat(monthly_frames, ignore_index=True)
    cleaning_log.append({"stage": "monthly_rows_combined", "rows": len(monthly)})
    print(f"    Monthly rows total: {len(monthly):,}")

    print("\n--- Stage: Station validity filter (paired design) ---")
    periods_per_station = monthly.groupby("station_code")["period"].nunique()
    valid_stations = periods_per_station[periods_per_station == 2].index
    monthly = monthly[monthly["station_code"].isin(valid_stations)].copy()
    cleaning_log.append({"stage": "after_station_validity_filter", "rows": len(monthly)})
    print(f"    Rows after paired-station filter: {len(monthly):,}")

    return monthly, cleaning_log, n_files


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Phase 1 -- AQI Computation & Cleaning Audit")
    print("=" * 60)

    print("\n[1] Running unit checks ...")
    _run_unit_checks()

    print("\n[2] Running cleaning pipeline ...")
    monthly, cleaning_log, n_station_files = run_pipeline()

    # Save outputs
    out_aqi = OUT_TABLES / "monthly_station_aqi.csv"
    monthly.to_csv(out_aqi, index=False)
    print(f"\n  Saved: {out_aqi}")

    cleaning_df = pd.DataFrame(cleaning_log)
    out_clean = OUT_TABLES / "cleaning_summary.csv"
    cleaning_df.to_csv(out_clean, index=False)
    print(f"  Saved: {out_clean}")

    # Join station metadata to get state_code
    stations_meta = pd.read_csv(ROOT / "data" / "stations.csv")
    monthly_meta = monthly.merge(
        stations_meta[["station_code", "city", "state_code"]],
        on="station_code", how="left"
    )
    missing_meta = monthly_meta["state_code"].isna().sum()
    if missing_meta:
        print(f"\n  [WARN] {missing_meta:,} rows have no station metadata match.")

    n_valid_stations = monthly["station_code"].nunique()
    n_states = monthly_meta["state_code"].dropna().nunique()

    # Check 2020 is absent
    assert 2020 not in monthly["year"].values, "2020 data found -- temporal filter failed!"

    print("\n" + "=" * 60)
    print("PHASE 1 CHECKPOINT")
    print("=" * 60)
    print(f"\n  Station CSV files loaded   : {n_station_files}")
    print(f"  Valid stations (paired)    : {n_valid_stations}")
    print(f"  States represented         : {n_states}")
    print(f"  2020 excluded              : [OK]")

    print("\n  Cleaning summary:")
    print(f"  {'Stage':<45}  {'Rows':>10}")
    print(f"  {'-'*45}  {'-'*10}")
    for _, row in cleaning_df.iterrows():
        print(f"  {row['stage']:<45}  {row['rows']:>10,}")

    print("\n  Spot-check AQI values (unit assertions above):")
    print("    PM2.5=45 ug/m3  -> sub-index =", round(concentration_to_subindex(45, "PM2.5"), 2))
    print("    CO=5 mg/m3      -> sub-index =", round(concentration_to_subindex(5.0, "CO"), 2))
    print("    SO2=-1 ug/m3    -> sub-index = NaN (negative input guard)")

    print(f"\n  Output: {OUT_TABLES / 'monthly_station_aqi.csv'}")
    print(f"  Output: {OUT_TABLES / 'cleaning_summary.csv'}")
    print("\nNext step: python src/02_aggregate.py")


if __name__ == "__main__":
    main()
