# Effect of COVID-19 Lockdown on India's Air Quality

A clean, reproducible statistical inference study: did India's 2020 COVID-19 lockdown
produce a *lasting* improvement in air quality?

**Research question:** Pre-COVID (<=2019) vs post-COVID (>=2021) AQI across Indian states,
with 2020 excluded to avoid conflating the acute lockdown shock with lasting change.

---

## Headline Results

| Finding | Value |
|---------|-------|
| States analysed (n) | 20 |
| Mean AQI improvement D (pre - post) | 10.06 AQI units |
| 95% CI on mean D | [1.74, 18.39] |
| One-sample t-test | t = 2.531, p = 0.0102 |
| Wilcoxon signed-rank | W = 166, p = 0.0107 |
| Permutation test (B=10,000, seed=42) | p = 0.0096 |
| Cohen's d | 0.566 (medium-large) |
| Trend-controlled OLS (Post coeff) | -51.89 (p < 0.0001) |
| Symmetric-window check (2017-19 vs 2021-23) | mean D = 15.84, t = 4.74 (p = 0.0001) |

**Interpretation:** All three primary hypothesis tests agree at alpha = 0.05: post-lockdown
mean AQI is significantly lower than pre-lockdown mean AQI across India's 20 states.
The effect survives trend control (Phase 4 regression) and a symmetric window
sensitivity check (Phase 4), giving moderate confidence the improvement is real and
not an artefact of a background trend or asymmetric time windows.

The largest improvement was in Jharkhand (D = +51.13 AQI units). 13 of 20 states improved;
7 states showed deterioration (PB, AS, OR, KL, GJ, TG, DL), with Delhi the most extreme
at D = -26.86 AQI units, likely reflecting its exceptionally dense traffic and industry recovery.

---

## How to Reproduce

```
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download raw data  (needs ~/.kaggle/kaggle.json)
python src/00_download.py

# 3. Run pipeline in order
python src/01_preprocess.py    # AQI computation + cleaning audit
python src/02_aggregate.py     # State-level D_i differences
python src/03_hypothesis.py    # Hypothesis tests
python src/04_regression.py    # Trend-controlled regression
python src/05_distribution.py  # Distribution fitting

# Outputs: outputs/tables/*.csv  and  outputs/figures/*.png
```

**Requirements:** Python 3.10+, packages pinned in `requirements.txt`.
Kaggle credentials at `~/.kaggle/kaggle.json` are needed for `00_download.py`.
All subsequent scripts are self-contained and read from `outputs/tables/`.

---

## Repository Layout

```
covid-aqi-inference/
+-- README.md
+-- requirements.txt
+-- data/
|   +-- stations.csv           station metadata (553 rows)
|   +-- stations/              per-station hourly CSVs (547 files, ~1.9 GB)
|   \-- .gitignore             excludes stations/ and large files
+-- src/
|   +-- 00_download.py         kagglehub download -> data/stations/
|   +-- 01_preprocess.py       CPCB AQI computation + cleaning audit
|   +-- 02_aggregate.py        station -> city -> state aggregation; D_i vector
|   +-- 03_hypothesis.py       t-test, Wilcoxon, permutation, Cohen's d
|   +-- 04_regression.py       OLS Post + Year + C(State); sensitivity check
|   \-- 05_distribution.py     Exponential vs Gamma MLE/UMVUE, AIC/BIC, Q-Q
+-- outputs/
|   +-- tables/                CSV results from each phase
|   \-- figures/               Di_barchart, D_diagnostic, permutation_null_dist, qqplot_* (7 PNGs)
\-- notebooks/
    \-- walkthrough.ipynb      optional narrative walkthrough
```

---

## Pipeline Summary

| Phase | Script | Input | Output |
|-------|--------|-------|--------|
| 1 | `01_preprocess.py` | `data/stations/*.csv` | `monthly_station_aqi.csv`, `cleaning_summary.csv` |
| 2 | `02_aggregate.py` | `monthly_station_aqi.csv` | `state_differences.csv`, `state_monthly_panel.csv` |
| 3 | `03_hypothesis.py` | `state_differences.csv` | `hypothesis_results.csv` |
| 4 | `04_regression.py` | `state_monthly_panel.csv` | `regression_results.csv` |
| 5 | `05_distribution.py` | `data/stations/*.csv` | `distribution_results.csv`, `qqplot_*.png` |

**Phase 1 cleaning audit (546 station CSVs):**
- Raw rows estimated: ~71.9 million
- Valid stations (data in both pre and post periods): 195
- States with paired station coverage: 20

---

## Known Defects Corrected vs Original Report

| # | Original defect | This rebuild |
|---|-----------------|--------------|
| 1 | 19-state table / 20-state computation mismatch | Single inclusion rule applied once; mandatory `assert set(D.index) == set(table_rows)` in Phase 2 |
| 2 | Causal claim without trend control | Phase 4 OLS with `AQI ~ Post + Year + C(State)`; Post coeff = -51.89 (p<0.0001) after trend removal |
| 3 | Blanket "Gamma wins" distribution claim | AIC/BIC and Q-Q R-values printed per pollutant; verdict derived from numbers -- PM2.5 and NO2 favour Exponential on R2 |
| 4 | No data-cleaning audit | `outputs/tables/cleaning_summary.csv` emitted by Phase 1 with row counts at every filter step |

---

## Distribution Fitting Summary (Phase 5)

Monthly-mean concentrations fitted to Exponential and Gamma models per pollutant per period.
Only the 195 valid (paired) stations are used, consistent with the AQI analysis.

| Pollutant | Period | n | x_bar | lambda_MLE | gamma_alpha | R2_exp | R2_gamma | Verdict |
|-----------|--------|---|-------|-----------|-------------|--------|----------|---------|
| PM2.5 | pre | 4711 | 83.40 | 0.01199 | 1.975 | 0.9855 | 0.9803 | Exponential >= Gamma (R2) |
| PM2.5 | post | 8927 | 62.89 | 0.01590 | 2.128 | 0.9907 | 0.9755 | Exponential >= Gamma (R2) |
| PM10 | pre | 3496 | 156.25 | 0.00640 | 2.538 | 0.9644 | 0.9930 | Gamma better (AIC + R2) |
| PM10 | post | 8621 | 134.59 | 0.00743 | 2.696 | 0.9724 | 0.9953 | Gamma better (AIC + R2) |
| NO2 | pre | 5900 | 34.34 | 0.02912 | 1.978 | 0.9968 | 0.9897 | Exponential >= Gamma (R2) |
| NO2 | post | 8976 | 28.30 | 0.03534 | 1.875 | 0.9251 | 0.9023 | Exponential >= Gamma (R2) |
| SO2 | pre | 5554 | 13.19 | 0.07584 | 1.556 | 0.9156 | 0.8812 | Exponential >= Gamma (R2) |
| SO2 | post | 8619 | 13.07 | 0.07650 | 2.469 | 0.9811 | 0.9549 | Exponential >= Gamma (R2) |
| CO | pre | 5602 | 3.79 | 0.26401 | 0.597 | 0.8075 | 0.8581 | Gamma better (AIC + R2) |
| CO | post | 8837 | 0.96 | 1.04051 | 3.149 | 0.9853 | 0.9888 | Gamma better (AIC + R2) |
| O3 | pre | 5267 | 35.98 | 0.02779 | 2.100 | 0.9302 | 0.9082 | Exponential >= Gamma (R2) |
| O3 | post | 8788 | 30.91 | 0.03236 | 2.865 | 0.9531 | 0.9972 | Gamma better (AIC + R2) |
| NH3 | pre | 3289 | 30.24 | 0.03307 | 1.714 | 0.9789 | 0.9668 | Exponential >= Gamma (R2) |
| NH3 | post | 7605 | 28.06 | 0.03563 | 1.606 | 0.9913 | 0.9972 | Gamma better (AIC + R2) |

All 7 pollutants show lambda_MLE increasing from pre to post (lower mean concentration post-COVID).
The CO shape parameter shifts from alpha=0.597 (monotone-decreasing, spike-driven) to alpha=3.149
(interior mode, more sustained emissions) -- the most striking distributional change.

> NOTE: With large autocorrelated n the LRT rejects alpha=1 almost mechanically. Always
> read LRT results alongside AIC/BIC and Q-Q R-values.

---

## Limitations

- **Asymmetric windows:** pre-window spans up to 10 years (2010-2019), post spans 4 years
  (2021-2024). The regression (Phase 4) partially corrects for this via a year trend, and
  the symmetric-window sensitivity check (2017-2019 vs 2021-2023) confirms the direction
  holds. However the design remains observational.
- **No meteorological controls:** temperature, wind speed, and rainfall confound AQI;
  none are modelled. A post-lockdown monsoon anomaly could partially explain the finding.
- **State-independence assumption:** spatial autocorrelation between neighbouring states
  is ignored in the t-test and permutation test.
- **Pseudoreplication in LRT:** monthly means are autocorrelated within station and year;
  the inflated effective n drives very small LRT p-values. Use AIC/BIC and Q-Q R2 as the
  primary fit criteria.
- **Observational study:** the comparison shows association, not causation. The regression
  controls for a linear time trend but cannot rule out unmeasured confounders (policy
  changes, industrial shifts, vehicle fleet turnover).
