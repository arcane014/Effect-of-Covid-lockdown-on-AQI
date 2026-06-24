# Data Directory

## Source

Kaggle dataset: **Indian AQI Stations** by omsandeeppatil  
Slug: `omsandeeppatil/indian-aqi-stations`  
URL: https://www.kaggle.com/datasets/omsandeeppatil/indian-aqi-stations

Covers ~553 CPCB monitoring stations across India, 2010–2024, hourly readings.

## Files

| File | Description | Status |
|------|-------------|--------|
| `stations.csv` | 553-station metadata (id, station_code, city, state_code, lat, long, …) | Committed |
| `stations/` | Per-station hourly CSVs organised by state subdirectory | **Download required** |

## How to Download

### Option A — automated (requires Kaggle credentials)

```bash
pip install kagglehub
python src/00_download.py
```

Credentials: place your `kaggle.json` API token at `~/.kaggle/kaggle.json`  
(download from https://www.kaggle.com/settings → API → Create New Token).

### Option B — manual

1. Download the dataset zip from the Kaggle URL above.
2. Unzip so that state subdirectories sit at `data/stations/`:
   ```
   data/stations/
   ├── Andhra-Pradesh/
   │   ├── AP01.csv
   │   └── ...
   ├── Delhi/
   │   ├── DL01.csv
   │   └── ...
   └── ...
   ```

## Expected Columns (per-station CSVs)

`Timestamp, PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene, AQI, AQI_Bucket`

Timestamp format: `DD/MM/YYYY HH:MM:SS`
