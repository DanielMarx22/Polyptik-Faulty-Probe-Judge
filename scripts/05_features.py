"""compute sensor anomaly detection features on the cleaned imos dataset.

for every instrument deployment file (in parallel with dask):
  1. calculate time differentials and rates of change (10-min, 1-hour, 3-hour)
  2. calculate qartod-style spike indicator
  3. calculate consecutive identical values count (stuck/flat-line detector)
  4. compute rolling statistics (mean, std, range, deviation) over 1h, 6h, and 24h
  5. merge with hourly normals (spark baseline) to calculate deviation and z-score
  6. add binary target labels (is_bad, is_flagged)
  7. save as parquet partitioned by site in cs523_data/imos_features/

outputs:
  cs523_data/imos_features/site=<site>/*.parquet
  results/tables/features_summary.csv
"""
import time

import dask
import numpy as np
import pandas as pd

from config import CLEAN_IMOS, DATA, FEATURES_IMOS, TABLES

# global broadcast normals dataframe (loaded once per worker process)
_NORMALS = None


def load_normals():
    global _NORMALS
    if _NORMALS is None:
        path = DATA / "imos_hourly_normals.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Hourly normals not found at {path}. Run 03_spark_summaries.py first.")
        _NORMALS = pd.read_parquet(path)
    return _NORMALS


def compute_features_for_series(df_var, site, normals):
    """compute rolling and climatological features for a single variable time-series."""
    df_var = df_var.sort_values("time").copy()
    val = df_var["value"]
    times = df_var["time"]

    # time step delta in minutes
    dt_min = times.diff().dt.total_seconds() / 60.0

    # rate of change: only valid if reading is ~10 min apart (<= 15 min)
    rate_10min = val.diff()
    rate_10min.loc[dt_min > 15] = np.nan

    # rate over 1 hour (6 steps) and 3 hours (18 steps)
    dt_1h = (times - times.shift(6)).dt.total_seconds() / 60.0
    rate_1h = val - val.shift(6)
    rate_1h.loc[(dt_1h < 50) | (dt_1h > 75)] = np.nan

    dt_3h = (times - times.shift(18)).dt.total_seconds() / 60.0
    rate_3h = val - val.shift(18)
    rate_3h.loc[(dt_3h < 160) | (dt_3h > 200)] = np.nan

    # spike indicator: value[t] - 0.5 * (value[t-1] + value[t+1])
    dt_next = times.diff(-1).abs().dt.total_seconds() / 60.0
    spike = val - 0.5 * (val.shift(1) + val.shift(-1))
    spike.loc[(dt_min > 15) | (dt_next > 15)] = np.nan

    # consecutive identical readings (resets if gap > 15 min or value changes)
    is_diff = (val != val.shift(1)) | (dt_min > 15)
    run_id = is_diff.cumsum()
    consec_count = df_var.groupby(run_id).cumcount()

    # rolling window stats: 1 hour (6 readings), 6 hours (36 readings), 24 hours (144 readings)
    roll_mean_1h = val.rolling(6, min_periods=1).mean()
    roll_std_1h = val.rolling(6, min_periods=2).std().fillna(0)
    roll_range_1h = val.rolling(6, min_periods=1).max() - val.rolling(6, min_periods=1).min()

    roll_mean_6h = val.rolling(36, min_periods=1).mean()
    roll_std_6h = val.rolling(36, min_periods=2).std().fillna(0)
    roll_range_6h = val.rolling(36, min_periods=1).max() - val.rolling(36, min_periods=1).min()

    roll_mean_24h = val.rolling(144, min_periods=1).mean()
    roll_std_24h = val.rolling(144, min_periods=2).std().fillna(0)
    roll_range_24h = val.rolling(144, min_periods=1).max() - val.rolling(144, min_periods=1).min()

    diff_roll_1h = val - roll_mean_1h
    diff_roll_6h = val - roll_mean_6h
    diff_roll_24h = val - roll_mean_24h

    # climatological normals join (local time is utc + 10 hours for gbr)
    local_time = times + pd.Timedelta(hours=10)
    df_var["site"] = site
    df_var["month"] = local_time.dt.month
    df_var["hour"] = local_time.dt.hour

    merged = pd.merge(
        df_var,
        normals[["site", "depth_m", "variable", "month", "hour", "mean", "std"]],
        on=["site", "depth_m", "variable", "month", "hour"],
        how="left",
    )

    norm_diff = merged["value"] - merged["mean"]
    norm_zscore = norm_diff / merged["std"].replace(0, np.nan)
    norm_zscore = norm_zscore.fillna(0)

    # attach computed features
    res = df_var.copy()
    res["rate_10min"] = rate_10min.values
    res["rate_1h"] = rate_1h.values
    res["rate_3h"] = rate_3h.values
    res["spike"] = spike.values
    res["consec_count"] = consec_count.values.astype(np.int32)
    res["roll_mean_1h"] = roll_mean_1h.values
    res["roll_std_1h"] = roll_std_1h.values
    res["roll_range_1h"] = roll_range_1h.values
    res["diff_roll_1h"] = diff_roll_1h.values
    res["roll_mean_6h"] = roll_mean_6h.values
    res["roll_std_6h"] = roll_std_6h.values
    res["roll_range_6h"] = roll_range_6h.values
    res["diff_roll_6h"] = diff_roll_6h.values
    res["roll_mean_24h"] = roll_mean_24h.values
    res["roll_std_24h"] = roll_std_24h.values
    res["roll_range_24h"] = roll_range_24h.values
    res["diff_roll_24h"] = diff_roll_24h.values
    res["norm_diff"] = norm_diff.values
    res["norm_zscore"] = norm_zscore.values

    # target labels
    res["is_bad"] = (res["quality"] == 2).astype(np.int8)
    res["is_flagged"] = (res["quality"] >= 1).astype(np.int8)

    # clean up temporary merge keys
    res = res.drop(columns=["site", "month", "hour"], errors="ignore")
    return res


def process_file(parquet_path):
    """process one clean imos parquet file and write to imos_features."""
    site = parquet_path.parent.name.split("=")[1]
    normals = load_normals()

    try:
        df = pd.read_parquet(parquet_path)
    except Exception as e:
        print(f"Error reading {parquet_path}: {e}")
        return None

    if df.empty:
        return None

    pieces = []
    for var, group in df.groupby("variable"):
        piece = compute_features_for_series(group, site, normals)
        pieces.append(piece)

    out_df = pd.concat(pieces, ignore_index=True)

    out_dir = FEATURES_IMOS / f"site={site}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / parquet_path.name

    out_df.to_parquet(out_path, index=False, coerce_timestamps="us", allow_truncated_timestamps=True)

    return {
        "file": parquet_path.name,
        "site": site,
        "rows": len(out_df),
        "in_water_rows": int(out_df["in_water"].sum()),
        "bad_rows": int(out_df["is_bad"].sum()),
        "flagged_rows": int(out_df["is_flagged"].sum()),
    }


def main():
    normals = load_normals()
    print(f"Loaded {len(normals):,} hourly normals.")

    files = sorted(CLEAN_IMOS.glob("site=*/*.parquet"))
    print(f"Found {len(files)} clean IMOS parquet files.")

    t0 = time.time()
    tasks = [dask.delayed(process_file)(f) for f in files]
    results = dask.compute(*tasks, scheduler="processes")
    elapsed = time.time() - t0
    print(f"Computed features for {len(files)} files in {elapsed:.1f} s ({elapsed / 60:.1f} min)")

    valid_results = [r for r in results if r]
    summary_df = pd.DataFrame(valid_results)

    TABLES.mkdir(parents=True, exist_ok=True)
    summary_path = TABLES / "features_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n--- Summary by Site ---")
    site_agg = summary_df.groupby("site").agg(
        files=("file", "count"),
        total_rows=("rows", "sum"),
        in_water_rows=("in_water_rows", "sum"),
        bad_rows=("bad_rows", "sum"),
        flagged_rows=("flagged_rows", "sum"),
    )
    site_agg["pct_bad"] = (site_agg["bad_rows"] / site_agg["total_rows"] * 100).round(2)
    site_agg["pct_flagged"] = (site_agg["flagged_rows"] / site_agg["total_rows"] * 100).round(2)
    print(site_agg.to_string())

    print(f"\nTotal rows processed: {summary_df['rows'].sum():,}")
    print(f"Total bad rows: {summary_df['bad_rows'].sum():,}")
    print(f"Total flagged rows: {summary_df['flagged_rows'].sum():,}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
