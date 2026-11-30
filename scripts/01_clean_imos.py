"""clean the imos netcdf files into one tidy parquet dataset.

for every file (in parallel with dask):
  1. read temp / psal / ph and their quality flags with xarray
  2. map the flags to one scheme: good / suspect / bad / unchecked
  3. mark readings taken outside the deployment window (instrument on deck)
  4. average into 10-minute readings (same rate as a neptune apex)
  5. add the units an aquarium controller uses (deg f, specific gravity)
  6. save as parquet, one file per netcdf file, in folders by site

output is "long" format: one row per (time, variable), so every variable keeps
its own flag.
"""
import re
import time

import dask
import gsw
import numpy as np
import pandas as pd
import xarray as xr

from config import CLEAN_IMOS, RAW_IMOS, TABLES

# quality labels used everywhere in the project
UNCHECKED, GOOD, SUSPECT, BAD = -1, 0, 1, 2

# mooring files use the imos scheme: 0 = no qc done, 1 good, 2 probably good,
# 3 probably bad, 4 bad, 9 missing.
IMOS_FLAGS = {0: UNCHECKED, 1: GOOD, 2: GOOD, 3: SUSPECT, 4: BAD, 9: UNCHECKED}
# the ph mooring uses the woce scheme: 2 good, 3 questionable, 4 bad.
WOCE_FLAGS = {1: UNCHECKED, 2: GOOD, 3: SUSPECT, 4: BAD, 9: UNCHECKED}

# netcdf variable name -> cleaned variable name
VARIABLES = {"TEMP": "temp", "PSAL": "salinity", "pHt": "ph"}


def to_sg(psal):
    """practical salinity -> specific gravity at 25 c (what reef keepers read).

    35 psu comes out at about 1.0264, matching the hobby rule of thumb.
    """
    sa = psal * 35.16504 / 35.0               # good enough for open-ocean water
    return gsw.rho(sa, 25.0, 0) / 997.05      # pure water at 25 c = 997.05 kg/m3


def file_info(path):
    """pull site / deployment / instrument out of the imos file name."""
    name = path.name
    site = path.parts[-3]
    # e.g. ..._gbrhis-0805-sbe39-12_end-...  or  ..._gbrwis-co2-1503-delayed_end...
    m = re.search(rf"_({site}-[^_]+)_END", name)
    tag = m.group(1) if m else name
    parts = tag.split("-")
    deployment = parts[0] + "-" + (parts[2] if parts[1] == "CO2" else parts[1])
    instrument = "-".join(parts[2:]) if parts[1] != "CO2" else "CO2"
    return site, deployment, instrument


def clean_file(path, write=True):
    """clean one netcdf file and write it to parquet (write=false for benchmarks). returns a few stats."""
    site, deployment, instrument = file_info(path)
    flag_map = WOCE_FLAGS if path.parts[-2] == "CO2" else IMOS_FLAGS

    ds = xr.open_dataset(path)
    times = pd.to_datetime(ds.TIME.values)
    # ph mooring files omit deployment window, use entire file
    start = pd.Timestamp(ds.attrs.get("time_deployment_start", times.min().floor("10min"))).tz_localize(None)
    end = pd.Timestamp(ds.attrs.get("time_deployment_end", times.max())).tz_localize(None)
    depth = float(ds.attrs.get("instrument_nominal_depth", np.nan))

    pieces = []
    raw_count = 0
    for nc_name, var in VARIABLES.items():
        if nc_name not in ds:
            continue
        values = ds[nc_name].values.ravel()
        flags = ds[nc_name + "_quality_control"].values.ravel()
        df = pd.DataFrame({
            "time": times.floor("10min"),
            "value": values,
            "quality": pd.Series(flags).map(lambda f: flag_map.get(int(f), UNCHECKED)
                                            if not np.isnan(f) else UNCHECKED).values,
        })
        df = df.dropna(subset=["value"])
        raw_count += len(df)

        # 10-minute averages. label is worst flag in bin, but if any reading was unchecked do not label good
        g = df.groupby("time")
        out = pd.DataFrame({
            "value": g.value.mean(),
            "quality": g.quality.max(),
            "n_raw": g.value.size(),
        })
        never_checked = (g.quality.min() == UNCHECKED) & (out.quality == GOOD)
        out.loc[never_checked, "quality"] = UNCHECKED
        out["variable"] = var
        pieces.append(out.reset_index())
    ds.close()

    if not pieces:
        return None

    clean = pd.concat(pieces, ignore_index=True)
    clean["in_water"] = (clean.time >= start) & (clean.time <= end)
    clean["site"] = site
    clean["deployment"] = deployment
    clean["instrument"] = instrument
    clean["depth_m"] = depth
    clean["file_id"] = path.stem[:120]

    # aquarium units: temperature in f, salinity as specific gravity, ph as is
    clean["aquarium_value"] = clean.value
    is_temp = clean.variable == "temp"
    is_sal = clean.variable == "salinity"
    clean.loc[is_temp, "aquarium_value"] = clean.value[is_temp] * 9 / 5 + 32
    clean.loc[is_sal, "aquarium_value"] = to_sg(clean.value[is_sal].values)

    if write:
        out_dir = CLEAN_IMOS / f"site={site}"
        out_dir.mkdir(parents=True, exist_ok=True)
        # microsecond timestamps so spark can read them too
        clean.drop(columns="site").to_parquet(out_dir / (path.stem + ".parquet"), index=False,
                                              coerce_timestamps="us", allow_truncated_timestamps=True)

    return {"file": path.name, "site": site, "deployment": deployment,
            "instrument": instrument, "raw_readings": raw_count,
            "clean_rows": len(clean)}


def find_files():
    """all downloaded files, with re-processed duplicates removed.

    imos sometimes re-processes a deployment and publishes it again with a new
    creation date (_c-yyyymmdd...). keep only the newest version.
    """
    files = sorted(RAW_IMOS.glob("*/*/*.nc"))
    newest = {}
    for f in files:
        key = re.sub(r"_C-\d{8}T\d{6}Z", "", f.name)
        if key not in newest or f.name > newest[key].name:
            newest[key] = f
    print(f"{len(files)} files found, {len(files) - len(newest)} duplicates dropped")
    return sorted(newest.values())


def main():
    files = find_files()
    t0 = time.time()
    tasks = [dask.delayed(clean_file)(f) for f in files]
    results = dask.compute(*tasks, scheduler="processes")
    print(f"cleaned {len(files)} files in {time.time() - t0:.0f} s")

    stats = pd.DataFrame([r for r in results if r])
    TABLES.mkdir(parents=True, exist_ok=True)
    stats.to_csv(TABLES / "imos_files_cleaned.csv", index=False)
    print(f"raw readings: {stats.raw_readings.sum():,}")
    print(f"10-minute rows: {stats.clean_rows.sum():,}")


if __name__ == "__main__":
    main()
