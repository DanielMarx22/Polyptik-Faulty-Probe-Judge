"""download imos great barrier reef mooring files (temperature + ctd/salinity).

the files are on a public s3 bucket, so plain http requests are enough.
only fv01 files (quality-controlled, with per-value flags) are kept.

usage:
    python scripts/00_download_imos.py            # list + download everything
    python scripts/00_download_imos.py --list     # only write the file list
"""
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from config import RAW_IMOS as OUT_DIR

BUCKET = "https://imos-data.s3-ap-southeast-2.amazonaws.com"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

# 9 great barrier reef moorings
SITES = ["GBRCCH", "GBRELR", "GBRHIN", "GBRHIS", "GBRLSH",
         "GBRLSL", "GBRMYR", "GBROTE", "GBRPPS"]
FOLDERS = ["Temperature", "CTD_timeseries"]

# ph mooring at heron island (wistari reef) is in acidification sub-facility
PH_PREFIX = "IMOS/ANMN/AM/GBRWIS/CO2/delayed/"


def list_files(prefix):
    """return (key, size) for every file under a prefix, following pagination."""
    files = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        xml = ET.fromstring(requests.get(BUCKET, params=params, timeout=60).content)
        for item in xml.findall("s3:Contents", NS):
            files.append((item.find("s3:Key", NS).text, int(item.find("s3:Size", NS).text)))
        token_el = xml.find("s3:NextContinuationToken", NS)
        if token_el is None:
            return files
        token = token_el.text


def build_file_list():
    rows = []
    for site in SITES:
        for folder in FOLDERS:
            for key, size in list_files(f"IMOS/ANMN/QLD/{site}/{folder}/"):
                name = key.split("/")[-1]
                # skip the non-qc (fv00) files and anything that isn't netcdf
                if name.endswith(".nc") and "_FV01_" in name:
                    rows.append({"site": site, "folder": folder, "key": key,
                                 "file": name, "size_mb": size / 1e6})
    for key, size in list_files(PH_PREFIX):
        name = key.split("/")[-1]
        if name.endswith(".nc"):
            rows.append({"site": "GBRWIS", "folder": "CO2", "key": key,
                         "file": name, "size_mb": size / 1e6})
    return pd.DataFrame(rows)


def download(key, dest):
    if dest.exists():
        return
    tmp = dest.with_suffix(".part")
    with requests.get(f"{BUCKET}/{key}", stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = build_file_list()
    files.to_csv(OUT_DIR / "file_list.csv", index=False)
    print(f"{len(files)} files, {files.size_mb.sum() / 1000:.1f} GB")
    print(files.groupby(["site", "folder"]).size().unstack(fill_value=0))

    if "--list" in sys.argv:
        return

    def fetch(row):
        site_dir = OUT_DIR / row.site / row.folder
        site_dir.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):  # the connection sometimes drops, so retry
            try:
                download(row.key, site_dir / row.file)
                return
            except Exception as e:
                error = e
        print("failed:", row.file, error)

    # 8 downloads at a time; the bucket is much faster in parallel
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(fetch, files.itertuples()), 1):
            if i % 100 == 0:
                print(f"{i}/{len(files)} downloaded", flush=True)
    print("done")


if __name__ == "__main__":
    main()
