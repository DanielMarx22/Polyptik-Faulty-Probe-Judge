"""rq4: pandas vs dask vs spark, run time and peak memory as the data grows.

four jobs, each on 1 %, 10 % and 100 % of the files (random, same files for
every framework):
  clean     netcdf -> 10-minute tidy rows (01's clean_file, nothing written).
            spark cannot read netcdf, so all three run the same python function
            and only the scheduler differs.
  features  per-instrument rolling stats (diff, 1 h and 24 h mean / std) and a
            count of readings more than 3 sd from their 24 h mean. each framework
            uses its own native tools: pandas groupby-rolling, dask
            map_partitions, spark window functions.
  normals   the hourly-normals group-by from 03 (mean, sd, count per
            site / depth / variable / month / hour).
  grader    polyptik grading of reef weeks (08's grade_chunk, sensitivity 3),
            pure python, so again only the scheduler differs.

every run is its own subprocess. the parent samples the summed rss of the whole
process tree (python, dask workers, spark jvm and its python workers) every
0.2 s and kills the run past MEM_LIMIT resident or PRIVATE_LIMIT committed memory,
which is recorded as out of memory.

usage:
  python 09_benchmarks.py                         all runs
  python 09_benchmarks.py job framework fraction  one run, prints json (used by the parent)

outputs:
  results/tables/framework_benchmarks_rq4.csv
  results/figures/rq4_benchmarks.png
"""
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import CLEAN_IMOS, FIGURES, POLYPTIK, SEED, TABLES

JOBS = ["clean", "features", "normals", "grader"]
FRAMEWORKS = ["pandas", "dask", "spark"]
FRACTIONS = [0.01, 0.1, 1.0]
MEM_LIMIT = 6.0e9      # resident: laptop has 8 gb, leave room for the os
PRIVATE_LIMIT = 7.5e9  # committed: past this the 8.4 gb machine has to page
TIME_LIMIT = 5400  # full-data pandas cleaning runs close to an hour
SCRIPTS = Path(__file__).resolve().parent


def pick(items, fraction):
    """same random subset for every framework, at least 2 items."""
    items = sorted(items)
    n = max(2, round(fraction * len(items)))
    idx = np.random.default_rng(SEED).permutation(len(items))[:n]
    return [items[i] for i in sorted(idx)]


def inputs(job, fraction):
    if job == "clean":
        return pick(importlib.import_module("01_clean_imos").find_files(), fraction)
    if job == "grader":
        g08 = importlib.import_module("08_polyptik_grader")
        sites = sorted(p.stem for p in g08.SERIES.glob("*.parquet"))
        jobs = [j for s in sites for j in g08.make_jobs(s, [("default", 3, None)], chunk_days=30)]
        return pick(jobs, fraction)
    return [str(p) for p in pick(CLEAN_IMOS.glob("site=*/*.parquet"), fraction)]


# --- the pandas versions, also reused per partition by dask ---

def pandas_features(df):
    """rolling features per file and variable; returns the count of 3-sd outliers and rows."""
    df = df.sort_values(["file_id", "variable", "time"])
    g = df.groupby(["file_id", "variable"], observed=True).value
    rate = g.diff()
    m24 = g.rolling(144, min_periods=2).mean().reset_index(level=[0, 1], drop=True)
    s24 = g.rolling(144, min_periods=2).std().reset_index(level=[0, 1], drop=True)
    m1 = g.rolling(6, min_periods=2).mean().reset_index(level=[0, 1], drop=True)
    s1 = g.rolling(6, min_periods=2).std().reset_index(level=[0, 1], drop=True)
    outliers = ((df.value - m24).abs() > 3 * s24).sum()
    # touch every feature so nothing is skipped
    return np.array([outliers, len(df), rate.notna().sum() + m1.notna().sum() + s1.notna().sum()])


VAR_TYPE = pd.CategoricalDtype(["ph", "salinity", "temp"])


def read_features_input(path, idx):
    """one file, keyed by a small int instead of its 120-char file id (saves gb at 100 %)."""
    df = pd.read_parquet(path, columns=["time", "value", "variable"])
    df["variable"] = df.variable.astype(VAR_TYPE)
    df["file_id"] = np.int32(idx)
    return df


NORMAL_COLS = ["time", "value", "variable", "quality", "in_water", "depth_m", "deployment"]


def add_keys(df):
    """site from the deployment id, and local month / hour (gbr is utc + 10)."""
    local = df.time + pd.Timedelta(hours=10)
    return pd.DataFrame({"site": df.deployment.str[:6], "depth_m": df.depth_m, "variable": df.variable,
                         "month": local.dt.month, "hour": local.dt.hour, "value": df.value})


# --- one run ---

def run_one(job, framework, fraction):
    items = inputs(job, fraction)
    t_start = time.time()
    spark = None
    if framework == "spark":
        # spark's python workers need to find the project scripts and polyptik
        os.environ["PYSPARK_PYTHON"] = sys.executable
        os.environ["PYTHONPATH"] = os.pathsep.join([str(SCRIPTS), str(POLYPTIK)])
        from pyspark.sql import SparkSession
        spark = (SparkSession.builder.master("local[*]").appName(f"bench-{job}")
                 .config("spark.driver.memory", "3g")
                 .config("spark.ui.showConsoleProgress", "false").getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
    import dask
    import dask.dataframe as dd
    t0 = time.time()

    if job == "clean":
        clean_file = importlib.import_module("01_clean_imos").clean_file
        if framework == "pandas":
            out = [clean_file(f, write=False) for f in items]
        elif framework == "dask":
            out = dask.compute(*[dask.delayed(clean_file)(f, write=False) for f in items], scheduler="processes")
        else:
            out = (spark.sparkContext.parallelize([str(f) for f in items], len(items))
                   .map(lambda f: clean_file(Path(f), write=False)).collect())
        result = sum(r["clean_rows"] for r in out if r)

    elif job == "features":
        if framework == "pandas":
            result = pandas_features(pd.concat([read_features_input(f, i) for i, f in enumerate(items)],
                                               ignore_index=True))[0]
        elif framework == "dask":
            parts = [dask.delayed(lambda f, i: pandas_features(read_features_input(f, i)))(f, i)
                     for i, f in enumerate(items)]
            result = sum(dask.compute(*parts, scheduler="processes"))[0]
        else:
            from pyspark.sql import Window
            from pyspark.sql import functions as F
            df = spark.read.parquet(*items).select("time", "value", "variable", "file_id")
            w = Window.partitionBy("file_id", "variable").orderBy("time")
            df = (df.withColumn("rate", F.col("value") - F.lag("value").over(w))
                    .withColumn("m24", F.avg("value").over(w.rowsBetween(-143, 0)))
                    .withColumn("s24", F.stddev("value").over(w.rowsBetween(-143, 0)))
                    .withColumn("m1", F.avg("value").over(w.rowsBetween(-5, 0)))
                    .withColumn("s1", F.stddev("value").over(w.rowsBetween(-5, 0))))
            row = df.agg(F.sum((F.abs(F.col("value") - F.col("m24")) > 3 * F.col("s24")).cast("int")).alias("o"),
                         F.count(F.col("rate")) + F.count(F.col("m1")) + F.count(F.col("s1"))).first()
            result = row[0]

    elif job == "normals":
        if framework == "pandas":
            df = pd.concat([pd.read_parquet(f, columns=NORMAL_COLS, filters=[("quality", "==", 0), ("in_water", "==", True)])
                            for f in items], ignore_index=True)
            out = add_keys(df).groupby(["site", "depth_m", "variable", "month", "hour"]).value.agg(["mean", "std", "count"])
        elif framework == "dask":
            df = dd.read_parquet(items, columns=NORMAL_COLS, filters=[("quality", "==", 0), ("in_water", "==", True)])
            out = (df.map_partitions(add_keys).groupby(["site", "depth_m", "variable", "month", "hour"])
                     .value.agg(["mean", "std", "count"]).compute(scheduler="processes"))
        else:
            spark.read.parquet(*items).createOrReplaceTempView("imos")
            out = spark.sql("""
                SELECT SUBSTRING(deployment, 1, 6) AS site, depth_m, variable,
                       MONTH(time + INTERVAL 10 HOURS) AS month, HOUR(time + INTERVAL 10 HOURS) AS hour,
                       AVG(value) AS mean, STDDEV(value) AS std, COUNT(*) AS count
                FROM imos WHERE quality = 0 AND in_water
                GROUP BY 1, 2, 3, 4, 5""").toPandas()
        result = len(out)

    else:  # grader
        grade_chunk = importlib.import_module("08_polyptik_grader").grade_chunk
        if framework == "pandas":
            out = [grade_chunk(*j) for j in items]
        elif framework == "dask":
            out = dask.compute(*[dask.delayed(grade_chunk)(*j) for j in items], scheduler="processes")
        else:
            out = spark.sparkContext.parallelize(items, len(items)).map(lambda j: grade_chunk(*j)).collect()
        result = sum(len(o) for o in out)

    elapsed = time.time() - t0
    if spark:
        spark.stop()
    print(json.dumps({"items": len(items), "result": int(result), "job_s": elapsed, "startup_s": t0 - t_start}))


# --- the parent: spawn each run and watch its memory ---

def tree_mem(proc):
    """(resident, committed) bytes summed over the process tree.

    windows pages a thrashing process out, so resident memory can read near zero
    while it has gigabytes committed. the kill rule watches both.
    """
    try:
        procs = [proc] + proc.children(recursive=True)
    except Exception:
        return 0, 0
    rss = private = 0
    for p in procs:
        try:
            m = p.memory_info()
            rss += m.rss
            private += getattr(m, "private", m.rss)
        except Exception:
            pass
    return rss, private


def measure(job, framework, fraction):
    import psutil
    child = subprocess.Popen([sys.executable, __file__, job, framework, str(fraction)], cwd=SCRIPTS,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    proc, peak, peak_private, status, t0 = psutil.Process(child.pid), 0, 0, "ok", time.time()
    while child.poll() is None:
        rss, private = tree_mem(proc)
        peak, peak_private = max(peak, rss), max(peak_private, private)
        oom = peak > MEM_LIMIT or peak_private > PRIVATE_LIMIT
        if oom or time.time() - t0 > TIME_LIMIT:
            status = "out of memory" if oom else "timeout"
            for p in proc.children(recursive=True) + [proc]:
                try:
                    p.kill()
                except Exception:
                    pass
            break
        time.sleep(0.2)
    out, err = child.communicate()
    row = {"job": job, "framework": framework, "fraction": fraction, "status": status,
           "peak_mem_gb": peak / 1e9, "peak_private_gb": peak_private / 1e9, "wall_s": time.time() - t0}
    lines = [line for line in out.splitlines() if line.startswith("{")]
    if status == "ok" and lines:
        row |= json.loads(lines[-1])
    elif status == "ok":
        row["status"] = "error"
        print(err[-2000:])
    return row


def main():
    if os.name == "nt":
        # keep windows awake while this process runs, a nap mid-run would inflate the timings
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # es_continuous | es_system_required
    # resumes: runs already saved in the csv are kept and skipped
    path = TABLES / "framework_benchmarks_rq4.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["job"], r["framework"], r["fraction"]) for r in rows}
    for job in JOBS:
        for fraction in FRACTIONS:
            for fw in FRAMEWORKS:
                if (job, fw, fraction) in done:
                    continue
                row = measure(job, fw, fraction)
                print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
                rows.append(row)
                # save as it goes, the full run takes a while
                pd.DataFrame(rows).to_csv(path, index=False)
    plot(pd.DataFrame(rows))


def plot(df):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(JOBS), figsize=(15, 6.5))
    for j, job in enumerate(JOBS):
        for fw, g in df[df.job == job].groupby("framework"):
            ok = g[g.status == "ok"]
            axes[0, j].plot(ok.fraction * 100, ok.job_s, marker="o", label=fw)
            axes[1, j].plot(ok.fraction * 100, ok.peak_mem_gb, marker="o", label=fw)
            bad = g[g.status == "out of memory"]
            axes[1, j].scatter(bad.fraction * 100, [MEM_LIMIT / 1e9] * len(bad), marker="x", s=80, color="red")
        axes[0, j].set_title(job)
        for ax in axes[:, j]:
            ax.set_xscale("log")
            ax.set_xlabel("% of files")
        axes[0, j].set_yscale("log")
    axes[0, 0].set_ylabel("job time (s, log)")
    axes[1, 0].set_ylabel("peak resident memory (gb), x = out of memory")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "rq4_benchmarks.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        run_one(sys.argv[1], sys.argv[2], float(sys.argv[3]))
    elif len(sys.argv) == 2 and sys.argv[1] == "--plot":
        plot(pd.read_csv(TABLES / "framework_benchmarks_rq4.csv"))
    else:
        main()
