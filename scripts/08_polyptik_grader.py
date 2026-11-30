"""rq3: does polyptik's grading engine call a healthy coral reef stable?

the engine (Polyptik/backend/api/tank_state.py) is imported unchanged. it only
needs (timestamp, value) lists, so reef data can go straight in:
  - one series per site: good in-water readings from the shallowest instrument
    at 30 m or less, in aquarium units (deg f, specific gravity, ph)
  - one 7-day window per day, graded at local noon (02:00 utc)
  - all 5 sensitivity settings
  - a "level-free" run at sensitivity 3 and 5 that sets the targets to the hard
    limits, so only swing, drift and recovery can fail
simulated tanks with no events are graded the same way as a reference.

outputs:
  cs523_data/reef_series/<site>.parquet   per-site series, reused by 09
  cs523_data/reef_grades.parquet          every grader call
  results/tables/reef_grading_rq3.csv     state share per source and sensitivity
  results/tables/reef_drivers_rq3.csv     what made non-stable weeks non-stable
  results/tables/reef_checks_rq3.csv      how often each check fails per parameter
  results/figures/rq3_states.png, rq3_monthly.png
"""
import sys
import time

import dask
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CLEAN_IMOS, DATA, FIGURES, POLYPTIK, TABLES, TANK

sys.path.insert(0, str(POLYPTIK))
from api.tank_state import PARAM_SPECS, evaluate_tank_state  # noqa: E402

SERIES = DATA / "reef_series"
PARAMS = {"temp": "Temperature", "salinity": "Salinity", "ph": "pH"}
WINDOW = pd.Timedelta(days=7)
# level-free: targets pushed out to the hard limits, so being "too cold" never costs points
LEVEL_FREE = {p: PARAM_SPECS[p]["hard"] for p in PARAMS.values()}

_CACHE = {}


def build_series(site):
    """shallowest good in-water reading per variable and time step."""
    df = pd.read_parquet(CLEAN_IMOS / f"site={site}",
                         columns=["time", "variable", "aquarium_value", "quality", "in_water", "depth_m"],
                         filters=[("quality", "==", 0), ("in_water", "==", True), ("depth_m", "<=", 30)])
    df = (df.sort_values("depth_m").drop_duplicates(["variable", "time"])
            .sort_values(["variable", "time"]))
    out = pd.DataFrame({"time": df.time, "param": df.variable.map(PARAMS), "value": df.aquarium_value})
    SERIES.mkdir(parents=True, exist_ok=True)
    out.to_parquet(SERIES / f"{site}.parquet", index=False)
    return site, len(out)


def load_frame(source):
    """time / param / value rows for one reef site, or for all no-event simulated tanks."""
    if source != "tank":
        return pd.read_parquet(SERIES / f"{source}.parquet")
    t = pd.read_parquet(TANK / "readings.parquet", columns=["tank_id", "time", "variable", "value"])
    df = t[t.tank_id.isin(clean_tanks())].rename(columns={"variable": "param"})
    df["param"] = df.param.map(PARAMS)
    # each tank is shifted 40 days so a 7-day window never mixes two tanks
    offset = df.tank_id.astype("category").cat.codes.astype("int64") * pd.Timedelta(days=40)
    df["time"] = df.time + offset.values
    return df


def load_site(source):
    """{param: (int64 ns times, float values)}. numpy arrays keep a worker to ~20 mb
    per site; the (datetime, value) lists the engine wants are built per window."""
    if source not in _CACHE:
        _CACHE.clear()
        _CACHE[source] = {param: (g.time.values.astype("datetime64[ns]").astype("int64"), g.value.values.astype(float))
                          for param, g in load_frame(source).sort_values("time").groupby("param")}
    return _CACHE[source]


def as_pairs(ts, vals):
    """numpy slice -> [(utc datetime, value), ...] for the engine."""
    return list(zip(pd.to_datetime(ts, utc=True).to_pydatetime(), vals.tolist()))


def clean_tanks():
    events = pd.read_csv(TANK / "events.csv")
    tanks = pd.read_csv(TANK / "tanks.csv")
    return sorted(set(tanks.tank_id) - set(events.tank_id))


def driver(reasons):
    """sort the engine's first reason into one of its five checks."""
    if not reasons:
        return "none"
    r = reasons[0]
    if r.startswith("Recovering"):
        return "recovery"
    if " has fallen " in r or " has risen " in r:
        return "drift"
    if " moved " in r:
        return "swing"
    if " below " in r or " above " in r:
        return "level"
    return "other"


def grade_chunk(source, nows, runs):
    """grade every window ending at `nows` for every (label, sensitivity, targets) in runs."""
    series = load_site(source)
    rows = []
    for now in nows:
        now_ns = now.value
        lo_ns = now_ns - WINDOW.value
        readings, first, last = {}, {}, {}
        for param, (ts, vals) in series.items():
            a, b = np.searchsorted(ts, [lo_ns, now_ns], side="right")
            if b > a:
                readings[param], first[param], last[param] = (ts[a:b], vals[a:b]), ts[a], ts[b - 1]
        # temperature must cover 5+ of the 7 days (20+ readings, so the 3-hourly
        # ph mooring counts too) and be read within the last 3 hours
        hour = 3.6e12
        if ("Temperature" not in readings or len(readings["Temperature"][0]) < 20
                or first["Temperature"] > now_ns - 120 * hour or now_ns - last["Temperature"] > 3 * hour):
            continue
        readings = {p: as_pairs(*tv) for p, tv in readings.items()}
        for label, sens, targets in runs:
            out = evaluate_tank_state(readings, sens, now=now.tz_localize("UTC").to_pydatetime(), custom_targets=targets)
            row = {"source": source, "now": now, "run": label, "sensitivity": sens,
                   "state": out["state_name"], "score": out["score"],
                   "driver": driver(out["reasons"]), "recovery": out["recovery"] is not None}
            for p in out["parameters"]:
                key = p["parameter"]
                row[f"{key}_value"] = p["value"]
                row[f"{key}_level_out"] = not (p["target_low"] <= p["value"] <= p["target_high"])
                row[f"{key}_swing_ratio"] = p["swing_ratio"]
                row[f"{key}_drift_ratio"] = p["drift_ratio"]
                row[f"{key}_penalty"] = p["penalty"]
            rows.append(row)
    return rows


def make_jobs(source, runs, chunk_days=120):
    """one task per chunk of days, so a worker loads each site only a few times."""
    df = load_frame(source)
    times = pd.DatetimeIndex(df.time[df.param == "Temperature"])
    days = pd.date_range(times.min().normalize() + WINDOW, times.max().normalize(), freq="D") + pd.Timedelta(hours=2)
    days = days[np.isin(days.normalize().values, times.normalize().unique().values)]
    return [(source, list(days[i:i + chunk_days]), runs) for i in range(0, len(days), chunk_days)]


RUNS = ([("default", s, None) for s in range(1, 6)]
        + [("level_free", s, LEVEL_FREE) for s in (3, 5)])


def main():
    t0 = time.time()
    sites = sorted(p.name.split("=")[1] for p in CLEAN_IMOS.glob("site=*"))
    built = dask.compute(*[dask.delayed(build_series)(s) for s in sites], scheduler="processes")
    print("series rows:", dict(built), f"({time.time() - t0:.0f} s)")

    jobs = [j for s in sites + ["tank"] for j in make_jobs(s, RUNS)]
    print(f"{len(jobs)} grading tasks")
    parts = dask.compute(*[dask.delayed(grade_chunk)(*j) for j in jobs], scheduler="processes")
    grades = pd.DataFrame([r for part in parts for r in part])
    grades["kind"] = np.where(grades.source == "tank", "simulated tank", "reef")
    grades.to_parquet(DATA / "reef_grades.parquet", index=False)
    print(f"{len(grades):,} grader calls in {time.time() - t0:.0f} s")
    summarize(grades)
    print(f"08 took {time.time() - t0:.0f} s")


def summarize(grades):
    """tables and figures from the saved grader calls."""
    share = (grades.groupby(["kind", "run", "sensitivity"]).state.value_counts(normalize=True)
             .mul(100).unstack(fill_value=0).round(1))
    share["windows"] = grades.groupby(["kind", "run", "sensitivity"]).size()
    share.to_csv(TABLES / "reef_grading_rq3.csv")
    print(share.to_string())

    bad = grades[(grades.state != "STABLE")]
    drivers = (bad.groupby(["kind", "run", "sensitivity"]).driver.value_counts(normalize=True)
               .mul(100).unstack(fill_value=0).round(1))
    drivers.to_csv(TABLES / "reef_drivers_rq3.csv")
    print(drivers.to_string())

    # per parameter: share of windows where each check is past its limit
    reef = grades[(grades.run == "default")]
    checks = []
    for p in PARAMS.values():
        if f"{p}_value" not in reef:
            continue
        g = reef[reef[f"{p}_value"].notna()].groupby(["kind", "sensitivity"])
        checks.append(pd.DataFrame({
            "parameter": p,
            "windows": g.size(),
            "level_out_pct": g[f"{p}_level_out"].mean() * 100,
            "swing_over_pct": g[f"{p}_swing_ratio"].apply(lambda s: (s > 1).mean() * 100),
            "drift_over_pct": g[f"{p}_drift_ratio"].apply(lambda s: (s > 1).mean() * 100),
            "median_swing_ratio": g[f"{p}_swing_ratio"].median(),
        }))
    checks = pd.concat(checks).round(2)
    checks.to_csv(TABLES / "reef_checks_rq3.csv")
    print(checks.to_string())

    # stacked bars: state share per sensitivity, reef vs simulated tank
    colors = {"STABLE": "tab:green", "WARNING": "tab:orange", "CRITICAL": "tab:red"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kind in zip(axes, ["reef", "simulated tank"]):
        s = share.loc[(kind, "default")][[c for c in colors if c in share]]
        s.plot.bar(stacked=True, ax=ax, color=[colors[c] for c in s.columns], rot=0, legend=False)
        ax.set_title(f"{kind}: weekly grade by sensitivity")
        ax.set_xlabel("sensitivity (1 = fish only, 5 = sps)")
        ax.set_ylabel("% of 7-day windows")
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(FIGURES / "rq3_states.png", dpi=130)
    plt.close(fig)

    # by month at sensitivity 3: seasonal temperature drives the level check
    r3 = grades[(grades.kind == "reef") & (grades.sensitivity == 3)].copy()
    r3["month"] = (r3.now + pd.Timedelta(hours=10)).dt.month
    monthly = r3.groupby(["month", "run"]).state.apply(lambda s: (s != "STABLE").mean() * 100).unstack()
    temp_f = r3[r3.run == "default"].groupby("month").Temperature_value.median()
    fig, ax = plt.subplots(figsize=(8, 4))
    monthly.plot(ax=ax, marker="o")
    ax.set_ylabel("% of reef weeks not stable (sensitivity 3)")
    ax.set_xlabel("month")
    ax2 = ax.twinx()
    ax2.plot(temp_f.index, temp_f.values, color="grey", ls="--", label="median temp")
    ax2.axhspan(*PARAM_SPECS["Temperature"]["ideal"][3], color="green", alpha=0.08)
    ax2.set_ylabel("median reef temperature (deg F), green = ideal band")
    ax.set_title("reef weeks graded not stable, by month")
    fig.tight_layout()
    fig.savefig(FIGURES / "rq3_monthly.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    # --summary redoes the tables and figures from reef_grades.parquet without regrading
    if "--summary" in sys.argv:
        summarize(pd.read_parquet(DATA / "reef_grades.parquet"))
    else:
        main()
