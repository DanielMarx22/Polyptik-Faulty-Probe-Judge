"""rq2: can an ocean-trained detector tell a bad probe from a real tank problem?

two steps per probe reading:
  1. "does this look like a sensor fault?"  the imos gradient boosting model from
     06 for temperature and salinity (readings converted to deg c / psu and given
     the same features as the reef data), qartod rules for ph
  2. "could the water really have done that?"  physical limits for a tank of
     this volume: the fastest a heater, an ato pump or a water change can move
     each parameter, values no tank water can have (ph buffers, fresh water),
     and flat lines longer than real water ever holds still
an impossible jump starts a hold that lasts until the reading comes back to its
pre-jump level. a held episode is called a sensor fault only if the ocean model
also fires somewhere inside it, so both steps have to agree.

ablations: ocean model only, physics only, both. every version is then run
through polyptik's grader (sensitivity 3) every 6 hours and compared with the
grade the true water would get.

the flat-line length is the only thing tuned, on the tune set. the test set has
other tank sizes and stronger events, so results there show how well it carries over.

outputs:
  cs523_data/tank_sim/detections.parquet, grades.parquet
  results/tables/tank_eval_rq2.csv          per method: faults caught, real events hidden
  results/tables/tank_eval_kinds_rq2.csv    same, per event kind
  results/tables/tank_grades_rq2.csv        grade agreement with the true water
  results/figures/rq2_examples.png, rq2_grades.png
"""
import importlib
import sys
import time
from datetime import timezone

import dask
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES, MODELS, POLYPTIK, TABLES, TANK

sys.path.insert(0, str(POLYPTIK))
from api.tank_state import evaluate_tank_state  # noqa: E402

f05 = importlib.import_module("05_features")
d06 = importlib.import_module("06_detectors")
sim = importlib.import_module("02_make_tank_data")

METHODS = ["ocean_only", "physics_only", "two_step"]
PARAMS = {"temp": "Temperature", "salinity": "Salinity", "ph": "pH"}
# grid for turning specific gravity back into psu
PSU_GRID = np.linspace(0, 45, 4501)
SG_GRID = sim.ppt_to_sg(PSU_GRID)

# values tank water cannot have. ph 7.0 / 10.0 buffers and sg 1.000 (air or
# fresh water) sit outside these, a real crash does not.
VALUE_RANGE = {"temp": (65.0, 92.0), "ph": (7.2, 9.0), "salinity": (1.010, 1.035)}
# measurement noise of one 10-minute step (two readings), 4 sd plus rounding
STEP_NOISE = {"temp": 0.30, "ph": 0.06, "salinity": 0.0012}
HOLD_MAX = 480  # 80 h, longer than any offset the probe could plausibly hold


def step_limit(var, values, gallons):
    """fastest real change per 10 minutes, plus probe noise.

    temp: heater at 2 f/h is 0.33 per step, a cold water change about the same.
    ph:   photosynthesis / co2 moves ph about 0.03 per step at most.
    sal:  an ato pump of up to 5 gal/h dilutes by (sg - 1) * 5 / gallons per
          hour; a 30 % water change with mix 10 ppt low over 30 min is ~0.0008.
    """
    if var == "temp":
        real = 0.35
    elif var == "ph":
        real = 0.04
    else:
        real = np.maximum((values - 1.0) * 5.0 / gallons / 6.0, 0.0008)
    return real + STEP_NOISE[var]


def run_lengths(v):
    """length of the run of identical readings each reading belongs to, plus run ids."""
    ids = np.cumsum(np.r_[True, v[1:] != v[:-1]])
    return np.bincount(ids)[ids], ids


def hold(v, starts, tol, done):
    """flag from each impossible jump until the reading returns to its pre-jump level.

    `done` marks readings already flagged by the value / flat-line checks. a jump
    straight out of one of those, or out of the end of a hold, is the probe
    coming back, not a new fault. if a hold never comes back within HOLD_MAX
    steps the new level is taken as real (or the onset was missed) and only the
    jump itself stays flagged.
    """
    flag = np.zeros(len(v), bool)
    end = -1
    for j in np.flatnonzero(starts):
        if j <= end or (j > 0 and done[j - 1]):
            continue
        before = np.median(v[max(0, j - 6):j]) if j > 0 else v[j]
        t = max(tol[j] if np.ndim(tol) else tol, 0.5 * abs(v[j] - before))
        k = j
        while k < len(v) and k - j < HOLD_MAX and abs(v[k] - before) > t:
            k += 1
        # came back in time: hold the whole stretch. never came back: only the jump
        end = k if (k < len(v) and k - j < HOLD_MAX) else j
        flag[j:end if end > j else j + 1] = True
    return flag


_MODELS = {}


def ocean_scores(var, feats):
    """stage 1: imos model probability for temp / salinity, qartod for ph."""
    if not _MODELS:
        _MODELS.update(joblib.load(MODELS / "detectors.joblib"))
    if var in _MODELS["models"]:
        model, thr = _MODELS["models"][var]
        X = feats[_MODELS["features"]].astype(np.float32)
        return d06.scores(model, _MODELS["kind"][var], X) >= thr
    return d06.qartod(feats, "ph") >= 1


def detect(d, var, tank_id, gallons, flat_k):
    """all three detector versions for one probe of one tank. d is sorted by time."""
    v = d.value.values
    ocean_val = {"temp": (v - 32) * 5 / 9, "salinity": np.interp(v, SG_GRID, PSU_GRID), "ph": v}[var]
    ocean = pd.DataFrame({"time": d.time.values, "value": ocean_val, "variable": var,
                          "quality": 0, "depth_m": 0.0})
    # the tank's own "normal for this hour", from its first 3 days (always event-free).
    # 05 shifts time by +10 h for reef local time, so the same shift is used here.
    base = ocean[ocean.time < ocean.time.min() + pd.Timedelta(days=3)]
    lt = base.time + pd.Timedelta(hours=10)
    hourly = base.groupby(lt.dt.hour.values).value.agg(["mean", "std"]).rename_axis("hour").reset_index()
    normals = pd.concat([hourly.assign(month=m) for m in (1, 2)]).assign(site=tank_id, depth_m=0.0, variable=var)
    feats = f05.compute_features_for_series(ocean, tank_id, normals)

    s1 = ocean_scores(var, feats)
    limit = step_limit(var, v, gallons)
    jump = np.abs(np.diff(v, prepend=v[0])) > limit
    lo, hi = VALUE_RANGE[var]
    bad_value = (v < lo) | (v > hi)
    flat = run_lengths(v)[0] >= flat_k[var]
    physics = hold(v, jump, limit, bad_value | flat) | bad_value | flat
    # two-step: keep a physics episode only if the ocean model fires somewhere in it.
    # the reef model often skips the jump itself (reef water can step 2 c in
    # 10 min on internal waves) but does fire on the odd level that follows.
    seg = np.cumsum(np.r_[True, physics[1:] != physics[:-1]])
    return {"ocean_only": s1, "physics_only": physics,
            "two_step": physics & (np.bincount(seg, weights=s1)[seg] > 0)}


def series(times, values):
    """(int64 ns times, [(datetime, value), ...]) for fast window slicing."""
    times = np.asarray(times).astype("datetime64[ns]")  # parquet gives microseconds
    dts = pd.to_datetime(times).tz_localize(timezone.utc).to_pydatetime()
    return times.astype("int64"), list(zip(dts, values.astype(float)))


def process_tank(tank, gallons, flat_k):
    """detections plus grades every 6 hours for one tank."""
    tank = tank.sort_values(["variable", "time"]).reset_index(drop=True)
    for m in METHODS:
        tank[m] = False
    for var, d in tank.groupby("variable"):
        for m, flag in detect(d, var, d.tank_id.iloc[0], gallons, flat_k).items():
            tank.loc[d.index, m] = flag

    # true water: probe readings, with fault windows replaced by the real value
    truth = tank.value.where(tank.label != "sensor_fault", tank.true_value.round(4))
    versions = {"truth": (truth, np.ones(len(tank), bool)), "raw": (tank.value, np.ones(len(tank), bool))}
    versions |= {m: (tank.value, ~tank[m].values) for m in METHODS}
    built = {}
    for name, (vals, keep) in versions.items():
        built[name] = {PARAMS[var]: series(tank.time.values[idx], vals.values[idx])
                       for var in PARAMS for idx in [np.flatnonzero((tank.variable == var).values & keep)]}

    t0 = tank.time.min()
    checks = pd.date_range(t0 + pd.Timedelta(days=3), t0 + pd.Timedelta(days=27, hours=23), freq="6h")
    rows = []
    for now in checks:
        lo_ns, now_ns = (now - pd.Timedelta(days=7)).value, now.value
        win = tank[(tank.time > now - pd.Timedelta(days=7)) & (tank.time <= now)]
        row = {"tank_id": tank.tank_id.iloc[0], "set": tank.set.iloc[0], "now": now,
               "fault_in_window": (win.label == "sensor_fault").any(),
               "real_in_window": win.label.isin(["real_event", "recovery"]).any(),
               # what the true water is doing right now: a real problem in the last 24 h
               "real_last_24h": win[win.time > now - pd.Timedelta(hours=24)].label.isin(["real_event", "recovery"]).any()}
        for name, params in built.items():
            readings = {}
            for p, (ts, pairs) in params.items():
                a, b = np.searchsorted(ts, [lo_ns, now_ns], side="right")
                if b > a:
                    readings[p] = pairs[a:b]
            row[name] = evaluate_tank_state(readings, 3, now=now.tz_localize("UTC").to_pydatetime())["state_name"]
        rows.append(row)
    return tank.drop(columns=["true_value"]), rows


def flat_lengths(readings):
    """longest run of identical readings in clean / real water, per probe, on the tune set."""
    tune = readings[(readings.set == "tune") & (readings.label != "sensor_fault")]
    longest = {}
    for var, d in tune.sort_values(["tank_id", "time"]).groupby("variable"):
        longest[var] = max(run_lengths(g.value.values)[0].max() for _, g in d.groupby("tank_id"))
    # 1.5x the longest seen, and at least 1 h
    return {v: max(6, int(np.ceil(1.5 * n))) for v, n in longest.items()}, longest


def reading_metrics(det, events):
    """per reading and per event scores for every method."""
    rows, kinds = [], []
    tank_weeks = det.groupby("set").tank_id.nunique() * 4
    for (s, m), d in [((s, m), det[det.set == s]) for s in ["tune", "test"] for m in METHODS]:
        lab = d.label
        clean = d[lab == "clean"].sort_values(["tank_id", "variable", "time"])
        # false alarm episodes: separate runs of flagged clean readings
        starts = clean[m] & ~clean.groupby(["tank_id", "variable"])[m].shift(fill_value=False)
        ev = d[d.event_id.notna() & lab.isin(["sensor_fault", "real_event"])].groupby("event_id")
        first_flag = ev.apply(lambda g: (g.time[g[m]].min() - g.time.min()).total_seconds() / 3600
                              if g[m].any() else np.nan)
        per_event = pd.DataFrame({"any": ev[m].any(), "share": ev[m].mean(), "delay_h": first_flag})
        per_event = per_event.join(events.set_index("event_id")[["category", "kind"]])
        f, r = per_event[per_event.category == "sensor_fault"], per_event[per_event.category == "real_event"]
        rows.append({
            "set": s, "method": m,
            "fault_readings_caught_pct": 100 * d.loc[lab == "sensor_fault", m].mean(),
            "fault_events_caught_pct": 100 * f["any"].mean(),
            "median_delay_h": f.delay_h.median(),
            "real_readings_hidden_pct": 100 * d.loc[lab.isin(["real_event", "recovery"]), m].mean(),
            "real_events_touched_pct": 100 * r["any"].mean(),
            "real_events_mostly_hidden_pct": 100 * (r.share >= 0.5).mean(),
            "clean_readings_flagged_pct": 100 * clean[m].mean(),
            "false_alarms_per_tank_week": starts.sum() / tank_weeks[s],
        })
        k = per_event.groupby(["category", "kind"]).agg(events=("any", "size"), caught_or_hidden_pct=("any", "mean"),
                                                         reading_share_pct=("share", "mean"))
        kinds.append(k.mul([1, 100, 100]).round(1).assign(set=s, method=m).reset_index())
    return pd.DataFrame(rows), pd.concat(kinds)


def grade_metrics(grades):
    rows = []
    for (s, ctx), g in grades.groupby(["set", "context"]):
        for m in ["raw"] + METHODS:
            wrong_raw = g.raw != g.truth
            row = {"set": s, "context": ctx, "method": m, "checks": len(g),
                   "agree_with_truth_pct": 100 * (g[m] == g.truth).mean(),
                   "false_alarm_pct": 100 * ((g.truth == "STABLE") & (g[m] != "STABLE")).mean()}
            if m != "raw":
                row["raw_wrong_fixed_pct"] = 100 * (g[m] == g.truth)[wrong_raw].mean() if wrong_raw.any() else np.nan
            # a real problem the owner should see, shown as stable
            real = g.real_last_24h & (g.truth != "STABLE")
            row["real_problem_checks"] = int(real.sum())
            row["real_problem_hidden"] = int((real & (g[m] == "STABLE")).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def plot_examples(det, events):
    """one tank per case: what the probe said, what two-step removed, the real water."""
    test = events[events.set == "test"]
    picks = [test[test.kind == k].iloc[0] for k in ["out_of_water", "offset", "stuck", "ato_stuck_on", "bad_water_change", "drift"]]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, ev in zip(axes.flat, picks):
        var = ev.variables.split(",")[0]
        d = det[(det.tank_id == ev.tank_id) & (det.variable == var)].sort_values("time")
        pad = pd.Timedelta(hours=max(12, (pd.Timestamp(ev.end_time) - pd.Timestamp(ev.start_time)).total_seconds() / 3600))
        d = d[(d.time > pd.Timestamp(ev.start_time) - pad) & (d.time < pd.Timestamp(ev.end_time) + pad)]
        ax.plot(d.time, d.value, lw=1, color="tab:blue", label="probe")
        ax.scatter(d.time[d.two_step], d.value[d.two_step], s=8, color="tab:red", zorder=3, label="two-step: sensor fault")
        ax.axvspan(pd.Timestamp(ev.start_time), pd.Timestamp(ev.end_time), alpha=0.15,
                   color="red" if ev.category == "sensor_fault" else "orange")
        ax.set_title(f"{ev.kind.replace('_', ' ')} ({ev.category.replace('_', ' ')}), {var}")
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "rq2_examples.png", dpi=130)
    plt.close(fig)


def main():
    t0 = time.time()
    readings = pd.read_parquet(TANK / "readings.parquet")
    events = pd.read_csv(TANK / "events.csv")
    gallons = pd.read_csv(TANK / "tanks.csv").set_index("tank_id").gallons
    flat_k, longest = flat_lengths(readings)
    print("longest clean flat run (readings):", longest, "-> flat-line limit:", flat_k)

    tasks = [dask.delayed(process_tank)(g, gallons[t], flat_k) for t, g in readings.groupby("tank_id")]
    parts = dask.compute(*tasks, scheduler="processes")
    det = pd.concat([p[0] for p in parts], ignore_index=True)
    grades = pd.DataFrame([r for p in parts for r in p[1]])
    grades["context"] = np.select([grades.fault_in_window & grades.real_in_window, grades.fault_in_window,
                                   grades.real_in_window], ["both", "sensor fault", "real event"], "clean")
    det.to_parquet(TANK / "detections.parquet", index=False)
    grades.to_parquet(TANK / "grades.parquet", index=False)
    print(f"detection + {len(grades) * 5:,} grader calls in {time.time() - t0:.0f} s")
    summarize(det, grades, events)
    print(f"07 took {time.time() - t0:.0f} s")


def summarize(det, grades, events):
    """tables and figures from the saved detections and grades."""
    summary, kinds = reading_metrics(det, events)
    gm = grade_metrics(grades)
    summary.round(2).to_csv(TABLES / "tank_eval_rq2.csv", index=False)
    kinds.to_csv(TABLES / "tank_eval_kinds_rq2.csv", index=False)
    gm.round(2).to_csv(TABLES / "tank_grades_rq2.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.round(2).to_string())
    print(kinds[kinds.set == "test"].pivot_table(index=["category", "kind"], columns="method",
                                                 values="caught_or_hidden_pct").to_string())
    print(gm[gm.set == "test"].round(1).to_string())

    plot_examples(det, events)
    test = gm[gm.set == "test"].pivot(index="context", columns="method", values="agree_with_truth_pct")
    test[["raw"] + METHODS].plot.bar(figsize=(8, 4), rot=0)
    plt.ylabel("% of grades matching the true water")
    plt.title("polyptik grade at sensitivity 3, test tanks, checked every 6 h")
    plt.ylim(0, 105)
    plt.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    plt.tight_layout()
    plt.savefig(FIGURES / "rq2_grades.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    # --summary redoes the tables and figures from the saved parquet files
    if "--summary" in sys.argv:
        summarize(pd.read_parquet(TANK / "detections.parquet"), pd.read_parquet(TANK / "grades.parquet"),
                  pd.read_csv(TANK / "events.csv"))
    else:
        main()
