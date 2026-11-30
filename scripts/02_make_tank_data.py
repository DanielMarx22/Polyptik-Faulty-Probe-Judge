"""generate realistic reef-tank sensor data with known events.

simulated dataset with known ground truth. each simulated tank has:
  - a simple physical model of the water (heater + thermostat, heat loss to the
    room, lights, photosynthesis driving ph, evaporation + auto top-off (ato)
    driving salinity)
  - real events that change the water itself (bad water change, ato stuck on,
    ato stopped, heater stuck on, power cut)
  - sensor faults that only change what the probe reports (spike, stuck,
    drift, offset, calibration fluid, probe out of water)

readings are every 10 minutes, like a neptune apex. because every event is
placed with deterministic timing, every reading has a known label.

two sets are made with different settings (tank sizes, event strength), so the
detector can be tuned on one and tested on the other:
    tune: 100 tanks x 28 days     test: 100 tanks x 28 days
"""
import gsw
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES, SEED, TABLES, TANK

DAYS = 28
PER_DAY = 144          # 10-minute readings per day
STEP_H = 10 / 60       # one step in hours
N_TANKS = 100
NO_EVENT_SHARE = 0.2   # some tanks get no events, to measure false alarms

SETS = {
    "tune": {"gallons": [20, 40, 75], "strength": (0.7, 1.0)},
    "test": {"gallons": [30, 55, 90, 150], "strength": (0.5, 1.3)},
}

# event behavior: targeted probes, duration (hours), and magnitude at strength 1.0
SENSOR_FAULTS = {
    "spike":        {"vars": ["temp", "ph", "salinity"], "hours": (1 / 6, 1 / 3)},
    "stuck":        {"vars": ["temp", "ph", "salinity"], "hours": (6, 48)},
    "drift":        {"vars": ["temp", "ph", "salinity"], "hours": (48, 168)},
    "offset":       {"vars": ["temp", "ph", "salinity"], "hours": (12, 72)},
    "calibration":  {"vars": ["ph", "salinity"],         "hours": (0.5, 1)},
    "out_of_water": {"vars": ["temp", "ph", "salinity"], "hours": (1 / 6, 1)},
}
REAL_EVENTS = {
    "bad_water_change": {"vars": ["salinity", "temp"], "hours": (0.5, 1.5)},
    "ato_stuck_on":     {"vars": ["salinity"],         "hours": (1, 5)},
    "ato_stopped":      {"vars": ["salinity"],         "hours": (48, 120)},
    "heater_stuck_on":  {"vars": ["temp"],             "hours": (3, 10)},
    "power_cut":        {"vars": ["temp", "ph"],       "hours": (2, 8)},
}
# size of a fault at strength 1.0, per probe
FAULT_SIZE = {"temp": 3.0, "ph": 0.4, "salinity": 0.003}
NOISE = {"temp": 0.05, "ph": 0.01, "salinity": 0.0002}
DECIMALS = {"temp": 1, "ph": 2, "salinity": 4}


def ppt_to_sg(ppt):
    """salinity (ppt) -> specific gravity at 25 c, same as the imos cleaning."""
    return gsw.rho(np.asarray(ppt) * 35.16504 / 35.0, 25.0, 0) / 997.05


def random_tank(rng, tank_id, settings):
    return {
        "tank_id": tank_id,
        "gallons": int(rng.choice(settings["gallons"])),
        "setpoint": rng.uniform(77, 79),          # heater setpoint, f
        "room": rng.uniform(70, 74),              # room temperature, f
        "heater_rate": rng.uniform(1.0, 2.0),     # f per hour when heater is on
        "lights_on": int(rng.integers(9, 13)),    # hour lights come on
        "photoperiod": int(rng.integers(8, 11)),  # hours of light
        "ph_base": rng.uniform(7.85, 8.05),       # night-time ph
        "ph_swing": rng.uniform(0.15, 0.30),      # day-night ph swing
        "salinity": rng.uniform(34, 35.5),        # ppt
        "evap": rng.uniform(0.01, 0.03),          # fraction of water lost per day
        "ato_gph": rng.uniform(2, 5),             # ato pump, gallons per hour
    }


def plan_events(rng, tank_id, settings):
    """pick 1-3 non-overlapping events: 3 clean days start, 2 clean days recovery,
    and nothing in final day."""
    if rng.random() < NO_EVENT_SHARE:
        return []
    events = []
    cursor = 3 * PER_DAY
    for _ in range(rng.integers(1, 4)):
        if rng.random() < 0.5:
            category, table = "sensor_fault", SENSOR_FAULTS
        else:
            category, table = "real_event", REAL_EVENTS
        kind = str(rng.choice(list(table)))
        spec = table[kind]
        hours = rng.uniform(*spec["hours"])
        start = int(cursor + rng.integers(0, 3 * PER_DAY))
        end = start + max(1, round(hours / STEP_H))
        if end > (DAYS - 1) * PER_DAY:
            break
        cursor = end + 2 * PER_DAY
        # sensor faults hit one probe; real events hit everything they touch
        variables = [str(rng.choice(spec["vars"]))] if category == "sensor_fault" else spec["vars"]
        events.append({
            "event_id": f"{tank_id}-e{len(events)}",
            "tank_id": tank_id,
            "category": category,
            "kind": kind,
            "variables": ",".join(variables),
            "start": start,
            "end": end,
            "strength": rng.uniform(*settings["strength"]),
            "sign": int(rng.choice([-1, 1])),
        })
    return events


def simulate_water(tank, events):
    """step the tank forward in 10-minute steps. returns true water parameters."""
    n = DAYS * PER_DAY
    times = pd.date_range("2026-01-05", periods=n, freq="10min")
    hour = times.hour + times.minute / 60
    out = {k: np.empty(n) for k in ["temp", "ph", "salinity", "room"]}

    temp, ph = tank["setpoint"], tank["ph_base"]
    water, salt = 1.0, tank["salinity"]    # water = fraction of full volume; salt = ppt * water
    heater, ato = False, False

    for i in range(n):
        active = {e["kind"]: e for e in events
                  if e["category"] == "real_event" and e["start"] <= i < e["end"]}
        power = "power_cut" not in active
        lights = power and tank["lights_on"] <= hour[i] < tank["lights_on"] + tank["photoperiod"]
        room = tank["room"] + 1.5 * np.sin(2 * np.pi * (hour[i] - 9) / 24)  # warmest ~3pm

        # heater with a +-0.2 f thermostat
        if "heater_stuck_on" in active:
            heater = True
        elif not power or temp > tank["setpoint"] + 0.2:
            heater = False
        elif temp < tank["setpoint"] - 0.2:
            heater = True

        # temperature: lose heat to room, gain from heater, pumps, lights
        dT = 0.1 * (room - temp)
        if heater:
            dT += tank["heater_rate"]
        if power:
            dT += 0.2 + (0.15 if lights else 0.0)
        temp += dT * STEP_H

        # ph follows photosynthesis with ~3h lag; co2 builds if pumps off
        target = tank["ph_base"] + (tank["ph_swing"] if lights else 0.0)
        if not power:
            target -= 0.25
        ph += (target - ph) * STEP_H / 3

        # salinity: evaporation removes fresh water, ato replenishes
        water -= tank["evap"] / 24 * STEP_H
        if "ato_stuck_on" in active:
            ato = True
        elif "ato_stopped" in active or not power:
            ato = False
        elif water < 0.997:           # float switch drops
            ato = True
        elif water >= 1.0:
            ato = False
        pump = tank["ato_gph"] / tank["gallons"] * STEP_H
        if "ato_stuck_on" in active:
            water += pump             # keeps pumping no matter what
        elif ato:
            water = min(1.0, water + pump)  # float switch stops it at full
        if water > 1.0:               # overflow carries salty water away
            salt -= (water - 1.0) * salt / water
            water = 1.0

        # water change with badly mixed salt water (low salinity, a bit cold)
        if "bad_water_change" in active:
            e = active["bad_water_change"]
            share = 0.2 * e["strength"] / (e["end"] - e["start"])
            mix_salinity = tank["salinity"] - 10 * e["strength"]
            salt = salt * (1 - share) + share * mix_salinity * water
            temp = temp * (1 - share) + share * (tank["setpoint"] - 3)

        out["temp"][i], out["ph"][i] = temp, ph
        out["salinity"][i] = salt / water
        out["room"][i] = room

    out["salinity"] = ppt_to_sg(out["salinity"])
    return times, out


def add_fault(values, event, room, rng):
    """change what probe reports during sensor fault without altering water."""
    var = event["variables"]
    s, e = event["start"], event["end"]
    size = FAULT_SIZE[var] * event["strength"] * event["sign"]
    kind = event["kind"]

    if kind == "spike":
        values[s:e] += size * 1.5
    elif kind == "stuck":
        values[s:e] = values[s]
    elif kind == "drift":
        values[s:e] += np.linspace(0, size, e - s)
    elif kind == "offset":
        values[s:e] += size
    elif kind == "calibration":
        # first buffer, then second buffer
        half = s + (e - s) // 2
        first, second = (7.0, 10.0) if var == "ph" else (1.000, ppt_to_sg(35.0))
        values[s:half] = first + rng.normal(0, NOISE[var], half - s)
        values[half:e] = second + rng.normal(0, NOISE[var], e - half)
    elif kind == "out_of_water":
        steps = np.arange(e - s)
        if var == "temp":       # cools toward room air, ~15 min time constant
            values[s:e] = room[s:e] + (values[s] - room[s:e]) * np.exp(-steps / 1.5)
        elif var == "ph":       # a drying ph probe wanders
            values[s:e] = values[s] + np.cumsum(rng.normal(0, 0.08, e - s))
        else:                   # conductivity in air is zero -> reads fresh water
            values[s:e] = 1.000
    return values


def make_tank(rng, tank_id, set_name, settings):
    tank = random_tank(rng, tank_id, settings)
    events = plan_events(rng, tank_id, settings)
    times, true = simulate_water(tank, events)

    rows = []
    for var in ["temp", "ph", "salinity"]:
        measured = true[var] + rng.normal(0, NOISE[var], len(times))
        label = np.full(len(times), "clean", dtype=object)
        event_id = np.full(len(times), None, dtype=object)
        for ev in events:
            if var not in ev["variables"].split(","):
                continue
            if ev["category"] == "sensor_fault":
                measured = add_fault(measured, ev, true["room"], rng)
            else:
                # the water takes a while to settle after a real event
                label[ev["end"]:ev["end"] + PER_DAY] = "recovery"
                event_id[ev["end"]:ev["end"] + PER_DAY] = ev["event_id"]
            label[ev["start"]:ev["end"]] = ev["category"]
            event_id[ev["start"]:ev["end"]] = ev["event_id"]
        rows.append(pd.DataFrame({
            "set": set_name, "tank_id": tank_id, "time": times, "variable": var,
            "value": measured.round(DECIMALS[var]), "true_value": true[var],
            "label": label, "event_id": event_id,
        }))

    for ev in events:  # store times as timestamps too, easier to read
        ev["start_time"], ev["end_time"] = times[ev["start"]], times[ev["end"]]
        ev["set"] = set_name
    tank["set"] = set_name
    return pd.concat(rows, ignore_index=True), events, tank


def plot_examples(readings, events):
    """one panel per event kind: what the probe reported vs the real water."""
    kinds = list(SENSOR_FAULTS) + list(REAL_EVENTS)
    fig, axes = plt.subplots(4, 3, figsize=(15, 13))
    for ax, kind in zip(axes.flat, kinds):
        ev = events[events.kind == kind].iloc[0]
        var = ev.variables.split(",")[0]
        r = readings[(readings.tank_id == ev.tank_id) & (readings.variable == var)]
        pad = pd.Timedelta(hours=max(12, (ev.end_time - ev.start_time).total_seconds() / 3600))
        r = r[(r.time > ev.start_time - pad) & (r.time < ev.end_time + pad)]
        ax.plot(r.time, r.value, lw=1, label="probe reading")
        ax.plot(r.time, r.true_value, lw=1, ls="--", label="real water")
        ax.axvspan(ev.start_time, ev.end_time, color="red" if ev.category == "sensor_fault" else "orange", alpha=0.2)
        ax.set_title(f"{kind} ({ev.category.replace('_', ' ')}) - {var}")
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    axes.flat[0].legend()
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "tank_event_examples.png", dpi=120)


def main():
    rng = np.random.default_rng(SEED)
    TANK.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    all_readings, all_events, all_tanks = [], [], []
    for set_name, settings in SETS.items():
        for t in range(N_TANKS):
            readings, events, tank = make_tank(rng, f"{set_name}-{t:03d}", set_name, settings)
            all_readings.append(readings)
            all_events += events
            all_tanks.append(tank)
        print(f"{set_name}: {N_TANKS} tanks done")

    readings = pd.concat(all_readings, ignore_index=True)
    events = pd.DataFrame(all_events)
    tanks = pd.DataFrame(all_tanks)

    # microsecond timestamps so spark can read them too
    readings.to_parquet(TANK / "readings.parquet", index=False,
                        coerce_timestamps="us", allow_truncated_timestamps=True)
    events.to_csv(TANK / "events.csv", index=False)
    tanks.to_csv(TANK / "tanks.csv", index=False)

    summary = events.groupby(["set", "category", "kind"]).size().unstack("set", fill_value=0)
    summary.to_csv(TABLES / "tank_events_summary.csv")
    print(summary)
    print(f"{len(readings):,} readings, {len(events)} events")
    print(readings.groupby(["set", "label"]).size().unstack("label"))

    plot_examples(readings[readings.set == "test"], events[events.set == "test"])


if __name__ == "__main__":
    main()
