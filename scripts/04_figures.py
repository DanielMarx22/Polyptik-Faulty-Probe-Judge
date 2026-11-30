"""figures for the progress report, from the outputs of scripts 01-03.

  results/figures/imos_coverage.png          years of good data per site
  results/figures/imos_flag_example.png      one deployment with its imos flags
  results/figures/daily_range_reef_vs_tank.png
(tank_event_examples.png is made by 02_make_tank_data.py)
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import CLEAN_IMOS, FIGURES, TABLES

QUALITY_NAMES = {-1: "unchecked", 0: "good", 1: "suspect", 2: "bad"}
QUALITY_COLORS = {"good": "tab:blue", "suspect": "tab:orange", "bad": "tab:red", "unchecked": "grey"}


def coverage_figure():
    cov = pd.read_csv(TABLES / "imos_coverage.csv")
    cov = cov[cov.variable == "temp"].pivot_table(index="site", columns="year", values="good_rows", aggfunc="sum")
    plt.figure(figsize=(12, 4))
    sns.heatmap(cov / 1000, cmap="Blues", cbar_kws={"label": "good temperature readings (thousands, 10-min)"})
    plt.title("IMOS Great Barrier Reef moorings: good in-water temperature data per year")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(FIGURES / "imos_coverage.png", dpi=120)
    plt.close()


def flag_example_figure():
    """the salinity deployment with the most in-water flags, to show what imos marks as bad."""
    files = pd.read_csv(TABLES / "imos_files_cleaned.csv")
    best, best_count = None, -1
    for row in files[files.instrument.str.contains("SBE37")].itertuples():
        path = CLEAN_IMOS / f"site={row.site}" / row.file.replace(".nc", ".parquet")
        df = pd.read_parquet(path, columns=["variable", "quality", "in_water"])
        count = ((df.variable == "salinity") & (df.quality > 0) & df.in_water).sum()
        if count > best_count and count < 0.5 * (df.variable == "salinity").sum():
            best, best_count = (path, row), count

    path, row = best
    df = pd.read_parquet(path)
    df = df[df.variable.isin(["temp", "salinity"])]
    df["quality_name"] = df.quality.map(QUALITY_NAMES)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, var, unit in zip(axes, ["temp", "salinity"], ["deg F", "specific gravity"]):
        d = df[df.variable == var]
        for name, part in d.groupby("quality_name"):
            ax.scatter(part.time, part.aquarium_value, s=2, color=QUALITY_COLORS[name], label=name)
        ax.set_ylabel(f"{var} ({unit})")
        ax.legend(markerscale=5, loc="upper right")
    axes[0].set_title(f"{row.site} {row.deployment}, {row.instrument}: IMOS quality flags")
    fig.tight_layout()
    fig.savefig(FIGURES / "imos_flag_example.png", dpi=120)
    plt.close(fig)


def daily_range_figure():
    dr = pd.read_csv(TABLES / "daily_range_reef_vs_tank.csv")
    units = {"temp": "deg F", "ph": "pH units", "salinity": "specific gravity"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, var in zip(axes, ["temp", "ph", "salinity"]):
        d = dr[dr.variable == var].set_index("source")
        d[["median_daily_range", "p90_daily_range", "p99_daily_range"]].T.plot.bar(ax=ax, rot=0)
        ax.set_xticklabels(["median day", "90th pct", "99th pct"])
        ax.set_title(f"{var}: max - min within one day")
        ax.set_ylabel(units[var])
    fig.tight_layout()
    fig.savefig(FIGURES / "daily_range_reef_vs_tank.png", dpi=120)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    coverage_figure()
    flag_example_figure()
    daily_range_figure()
    print("figures saved to", FIGURES)


if __name__ == "__main__":
    main()
