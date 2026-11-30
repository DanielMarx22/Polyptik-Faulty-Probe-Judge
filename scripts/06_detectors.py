"""rq1: can rules, an unsupervised model and supervised trees find the imos bad flags?

detectors, trained separately for temperature and salinity:
  - qartod rules (gross range, spike, rate of change, flat line, climatology)
  - isolation forest (unsupervised, never sees a flag)
  - random forest and histogram gradient boosting (supervised on imos flags)

only in-water, quality-checked readings are used. on-deck readings are almost all
flagged and trivially easy, so they would make every model look great.
train / validation / test are split by deployment, not by row, because
neighbouring 10-minute readings are nearly identical and a row split would leak.

good readings are subsampled (every flagged reading is kept) and carry a weight
of 1 / sampling rate, so all metrics are estimates for the full data.

outputs:
  results/tables/detector_metrics_rq1.csv
  results/tables/detector_importance_rq1.csv
  results/figures/rq1_pr_curves.png
  results/figures/rq1_importance.png
  cs523_data/models/detectors.joblib   (used by 07_eval_tank.py)
"""
import time

import dask
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from config import FEATURES_IMOS, FIGURES, MODELS, SEED, TABLES

VARS = ["temp", "salinity"]
# shape-of-change features only. absolute level is left out so the model can
# later be used on tanks, which sit at different temperatures than the reef.
FEATURES = ["rate_10min", "rate_1h", "rate_3h", "spike", "consec_count",
            "roll_std_1h", "roll_range_1h", "diff_roll_1h",
            "roll_std_6h", "roll_range_6h", "diff_roll_6h",
            "roll_std_24h", "roll_range_24h", "diff_roll_24h",
            "norm_diff", "norm_zscore"]
GOOD_RATE = {"train": 0.02, "val": 0.02, "test": 0.05}

# qartod thresholds in ocean units (deg c, psu), adapted to 10-minute data.
# spike and flat line use (suspect, fail); rate floor stops a calm 24 h window
# from making every tiny step look like a jump.
QARTOD = {
    "temp":     {"range": (-2.0, 40.0), "spike": (0.5, 1.5), "rate_floor": 0.05, "flat": (6, 18)},
    "salinity": {"range": (2.0, 42.0),  "spike": (0.3, 1.0), "rate_floor": 0.02, "flat": (6, 18)},
    # ph is only used on tanks (07), the reef ph mooring is 3-hourly
    "ph":       {"range": (6.5, 9.5),   "spike": (0.1, 0.3), "rate_floor": 0.01, "flat": (6, 18)},
}


def qartod(df, var):
    """0 pass, 1 suspect, 2 fail, the worst result over all tests."""
    t = QARTOD[var]
    spike = df.spike.abs()
    fail = (~df.value.between(*t["range"])) | (spike > t["spike"][1]) | (df.consec_count >= t["flat"][1])
    suspect = ((spike > t["spike"][0])
               | (df.rate_10min.abs() > 3 * df.roll_std_24h.clip(lower=t["rate_floor"]))
               | (df.consec_count >= t["flat"][0])
               | (df.norm_zscore.abs() > 3))   # climatology test: outside mean +- 3 sd
    return np.where(fail, 2, np.where(suspect, 1, 0))


def load_file(path, idx, good_rate):
    """in-water checked rows of one file, good rows subsampled, flagged runs numbered."""
    df = pd.read_parquet(path, columns=["time", "value", "variable", "quality", "in_water"] + FEATURES)
    df = df[df.in_water & (df.quality >= 0) & df.variable.isin(VARS)].sort_values(["variable", "time"])
    if df.empty:
        return None
    flagged = (df.quality >= 1).values
    # a flagged run continues while the previous row is flagged, same variable, <= 15 min back
    cont = (np.r_[False, flagged[:-1]] & (df.variable.values == np.r_[None, df.variable.values[:-1]])
            & (df.time.diff().dt.total_seconds().fillna(1e9).values <= 900))
    run = np.cumsum(flagged & ~cont)
    df["run"] = np.where(flagged, idx * 1_000_000 + run, -1)
    rng = np.random.default_rng([SEED, idx])
    keep = flagged | (rng.random(len(df)) < good_rate)
    df = df[keep].drop(columns=["in_water", "time"])
    df["y"] = (df.quality >= 1).astype(np.int8)
    df["w"] = np.where(df.y == 1, 1.0, 1.0 / good_rate).astype(np.float32)
    df[FEATURES] = df[FEATURES].astype(np.float32)
    return df


def split_files():
    """random 60 / 15 / 25 split of deployments."""
    # gbrwis is 3-hourly, so its 10-minute features are mostly empty; leave it out
    files = pd.DataFrame({"path": [p for p in sorted(FEATURES_IMOS.glob("site=*/*.parquet"))
                                   if p.parent.name != "site=GBRWIS"]})
    # deployment id sits in the file name, e.g. ..._GBRHIS-0805-SBE39-12_END...
    files["deployment"] = files.path.map(lambda p: p.parent.name + "/" + p.name.split("_FV01_")[-1].split("-")[1])
    deps = np.array(sorted(files.deployment.unique()), dtype=object)
    rng = np.random.default_rng(SEED)
    rng.shuffle(deps)
    cut1, cut2 = int(0.60 * len(deps)), int(0.75 * len(deps))
    part = {d: "train" for d in deps[:cut1]} | {d: "val" for d in deps[cut1:cut2]} | {d: "test" for d in deps[cut2:]}
    files["part"] = files.deployment.map(part)
    return files


def load_part(files, part):
    rows = files[files.part == part]
    tasks = [dask.delayed(load_file)(p, i, GOOD_RATE[part]) for i, p in zip(rows.index, rows.path)]
    return pd.concat([d for d in dask.compute(*tasks, scheduler="processes") if d is not None],
                     ignore_index=True)


def best_threshold(y, score, w):
    """threshold with the best weighted f1 on the validation set."""
    p, r, t = precision_recall_curve(y, score, sample_weight=w)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return t[np.argmax(f1[:-1])]


def scores(model, kind, X):
    # isolation forest: lower score_samples = more unusual, flip so high = bad
    if kind == "isolation_forest":
        return -model.score_samples(X.fillna(0))
    if kind == "random_forest":
        return model.predict_proba(X.fillna(0))[:, 1]
    return model.predict_proba(X)[:, 1]


def evaluate(df, score, pred, model_name, var):
    y, w = df.y.values, df.w.values
    tp = w[(pred == 1) & (y == 1)].sum()
    fp = w[(pred == 1) & (y == 0)].sum()
    fn = w[(pred == 0) & (y == 1)].sum()
    prec, rec = tp / max(tp + fp, 1e-12), tp / max(tp + fn, 1e-12)
    # event recall: share of flagged runs with at least one reading caught
    runs = pd.Series(pred[y == 1], index=df.run.values[y == 1]).groupby(level=0).max()
    return {"variable": var, "model": model_name,
            "test_rows_est": round(w.sum()), "flagged_pct": round(100 * w[y == 1].sum() / w.sum(), 3),
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "roc_auc": roc_auc_score(y, score, sample_weight=w),
            "pr_auc": average_precision_score(y, score, sample_weight=w),
            "flag_runs": len(runs), "event_recall": runs.mean(),
            "alarm_rate_pct": 100 * w[pred == 1].sum() / w.sum()}


def main():
    t0 = time.time()
    files = split_files()
    print(files.groupby("part").agg(files=("path", "size"), deployments=("deployment", "nunique")))
    data = {part: load_part(files, part) for part in ["train", "val", "test"]}
    for part, d in data.items():
        print(f"{part}: {len(d):,} sampled rows, ~{d.w.sum():,.0f} real rows, {d.y.sum():,} flagged")
    print(f"loading took {time.time() - t0:.0f} s")

    metrics, importance, curves, saved = [], [], {}, {}
    for var in VARS:
        tr, va, te = (data[p][data[p].variable == var] for p in ["train", "val", "test"])
        Xtr, Xva, Xte = tr[FEATURES], va[FEATURES], te[FEATURES]

        # isolation forest sees a uniform sample: drop flagged rows down to the good-row rate
        rng = np.random.default_rng(SEED)
        uniform = (tr.y == 0) | (rng.random(len(tr)) < GOOD_RATE["train"])
        models = {
            "isolation_forest": IsolationForest(n_estimators=200, max_samples=512, n_jobs=-1,
                                                random_state=SEED).fit(Xtr[uniform].fillna(0)),
            "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=10, n_jobs=-1,
                                                    random_state=SEED).fit(Xtr.fillna(0), tr.y, sample_weight=tr.w),
            # small leaves + l2 so it doesn't memorise the few deployments that hold most flags
            "gradient_boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
                                                                min_samples_leaf=200, l2_regularization=1.0,
                                                                random_state=SEED).fit(Xtr, tr.y, sample_weight=tr.w),
        }

        # qartod has fixed rules, any suspect or fail counts as a flag
        q = qartod(te, var)
        metrics.append(evaluate(te, q, (q >= 1).astype(int), "qartod", var))
        curves[(var, "qartod")] = precision_recall_curve(te.y, q, sample_weight=te.w)

        for name, model in models.items():
            sva = scores(model, name, Xva)
            thr = best_threshold(va.y, sva, va.w)
            s = scores(model, name, Xte)
            metrics.append(evaluate(te, s, (s >= thr).astype(int), name, var)
                           | {"threshold": thr, "val_pr_auc": average_precision_score(va.y, sva, sample_weight=va.w)})
            curves[(var, name)] = precision_recall_curve(te.y, s, sample_weight=te.w)
            saved[(var, name)] = (model, thr, metrics[-1]["val_pr_auc"])
        importance += [{"variable": var, "feature": f, "importance": v}
                       for f, v in zip(FEATURES, models["random_forest"].feature_importances_)]
        print(pd.DataFrame(metrics[-4:]).round(3).to_string())

    TABLES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(TABLES / "detector_metrics_rq1.csv", index=False)
    imp = pd.DataFrame(importance)
    imp.to_csv(TABLES / "detector_importance_rq1.csv", index=False)
    # the supervised model with the best validation pr-auc goes on to the tank stage (07)
    best = {v: max(["random_forest", "gradient_boosting"], key=lambda m: saved[(v, m)][2]) for v in VARS}
    print("models kept for tanks:", best)
    joblib.dump({"features": FEATURES, "kind": best,
                 "models": {v: saved[(v, best[v])][:2] for v in VARS}}, MODELS / "detectors.joblib")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, var in zip(axes, VARS):
        for name in ["qartod", "isolation_forest", "random_forest", "gradient_boosting"]:
            p, r, _ = curves[(var, name)]
            ax.plot(r, p, lw=1.5, label=name.replace("_", " "))
        ax.set_title(f"{var}: precision vs recall on held-out deployments")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_ylim(0, 1.02)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "rq1_pr_curves.png", dpi=130)
    plt.close(fig)

    piv = imp.pivot(index="feature", columns="variable", values="importance").sort_values("salinity")
    piv.plot.barh(figsize=(7, 5.5))
    plt.title("random forest feature importance")
    plt.xlabel("mean decrease in impurity")
    plt.tight_layout()
    plt.savefig(FIGURES / "rq1_importance.png", dpi=130)
    plt.close()
    print(f"06 took {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
