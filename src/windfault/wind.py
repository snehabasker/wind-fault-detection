"""Early fault detection on real wind turbine SCADA (CARE to Compare).

Normal behaviour model (NBM), the standard approach in wind condition
monitoring:

1. For every turbine dataset, learn each component temperature (gearbox,
   bearings, generator, transformer, hydraulics, converter...) from operating
   conditions only: power, wind speed, rotor speed, pitch, ambient temperature,
   plus trailing means of power and ambient to capture thermal inertia.
   The target's own past is never an input, so the model cannot hide a slow
   drift by tracking it (the trap that made the ETT forecaster no better than
   persistence).
2. Train on the turbine's own year of normal-status data (status 0/2, minus
   rows that produce no power in production wind). The last 20 % of that
   normal data is held out to standardise residuals and calibrate the alarm
   threshold — no fault label is used anywhere in fitting or calibration.
3. Anomaly score = max over sensors of the smoothed, robust z-score of the
   residual. Alarm when it exceeds a high quantile of the calibration score.
4. Evaluate with the CARE score (see care.py) and report, per real fault,
   how many days before the fault the alarm became critical and which sensor
   drove it.

Protocol: the two hyper-parameters (smoothing window, threshold quantile) are
chosen on wind farm A, then frozen and applied unchanged to wind farm B, which
is the held-out test.

Usage : python -m windfault.wind
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from windfault import care
from windfault.config import ARTIFACTS, RAW, REPORTS, SEED

CARE_DIR = RAW / "care" / "CARE_To_Compare"
NORMAL_STATUS = (0, 2)
CALIB_FRACTION = 0.2
FIT_STRIDE = 2           # fit on every 2nd normal row: 10-min neighbours are near-duplicates
SMOOTH_GRID = (6, 36, 144)            # rows of 10 min: 1 h, 6 h, 24 h
QUANTILE_GRID = (0.99, 0.995, 0.999)
DEV_FARM, TEST_FARM = "A", "B"


@dataclass(frozen=True)
class Farm:
    name: str
    ambient: str
    wind: str
    power: str
    rotor: str
    pitch: str
    extra_drivers: tuple[str, ...] = ()
    # Farm A (v5+) marks each labelled anomaly window as status 4 even while the
    # turbine produces power, so status-filtered scoring would see no event rows.
    # For A we therefore score every prediction row; B keeps the official filter.
    evaluate_all_rows: bool = False
    exclude_targets: tuple[str, ...] = field(default=())

    @property
    def drivers(self) -> list[str]:
        return [self.ambient, self.wind, self.power, self.rotor, self.pitch, *self.extra_drivers]


FARMS = {
    "A": Farm("A", ambient="sensor_0_avg", wind="wind_speed_3_avg", power="power_30_avg",
              rotor="sensor_52_avg", pitch="sensor_5_avg", extra_drivers=("sensor_18_avg",),
              evaluate_all_rows=True),
    "B": Farm("B", ambient="sensor_8_avg", wind="wind_speed_61_avg", power="power_62_avg",
              rotor="sensor_25_avg", pitch="sensor_10_avg", extra_drivers=("sensor_20_avg",)),
}


# --------------------------------------------------------------------------- data

def farm_dir(farm: str):
    return CARE_DIR / f"Wind Farm {farm}"


def event_info(farm: str) -> pd.DataFrame:
    ev = pd.read_csv(farm_dir(farm) / "event_info.csv", sep=";")
    return ev.rename(columns={"asset": "asset_id"})


def feature_descriptions(farm: str) -> dict[str, str]:
    fd = pd.read_csv(farm_dir(farm) / "feature_description.csv", sep=";", encoding="latin-1")
    return dict(zip(fd.sensor_name, fd.description.str.strip()))


def temperature_targets(farm: Farm, columns: list[str]) -> list[str]:
    """Average-value temperature sensors, minus the ambient driver."""
    fd = pd.read_csv(farm_dir(farm.name) / "feature_description.csv", sep=";", encoding="latin-1")
    temps = fd[fd.description.str.contains("emperature", case=False)].sensor_name
    cols = [f"{s}_avg" for s in temps if f"{s}_avg" in columns]
    return [c for c in cols if c != farm.ambient and c not in farm.exclude_targets]


def load_dataset(farm: str, event_id: int) -> pd.DataFrame:
    df = pd.read_csv(farm_dir(farm) / "datasets" / f"{event_id}.csv", sep=";")
    df["time_stamp"] = pd.to_datetime(df.time_stamp)
    return df.sort_values("id").reset_index(drop=True)


# --------------------------------------------------------------------------- model

def driver_features(df: pd.DataFrame, farm: Farm) -> pd.DataFrame:
    x = df[farm.drivers].astype(float).copy()
    p = df[farm.power].astype(float)
    for w in (6, 18, 72):                      # 1 h, 3 h, 12 h of thermal inertia
        x[f"power_mean_{w}"] = p.rolling(w, min_periods=1).mean()
    x["rotor_mean_6"] = df[farm.rotor].astype(float).rolling(6, min_periods=1).mean()
    x["ambient_mean_36"] = df[farm.ambient].astype(float).rolling(36, min_periods=1).mean()
    return x


def training_mask(df: pd.DataFrame, farm: Farm) -> np.ndarray:
    """Normal-status training rows, minus 'no power in production wind' rows."""
    p = df[farm.power].astype(float)
    ws = df[farm.wind].astype(float)
    p_ref = np.nanquantile(p[df.train_test == "train"], 0.99)
    implausible = ws.between(4.0, 20.0) & (p <= 0.01 * p_ref)
    return ((df.train_test == "train") & df.status_type_id.isin(NORMAL_STATUS)
            & ~implausible).to_numpy()


@dataclass
class NBMResult:
    z: pd.DataFrame          # robust residual z-score per target, all rows
    calib: np.ndarray        # bool, rows used for calibration
    targets: list[str]


def nbm_model():
    """Additive spline model: smooth non-linear response to each driver, all sensors at once.

    Chosen over gradient boosting (tried first): ~80x faster, because one ridge
    solve fits all sensors at once, and each driver's effect is a smooth curve
    that can be inspected. Like trees, it is flat outside the training range
    (SplineTransformer's default extrapolation='constant'), so conditions never
    seen in a turbine's normal year are not modelled well.
    """
    return make_pipeline(StandardScaler(), SplineTransformer(n_knots=8, degree=3), Ridge(alpha=1.0))


def fit_nbm(df: pd.DataFrame, farm: Farm) -> NBMResult:
    x = driver_features(df, farm).ffill().fillna(0.0)
    targets = [t for t in temperature_targets(farm, list(df.columns)) if df[t].notna().mean() > 0.9]
    y = df[targets].astype(float).ffill().bfill()
    normal_idx = np.flatnonzero(training_mask(df, farm))
    n_cal = int(len(normal_idx) * CALIB_FRACTION)
    fit_idx, cal_idx = normal_idx[:-n_cal], normal_idx[-n_cal:]

    model = nbm_model().fit(x.iloc[fit_idx[::FIT_STRIDE]], y.iloc[fit_idx[::FIT_STRIDE]])
    resid = y - model.predict(x)
    med = resid.iloc[cal_idx].median()
    mad = (resid.iloc[cal_idx] - med).abs().median() * 1.4826
    z = (resid - med) / mad.clip(lower=0.1)      # 0.1 °C floor: some sensors report whole degrees
    calib = np.zeros(len(df), dtype=bool)
    calib[cal_idx] = True
    return NBMResult(z, calib, targets)


def anomaly_score(z: pd.DataFrame, window: int, hot_only: bool = True) -> tuple[pd.Series, pd.DataFrame]:
    """Max over sensors of the smoothed residual z. Hot-only: a component running
    hotter than its conditions explain is the failure signature; running cooler is
    mostly the model, not the machine (chosen on farm A, see docs/wind.md)."""
    zs = (z.clip(lower=0) if hot_only else z).rolling(window, min_periods=1).mean()
    return zs.abs().max(axis=1).fillna(0.0), zs


def calibrated_threshold(score: pd.Series, calib: np.ndarray, q: float) -> float:
    return float(np.quantile(score[calib], q))


# --------------------------------------------------------------------------- baselines

def iforest_scores(df: pd.DataFrame, farm: Farm) -> np.ndarray:
    """Paper baseline: PCA (99 % variance) + Isolation Forest, contamination 0.09."""
    sensors = [c for c in df.columns if c not in ("time_stamp", "asset_id", "id", "train_test",
                                                  "status_type_id")]
    x = df[sensors].astype(float).ffill().fillna(0.0)
    train = training_mask(df, farm)
    model = make_pipeline(StandardScaler(), PCA(n_components=0.99, random_state=SEED),
                          IsolationForest(n_estimators=100, contamination=0.09, random_state=SEED))
    model.fit(x[train][::FIT_STRIDE])
    return model.predict(x) == -1


# --------------------------------------------------------------------------- evaluation

def _result(df, ev_row, farm: Farm, pred_all: np.ndarray) -> care.DatasetResult:
    pm = (df.train_test == "prediction").to_numpy()
    sub = df[pm]
    normal = (np.ones(len(sub), dtype=bool) if farm.evaluate_all_rows
              else sub.status_type_id.isin(NORMAL_STATUS).to_numpy())
    in_event = sub.id.between(ev_row.event_start_id, ev_row.event_end_id).to_numpy()
    return care.DatasetResult(int(ev_row.event_id), ev_row.event_label == "anomaly",
                              np.asarray(pred_all)[pm].astype(bool), normal, in_event)


def first_alarm(r: care.DatasetResult, times: pd.Series) -> pd.Timestamp | None:
    crit = care.criticality(r.pred, r.normal_status)
    hit = np.flatnonzero(crit >= care.CRITICALITY_THRESHOLD)
    return times.iloc[hit[0]] if len(hit) else None


def process_farm(farm_name: str) -> dict:
    """Fit the NBM per dataset once; keep what every (window, q) setting needs."""
    farm = FARMS[farm_name]
    desc = feature_descriptions(farm_name)
    out = {}
    for _, ev in event_info(farm_name).sort_values("event_id").iterrows():
        df = load_dataset(farm_name, int(ev.event_id))
        nbm = fit_nbm(df, farm)
        rng = np.random.default_rng(SEED + int(ev.event_id))
        out[int(ev.event_id)] = {
            "ev": ev, "nbm": nbm, "df": df[["id", "time_stamp", "train_test", "status_type_id"]],
            "iforest": iforest_scores(df, farm),
            "random": rng.random(len(df)) < 0.5,
            "desc": desc,
        }
        print(f"farm {farm_name} event {int(ev.event_id):>3} {ev.event_label:<7} "
              f"{len(nbm.targets)} sensors modelled")
    return out


def nbm_predictions(data: dict, window: int, q: float) -> dict[int, np.ndarray]:
    preds = {}
    for eid, d in data.items():
        score, _ = anomaly_score(d["nbm"].z, window)
        preds[eid] = (score > calibrated_threshold(score, d["nbm"].calib, q)).to_numpy()
    return preds


def hybrid_predictions(data: dict, window: int, q: float) -> dict[int, np.ndarray]:
    """NBM (explains which component) OR Isolation Forest (catches multivariate
    state changes no single temperature shows)."""
    nbm = nbm_predictions(data, window, q)
    return {eid: nbm[eid] | d["iforest"] for eid, d in data.items()}


def score_predictions(data: dict, farm: Farm, preds: dict[int, np.ndarray]) -> dict:
    results = [_result(d["df"], d["ev"], farm, preds[eid]) for eid, d in data.items()]
    return care.care_score(results)


def fault_report(data: dict, farm: Farm, window: int, q: float) -> list[dict]:
    """Per real fault: alarm lead time and the sensor that drove it."""
    rows = []
    for eid, d in data.items():
        ev = d["ev"]
        if ev.event_label != "anomaly":
            continue
        score, zs = anomaly_score(d["nbm"].z, window)
        nbm_pred = (score > calibrated_threshold(score, d["nbm"].calib, q)).to_numpy()
        pm = (d["df"].train_test == "prediction").to_numpy()
        r_nbm = _result(d["df"], ev, farm, nbm_pred)
        r = _result(d["df"], ev, farm, nbm_pred | d["iforest"])
        times = d["df"].time_stamp[pm].reset_index(drop=True)
        t0 = first_alarm(r, times)
        fault = pd.Timestamp(ev.event_end)
        top = None
        if r_nbm.pred.any():
            flagged = zs[pm].reset_index(drop=True)[r_nbm.pred]
            col = flagged.abs().mean().idxmax()
            top = {"sensor": col, "description": d["desc"].get(col.removesuffix("_avg"), col),
                   "direction": "hot" if flagged[col].mean() > 0 else "cold"}
        rows.append({
            "event_id": eid, "failure": ev.event_description,
            "anomaly_window_days": round((fault - pd.Timestamp(ev.event_start)).total_seconds() / 86400, 1),
            "alarm_raised": t0 is not None,
            "lead_time_days": round((fault - t0).total_seconds() / 86400, 1) if t0 is not None else None,
            "nbm_alarm_alone": first_alarm(r_nbm, times) is not None,
            "top_sensor": top,
        })
    return rows


def run() -> dict:
    data = {f: process_farm(f) for f in (DEV_FARM, TEST_FARM)}

    # Selection on the dev farm only; the test farm is scored once, at the frozen setting.
    dev = data[DEV_FARM]
    grid = {f"w{w}_q{q}": score_predictions(dev, FARMS[DEV_FARM], hybrid_predictions(dev, w, q))
            for w in SMOOTH_GRID for q in QUANTILE_GRID}
    best = max(grid, key=lambda k: grid[k]["care"])
    w_sel, q_sel = int(best.split("_")[0][1:]), float(best.split("_q")[1])

    report = {
        "dataset": "CARE to Compare v6 (Fraunhofer IEE, CC BY-SA 4.0), doi:10.5281/zenodo.15846963",
        "protocol": f"design and hyper-parameters chosen on farm {DEV_FARM}, frozen, applied to farm "
                    f"{TEST_FARM}",
        "selected": {"smoothing_rows": w_sel, "smoothing_hours": w_sel / 6, "threshold_quantile": q_sel},
        "farms": {},
        "dev_grid": grid,
    }
    for f, d in data.items():
        farm = FARMS[f]
        constant = {v: {e: np.full(len(x["df"]), v) for e, x in d.items()} for v in (False, True)}
        report["farms"][f] = {
            "role": "dev (tuning)" if f == DEV_FARM else "held-out test",
            "evaluation_rows": "all prediction rows (status labels leak the fault window, see docs)"
                               if farm.evaluate_all_rows else "normal-status rows (official)",
            "n_anomaly_events": int(sum(x["ev"].event_label == "anomaly" for x in d.values())),
            "n_normal_events": int(sum(x["ev"].event_label == "normal" for x in d.values())),
            "scores": {
                "hybrid nbm+iforest (ours)": score_predictions(d, farm, hybrid_predictions(d, w_sel, q_sel)),
                "nbm alone (ours)": score_predictions(d, farm, nbm_predictions(d, w_sel, q_sel)),
                "isolation_forest (paper baseline)": score_predictions(
                    d, farm, {e: x["iforest"] for e, x in d.items()}),
                "random": score_predictions(d, farm, {e: x["random"] for e, x in d.items()}),
                "all_normal": score_predictions(d, farm, constant[False]),
                "all_anomaly": score_predictions(d, farm, constant[True]),
            },
            "faults": fault_report(d, farm, w_sel, q_sel),
        }

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "wind_metrics.json").write_text(json.dumps(report, indent=2, default=str))
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    plot_showcase(data, report, w_sel, q_sel)
    return report


# --------------------------------------------------------------------------- figure

SHOWCASE = ("A", 40)   # generator bearing failure: the alarm comes from the bearing's own sensor
SHOWCASE_NOTE = ("sensor pinned at 205 °C (never above 99 °C in a year of training): a failing "
                 "sensor/connection on the failing bearing, not a gradual thermal drift")


def plot_showcase(data: dict, report: dict, window: int, q: float, showcase=SHOWCASE) -> None:
    """Figure for one fault where the NBM's explanation matches the failed component.

    Curated on purpose and labelled as such: it illustrates what an operator would
    see, the benchmark tables carry the unbiased numbers.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates
    import matplotlib.pyplot as plt

    farm_name, eid = showcase
    fr = next(r for r in report["farms"][farm_name]["faults"] if r["event_id"] == eid)
    if not fr["top_sensor"]:
        return
    d = data[farm_name][fr["event_id"]]
    ev, nbm = d["ev"], d["nbm"]
    score, zs = anomaly_score(nbm.z, window)
    thr = calibrated_threshold(score, nbm.calib, q)
    sensor = fr["top_sensor"]["sensor"]
    df = load_dataset(farm_name, fr["event_id"])
    t = df.time_stamp
    start = pd.Timestamp(ev.event_start) - pd.Timedelta(days=30)
    m = (t >= start).to_numpy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [1.2, 1]})
    ink, muted, accent = "#1f2328", "#8c959f", "#0b6e99"
    ax1.plot(t[m], df[sensor][m], color=accent, lw=0.8, label="measured")
    ax1.set_ylabel("°C")
    role = "tuning farm" if farm_name == DEV_FARM else "held-out farm"
    ax1.set_title(f"Wind farm {farm_name} ({role}), event {fr['event_id']}: {fr['failure']} — "
                  f"{fr['top_sensor']['description']}", loc="left", fontsize=11, color=ink)
    ax2.plot(t[m], zs[sensor][m], color=accent, lw=1.0, label="residual z (smoothed)")
    ax2.axhline(thr, color=ink, lw=0.8, ls="--")
    ax2.text(t[m].iloc[0], thr, " alarm threshold (calibrated on held-out normal data)", va="bottom",
             fontsize=8, color=ink)
    ax2.set_ylabel("z vs. normal behaviour")
    for ax in (ax1, ax2):
        ax.axvspan(pd.Timestamp(ev.event_start), pd.Timestamp(ev.event_end), color=muted, alpha=0.15)
        ax.axvline(pd.Timestamp(ev.event_end), color=ink, lw=1.0)
        ax.spines[["top", "right"]].set_visible(False)
    ax1.text(pd.Timestamp(ev.event_end), ax1.get_ylim()[1], " fault", va="top", fontsize=9, color=ink)
    ax1.text(pd.Timestamp(ev.event_start), ax1.get_ylim()[1] * 0.85, " labelled anomaly window", va="top",
             fontsize=8, color=muted)
    pm = (df.train_test == "prediction").to_numpy()
    r = _result(df, ev, FARMS[farm_name], (score > thr).to_numpy())
    t0 = first_alarm(r, t[pm].reset_index(drop=True))
    if t0 is not None:
        lead = (pd.Timestamp(ev.event_end) - t0).total_seconds() / 86400
        ax2.axvline(t0, color=accent, lw=1.2)
        ax2.text(t0, ax2.get_ylim()[1], f" NBM critical alarm (12 h sustained): {lead:.1f} days before fault",
                 va="top", fontsize=9, color=accent)
    if showcase == SHOWCASE:
        ax1.text(0.01, 0.97, SHOWCASE_NOTE, transform=ax1.transAxes, va="top", fontsize=8.5, color=ink)
    loc = matplotlib.dates.AutoDateLocator()
    ax2.xaxis.set_major_locator(loc)
    ax2.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(loc))
    fig.tight_layout()
    fig.savefig(REPORTS / "wind_showcase.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    rep = run()
    for f, v in rep["farms"].items():
        print(f"\nfarm {f} ({v['role']}):")
        for name, s in v["scores"].items():
            print(f"  {name:<36} CARE {s['care']:.3f}  detected {s['events_detected']}  "
                  f"false-alarm events {s['false_alarm_events']}")
        for r in v["faults"]:
            print(f"  event {r['event_id']:>3} {str(r['failure'])[:40]:<40} lead "
                  f"{r['lead_time_days']} d  top {r['top_sensor'] and r['top_sensor']['description']}")
