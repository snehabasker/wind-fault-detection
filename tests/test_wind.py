"""Synthetic turbine with a planted bearing overheat; no network, no real data."""
import numpy as np
import pandas as pd
import pytest

from windfault import care, wind

N_TRAIN, N_PRED = 8000, 1500
EVENT = (N_TRAIN + 500, N_TRAIN + 1300)      # row ids of the labelled anomaly window
DRIFT_C = 6.0                                # °C of extra heat the failing bearing adds


def synthetic(seed=0, drift=DRIFT_C):
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_PRED
    t = np.arange(n)
    wind_speed = np.clip(7 + 3 * np.sin(t / 300) + rng.normal(0, 1, n), 0, 25)
    power = np.clip((wind_speed - 3) / 9, 0, 1) ** 1.5 * 2000
    ambient = 12 + 6 * np.sin(t / 144 * 2 * np.pi) + rng.normal(0, 0.3, n)
    rotor = np.clip(wind_speed * 1.6, 0, 16)
    p_lag = pd.Series(power).rolling(18, min_periods=1).mean().to_numpy()
    bearing = 30 + 0.6 * ambient + 0.012 * p_lag + rng.normal(0, 0.6, n)
    gearbox = 35 + 0.5 * ambient + 0.010 * p_lag + rng.normal(0, 0.6, n)
    ramp = np.zeros(n)
    s, e = EVENT
    ramp[s:e + 1] = np.linspace(0, drift, e - s + 1)
    bearing = bearing + ramp
    status = np.zeros(n, int)
    status[1000:1100] = 4                                    # a downtime in training
    df = pd.DataFrame({
        "time_stamp": pd.date_range("2022-01-01", periods=n, freq="10min").astype(str),
        "asset_id": 7, "id": t,
        "train_test": np.where(t < N_TRAIN, "train", "prediction"),
        "status_type_id": status,
        "sensor_8_avg": ambient, "wind_speed_61_avg": wind_speed, "power_62_avg": power,
        "sensor_25_avg": rotor, "sensor_10_avg": np.where(wind_speed > 12, 8.0, 0.0),
        "sensor_20_avg": rotor * 70,
        "sensor_51_avg": bearing, "sensor_34_avg": gearbox,
    })
    return df


@pytest.fixture
def farm_dir(tmp_path, monkeypatch):
    root = tmp_path / "CARE_To_Compare" / "Wind Farm B"
    (root / "datasets").mkdir(parents=True)
    pd.DataFrame({
        "sensor_name": ["sensor_8", "sensor_51", "sensor_34", "power_62"],
        "statistics_type": ["average"] * 4,
        "description": ["Outside temperature", "Rotor bearing temperature 1",
                        "Gearbox bearing temperature 1", "Active power"],
        "unit": ["C", "C", "C", "kW"], "is_angle": False, "is_counter": False,
    }).to_csv(root / "feature_description.csv", sep=";", index=False)
    synthetic(0).to_csv(root / "datasets" / "1.csv", sep=";", index=False)
    synthetic(1, drift=0.0).to_csv(root / "datasets" / "2.csv", sep=";", index=False)
    t = pd.date_range("2022-01-01", periods=N_TRAIN + N_PRED, freq="10min")
    pd.DataFrame({
        "asset_id": [7, 7], "event_id": [1, 2], "event_label": ["anomaly", "normal"],
        "event_start": [t[EVENT[0]], t[N_TRAIN + 100]], "event_start_id": [EVENT[0], N_TRAIN + 100],
        "event_end": [t[EVENT[1]], t[N_TRAIN + 1400]], "event_end_id": [EVENT[1], N_TRAIN + 1400],
        "event_description": ["Rotor bearing damage", None],
    }).to_csv(root / "event_info.csv", sep=";", index=False)
    monkeypatch.setattr(wind, "CARE_DIR", tmp_path / "CARE_To_Compare")
    return root


def test_targets_are_temperatures_without_ambient(farm_dir):
    cols = list(synthetic().columns)
    assert wind.temperature_targets(wind.FARMS["B"], cols) == ["sensor_51_avg", "sensor_34_avg"]


def test_training_mask_drops_abnormal_status_and_dead_power_and_prediction():
    df = synthetic()
    df.loc[2000:2009, "power_62_avg"] = 0.0
    df.loc[2000:2009, "wind_speed_61_avg"] = 10.0
    m = wind.training_mask(df, wind.FARMS["B"])
    assert not m[1000:1100].any()          # status 4
    assert not m[2000:2010].any()          # 10 m/s wind, no power
    assert not m[N_TRAIN:].any()           # prediction rows never train
    assert m[:1000].mean() > 0.95


def test_residuals_are_unit_scale_on_calibration_and_large_on_drift(farm_dir):
    df = synthetic()
    nbm = wind.fit_nbm(df, wind.FARMS["B"])
    z_cal = nbm.z.loc[nbm.calib, "sensor_51_avg"]
    assert abs(z_cal.median()) < 0.2 and 0.6 < z_cal.abs().quantile(0.5) / 0.6745 < 1.5
    late_event = nbm.z["sensor_51_avg"].iloc[EVENT[1] - 200:EVENT[1]]
    assert late_event.mean() > 5                         # ~6 °C drift / ~0.6 °C noise
    assert nbm.z["sensor_34_avg"].iloc[EVENT[1] - 200:EVENT[1]].abs().mean() < 1.5


def test_prediction_status_is_never_an_input(farm_dir):
    df = synthetic()
    df2 = df.copy()
    df2.loc[df2.train_test == "prediction", "status_type_id"] = 4
    z1 = wind.fit_nbm(df, wind.FARMS["B"]).z
    z2 = wind.fit_nbm(df2, wind.FARMS["B"]).z
    pd.testing.assert_frame_equal(z1, z2)


def test_end_to_end_detects_planted_fault_and_names_the_sensor(farm_dir):
    data = wind.process_farm("B")
    farm = wind.FARMS["B"]
    preds = wind.nbm_predictions(data, window=36, q=0.995)
    score = wind.score_predictions(data, farm, preds)
    assert score["events_detected"] == "1/1"
    assert score["false_alarm_events"] == "0/1"
    (fault,) = wind.fault_report(data, farm, window=36, q=0.995)
    assert fault["top_sensor"]["sensor"] == "sensor_51_avg"
    assert fault["top_sensor"]["direction"] == "hot"
    assert fault["alarm_raised"] and 0 < fault["lead_time_days"] < 6


def test_no_drift_no_alarm_event(farm_dir):
    df = synthetic(3, drift=0.0)
    farm = wind.FARMS["B"]
    nbm = wind.fit_nbm(df, farm)
    score, _ = wind.anomaly_score(nbm.z, 36)
    pred = (score > wind.calibrated_threshold(score, nbm.calib, 0.995)).to_numpy()
    pm = (df.train_test == "prediction").to_numpy()
    r = care.DatasetResult(3, False, pred[pm], np.ones(pm.sum(), bool), np.zeros(pm.sum(), bool))
    assert not care.event_detected(r)
