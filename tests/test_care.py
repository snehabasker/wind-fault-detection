import numpy as np
import pytest

from windfault import care


def result(eid, anomaly, pred, normal=None, in_event=None):
    pred = np.asarray(pred, dtype=bool)
    n = len(pred)
    normal = np.ones(n, bool) if normal is None else np.asarray(normal, bool)
    in_event = np.zeros(n, bool) if in_event is None else np.asarray(in_event, bool)
    return care.DatasetResult(eid, anomaly, pred, normal, in_event)


def test_fbeta_half_weights_precision():
    # tp=1, fp=0, fn=1: precision 1, recall 0.5 -> F0.5 = 1.25*0.5/(0.25+0.5) = 0.8333
    assert care.fbeta(1, 0, 1) == pytest.approx(0.8333, abs=1e-4)
    assert care.fbeta(0, 0, 0) == 0.0


def test_criticality_counts_up_down_and_holds_on_abnormal_status():
    pred = [1, 1, 0, 1, 1, 1]
    normal = [1, 1, 1, 0, 0, 1]
    assert care.criticality(np.array(pred, bool), np.array(normal, bool)).tolist() == [1, 2, 1, 1, 1, 2]


def test_criticality_never_negative():
    assert care.criticality(np.zeros(5, bool), np.ones(5, bool)).tolist() == [0] * 5


def test_event_needs_72_net_consecutive_flags():
    assert care.event_detected(result(1, True, [1] * 72))
    assert not care.event_detected(result(1, True, [1] * 71))
    # alternating flags never accumulate
    assert not care.event_detected(result(1, True, [1, 0] * 200))


def test_earliness_weights_flat_then_linear_to_zero():
    w = care.earliness_weights(5)  # positions 0, .25, .5, .75, 1
    assert w.tolist() == pytest.approx([1, 1, 1, 0.5, 0])
    assert care.earliness_weights(0).size == 0


def test_early_detection_beats_late_detection():
    n = 100
    in_event = np.ones(n, bool)
    early = np.r_[np.ones(50), np.zeros(50)]
    late = np.r_[np.zeros(50), np.ones(50)]
    assert care.weighted_score(result(1, True, early, in_event=in_event)) > \
        care.weighted_score(result(1, True, late, in_event=in_event))


def test_abnormal_status_rows_are_ignored():
    # flags only on abnormal-status rows: no effect on accuracy
    r = result(2, False, [1, 1, 0, 0], normal=[0, 0, 1, 1])
    assert care.accuracy(r) == 1.0


def test_special_cases():
    anomaly = result(1, True, [0] * 100, in_event=[1] * 100)
    normal = result(2, False, [0] * 100)
    assert care.care_score([anomaly, normal])["case"] == "nothing flagged"
    assert care.care_score([anomaly, normal])["care"] == 0.0

    flag_all_a = result(1, True, [1] * 100, in_event=[1] * 100)
    flag_all_n = result(2, False, [1] * 100)
    s = care.care_score([flag_all_a, flag_all_n])
    assert s["case"] == "accuracy below 0.5" and s["care"] == 0.0


def test_perfect_detector_scores_one():
    in_event = np.r_[np.zeros(100), np.ones(200)].astype(bool)
    a = result(1, True, in_event, in_event=in_event)
    n = result(2, False, np.zeros(300))
    s = care.care_score([a, n])
    # earliness < 1 is impossible to avoid only if late rows are unflagged; all flagged -> WS = 1
    assert s["coverage_f05"] == 1.0 and s["reliability_ef05"] == 1.0
    assert s["accuracy_normal"] == 1.0 and s["earliness_ws"] == 1.0
    assert s["care"] == 1.0
