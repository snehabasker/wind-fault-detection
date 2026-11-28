"""CARE score for early fault detection in wind turbine SCADA data.

Implements the score defined in Gück et al., "CARE to Compare: A Real-World
Benchmark Dataset for Early Fault Detection in Wind Turbine Data", Data 9(12),
138 (2024), section 4.1:

- Coverage    : point-wise F_0.5 inside anomaly datasets (normal-status rows only)
- Accuracy    : true-negative rate on normal datasets (normal-status rows only)
- Reliability : event-wise F_0.5, an event counts as "alarm raised" when the
                criticality counter reaches 72 (12 h of 10-min anomalies)
- Earliness   : weighted score, weight 1 in the first half of the anomaly event,
                falling linearly to 0 at the fault

CARE = (Cov + WS + EF + 2*Acc) / 5, with two special cases: 0 if nothing was
ever flagged, and mean Acc if mean Acc < 0.5.

Two readings of the paper made explicit here:
- Algorithm 1 prints the status test inverted relative to its own definition
  (s=1 is normal); we count on normal-status rows and hold the counter on
  abnormal ones, which is what the surrounding text describes.
- The weighted score uses the same normal-status filter as coverage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BETA = 0.5
CRITICALITY_THRESHOLD = 72
WEIGHTS = {"coverage": 1.0, "earliness": 1.0, "reliability": 1.0, "accuracy": 2.0}


@dataclass
class DatasetResult:
    """Prediction for the prediction window of one CARE dataset."""

    event_id: int
    is_anomaly: bool
    pred: np.ndarray            # bool, one per prediction row: anomaly flagged
    normal_status: np.ndarray   # bool, row counts in evaluation (status 0 or 2)
    in_event: np.ndarray        # bool, row lies in [event_start_id, event_end_id]


def fbeta(tp: int, fp: int, fn: int, beta: float = BETA) -> float:
    b2 = beta * beta
    denom = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / denom if denom else 0.0


def criticality(pred: np.ndarray, normal_status: np.ndarray) -> np.ndarray:
    """Counter that rises by 1 per flagged normal row, falls by 1 per unflagged one."""
    crit = np.zeros(len(pred), dtype=np.int64)
    c = 0
    for i, (p, s) in enumerate(zip(pred, normal_status)):
        if s:
            c = c + 1 if p else max(c - 1, 0)
        crit[i] = c
    return crit


def event_detected(r: DatasetResult, threshold: int = CRITICALITY_THRESHOLD) -> bool:
    return bool(criticality(r.pred, r.normal_status).max(initial=0) >= threshold)


def coverage(r: DatasetResult) -> float:
    m = r.normal_status
    g, p = r.in_event[m], r.pred[m]
    return fbeta(int((g & p).sum()), int((~g & p).sum()), int((g & ~p).sum()))


def accuracy(r: DatasetResult) -> float:
    p = r.pred[r.normal_status]
    return float((~p).mean()) if len(p) else 1.0


def earliness_weights(n: int) -> np.ndarray:
    """Weight per event row: 1 over the first half, linear down to 0 at the end."""
    if n == 0:
        return np.zeros(0)
    pos = np.arange(n) / max(n - 1, 1)
    return np.where(pos <= 0.5, 1.0, 2.0 * (1.0 - pos))


def weighted_score(r: DatasetResult) -> float:
    idx = np.flatnonzero(r.in_event)
    w = earliness_weights(len(idx))
    keep = r.normal_status[idx]
    w, p = w[keep], r.pred[idx][keep]
    return float((w * p).sum() / w.sum()) if w.sum() > 0 else 0.0


def care_score(results: list[DatasetResult], threshold: int = CRITICALITY_THRESHOLD) -> dict:
    anomalies = [r for r in results if r.is_anomaly]
    normals = [r for r in results if not r.is_anomaly]
    cov = float(np.mean([coverage(r) for r in anomalies])) if anomalies else 0.0
    ws = float(np.mean([weighted_score(r) for r in anomalies])) if anomalies else 0.0
    acc = float(np.mean([accuracy(r) for r in normals])) if normals else 1.0
    detected = {r.event_id: event_detected(r, threshold) for r in results}
    tp = sum(detected[r.event_id] for r in anomalies)
    fp = sum(detected[r.event_id] for r in normals)
    fn = len(anomalies) - tp
    ef = fbeta(tp, fp, fn)

    if not any(r.pred[r.normal_status].any() for r in results):
        care, case = 0.0, "nothing flagged"
    elif acc < 0.5:
        care, case = acc, "accuracy below 0.5"
    else:
        wsum = sum(WEIGHTS.values())
        care = (WEIGHTS["coverage"] * cov + WEIGHTS["earliness"] * ws
                + WEIGHTS["reliability"] * ef + WEIGHTS["accuracy"] * acc) / wsum
        case = "weighted average"
    return {
        "care": round(care, 4), "case": case,
        "coverage_f05": round(cov, 4), "earliness_ws": round(ws, 4),
        "reliability_ef05": round(ef, 4), "accuracy_normal": round(acc, 4),
        "events_detected": f"{tp}/{len(anomalies)}", "false_alarm_events": f"{fp}/{len(normals)}",
    }
