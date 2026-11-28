"""Design ablation on the tuning farm (A) only — produces reports/wind_ablation_farmA.csv.

Variants: per-sensor vs. global threshold, hot-only vs. two-sided residuals,
masking to production rows, and combination with the Isolation Forest
(none / or / and), each over the smoothing x quantile grid: 216 settings.
Selection rule used for the final design: best median CARE per family, then
that family's best setting.

Usage : python -m windfault.ablation
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from windfault import wind
from windfault.config import REPORTS


def run() -> pd.DataFrame:
    farm = wind.FARMS[wind.DEV_FARM]
    data = wind.process_farm(wind.DEV_FARM)
    producing = {}
    for eid in data:
        p = wind.load_dataset(farm.name, eid)[farm.power].astype(float)
        producing[eid] = (p > 0.02 * np.nanquantile(p, 0.99)).to_numpy()

    def predictions(per_sensor, hot, op_only, w, q, combine):
        preds = {}
        for eid, d in data.items():
            z = d["nbm"].z.copy()
            if hot:
                z = z.clip(lower=0)
            if op_only:
                z[~producing[eid]] = np.nan
            zs = z.rolling(w, min_periods=1).mean()
            if op_only:
                zs = zs.ffill().fillna(0)
            a, cal = zs.abs(), d["nbm"].calib
            if per_sensor:
                p = (a > a[cal].quantile(q)).any(axis=1).to_numpy()
            else:
                s = a.max(axis=1)
                p = (s > np.quantile(s[cal], q)).to_numpy()
            if combine == "or":
                p = p | d["iforest"]
            elif combine == "and":
                p = p & d["iforest"]
            preds[eid] = p
        return preds

    rows = []
    for per, hot, op, w, q, comb in itertools.product(
            (0, 1), (0, 1), (0, 1), wind.SMOOTH_GRID, wind.QUANTILE_GRID, ("none", "or", "and")):
        s = wind.score_predictions(data, farm, predictions(per, hot, op, w, q, comb))
        rows.append(dict(per_sensor=per, hot=hot, op=op, w=w, q=q, comb=comb, **s))
    out = pd.DataFrame(rows).sort_values("care", ascending=False)
    out.to_csv(REPORTS / "wind_ablation_farmA.csv")
    return out


if __name__ == "__main__":
    r = run()
    print(r.groupby(["per_sensor", "hot", "op", "comb"]).care.agg(["max", "median"])
          .sort_values("median").to_string())
