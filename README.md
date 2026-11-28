# Wind turbine early fault detection from SCADA

[![ci](https://github.com/snehabasker/wind-fault-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/snehabasker/wind-fault-detection/actions/workflows/ci.yml)

Can 10-minute SCADA data flag a real wind turbine fault weeks before it happens? This project
tests that question on the public **CARE to Compare** benchmark: 18 real faults taken from operator
logbooks across two wind farms. Results are scored with the benchmark's own metric against the
paper's baseline.

![Generator bearing failure flagged before the fault](reports/wind_showcase.png)

## Headline (held-out offshore farm, 6 real faults, 9 normal periods)

| | CARE score | real faults flagged | normal periods with a false alarm |
|---|---|---|---|
| **Hybrid NBM + Isolation Forest (this repo)** | **0.581** | **5 / 6**, most 12–36 days before the fault | 3 / 9 |
| NBM alone | 0.528 | 3 / 6 | 2 / 9 |
| Isolation Forest (paper baseline) | 0.584 | 3 / 6 | 1 / 9 |
| Random | 0.554 | 3 / 6 | 3 / 9 |

**Honest reading:** the hybrid catches more real faults, earlier, than the baseline but raises more
false alarms, so the overall CARE score is a **tie**, not a win. With 15 test periods, ±0.03 is noise.

## How it works
1. **Normal behaviour model (NBM), per turbine.** Each of 24 component temperatures (gearbox,
   bearings, generator windings, transformer, hydraulics, converter) is predicted from the operating
   conditions: power, wind, rotor speed, pitch, ambient, plus trailing power means for thermal
   inertia. The model is an additive spline model with a ridge penalty. The sensor's own past is
   never an input, so a slow drift can't be absorbed by the model.
2. **Calibrated on normal data only.** The model is trained on the turbine's own normal-status
   year. The last 20 % is held out to standardise residuals and set the alarm threshold. No fault
   label is used.
3. **Alarm** when a component runs hotter than its conditions explain, sustained over 6 h. This is
   OR-combined with an Isolation Forest that catches changes across many sensors at once.
4. **CARE score** ([`care.py`](src/windfault/care.py)), implemented from the paper and unit-tested:
   coverage, earliness, event-level false alarms (an alarm counts once it is sustained for 12 h),
   and accuracy on normal periods.

**Protocol:** every design choice was made on farm A (onshore, 12 faults) using a 216-setting
ablation ([`ablation.py`](src/windfault/ablation.py),
[results](reports/wind_ablation_farmA.csv)), then frozen and applied to farm B.

## Findings worth knowing
- **A labelling issue in the benchmark.** Since v5, every labelled fault window in farm A is marked
  status 4 ("downtime") although the turbines are producing power. The official score drops those
  rows, so it would score every farm A fault on zero rows. In farm A the status column also gives
  away where the fault is. Farm A is therefore scored on all rows, and a test enforces that the
  detector never reads status at prediction time.
- **The showcase is a sensor failure, not a thermal drift.** The generator bearing sensor jumps to
  205 °C (never above 99 °C in a year of training) 8.5 days before the bearing fails. The alarm is
  real and early, but it is the kind an operator wants labelled "sensor fault".
- **Naming the failed component is weak:** the top sensor matched the failed component in 3 of
  18 faults. Several gearbox and hydraulic faults have no temperature signature at all and would
  need vibration or oil-debris data.

Full method, results for both farms, disclosure of how often the test farm was scored, and next
steps: **[docs/method.md](docs/method.md)**.

## Run it
```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"      # Linux/macOS: .venv/bin/pip
python -m windfault.download_care          # farms A + B only, ~560 MB of the 5.5 GB zip via HTTP range
python -m windfault.wind                   # ~5 min on a laptop CPU -> reports/wind_metrics.json + figure
python -m windfault.ablation               # farm A design ablation (216 settings)
pytest && ruff check .                     # tests run on synthetic turbines, no data needed
```

## Data
CARE to Compare v6, Fraunhofer IEE, CC BY-SA 4.0, doi:[10.5281/zenodo.15846963](https://doi.org/10.5281/zenodo.15846963).
Gück et al., "CARE to Compare: A Real-World Benchmark Dataset for Early Fault Detection in Wind
Turbine Data", *Data* 9(12):138, 2024. No data is redistributed here.
