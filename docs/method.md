# Wind turbine early fault detection — method and honest results

## Data
CARE to Compare v6 (Fraunhofer IEE, CC BY-SA 4.0, doi:10.5281/zenodo.15846963): 10-minute SCADA,
one year of training data per dataset followed by a prediction window that contains either a
real fault from the operator's logbook or normal operation.

| Farm | Role | Turbines | Real faults | Normal periods | Sensors |
|---|---|---|---|---|---|
| A (onshore, Portugal, EDP open data) | tuning | 5 | 12 (gearbox, generator bearing, hydraulic group, transformer) | 10 | 86 |
| B (offshore, Germany) | held-out test | 9 | 6 (transformer cell overheating ×3, rotor/main bearing ×3) | 9 | 257 |

Farm C (17.8 GB) was not used.

**Data issue found in farm A.** Since v5 the dataset authors mark every labelled anomaly window in
farm A with status 4 ("downtime"), even though the turbine is producing power. The official CARE
score drops abnormal-status rows, so on farm A it would score each fault on zero rows. In farm A
the status column also gives away where the fault is. Farm A is therefore scored on all prediction
rows, and the detector never reads status in the prediction window (a test enforces this).
Farm B keeps the official status filter.

## Method
1. **Normal behaviour model (NBM)** per turbine. Every component temperature (24 per turbine:
   gearbox, bearings, generator windings, transformer, hydraulics, converter...) is predicted from
   the operating conditions: power, wind speed, rotor and generator speed, pitch, ambient, plus
   1 h / 3 h / 12 h trailing means of power for thermal inertia. The model is an additive spline
   model with a ridge penalty, fitted to all sensors at once. The sensor's own past is never an
   input, so the model cannot follow a slow drift and hide it.
2. Trained on the turbine's own normal-status year, minus rows with production wind and no power.
   The last 20 % of that normal data is held out to standardise residuals (median / MAD) and to
   calibrate the alarm threshold. No fault label is used for fitting or calibration.
3. **Score** = maximum over sensors of the 6 h mean of the positive residual z, i.e. "running
   hotter than the conditions explain". An alarm is raised above the 99th percentile of that score
   on the held-out normal data.
4. **Hybrid**: NBM alarm **or** the paper's Isolation Forest (PCA 99 % + IF, contamination 0.09).
   The NBM names a component; the forest catches changes across many sensors at once.
5. **CARE score** ([care.py](../src/windfault/care.py)), implemented from the paper and unit-tested:
   coverage F0.5, earliness, event-level F0.5 (an alarm counts as an event once a counter reaches
   72 = 12 h sustained), and accuracy on normal periods, with accuracy weighted ×2.

## Protocol
Everything was chosen on farm A: the model family, hot-only vs. two-sided, per-sensor vs.
global threshold, masking to production rows, combining with the forest, the smoothing window and
the quantile. The full ablation is in [wind_ablation_farmA.csv](../reports/wind_ablation_farmA.csv)
(216 settings). Rule: pick the family with the best median CARE, then its best setting.

Disclosure: farm B was scored once with a first NBM-only version (CARE 0.469, below random). That
result drove the decision to redesign, using farm A only, and farm B was then scored once more with
the frozen final design. No setting was compared on farm B.

## Results
| | Farm A (tuning) CARE | events caught | false-alarm periods | **Farm B (held-out) CARE** | events caught | false-alarm periods |
|---|---|---|---|---|---|---|
| **Hybrid NBM + IF (ours)** | 0.653 | 6/12 | 0/10 | **0.581** | **5/6** | 3/9 |
| NBM alone (ours) | 0.583 | 4/12 | 0/10 | 0.528 | 3/6 | 2/9 |
| Isolation Forest (paper baseline) | 0.641 | 5/12 | 0/10 | 0.584 | 3/6 | 1/9 |
| Random | 0.500 | 4/12 | 4/10 | 0.554 | 3/6 | 3/9 |
| All normal / all anomaly | 0 / 0 | | | 0 / 0 | | |

For reference, the paper's tuned autoencoder NBM scores 0.66 over all 95 datasets of the three
farms. That figure is not directly comparable to a single farm.

**Reading:**
- On the held-out farm the hybrid catches 5 of 6 real faults, most of them 12–36 days before the
  fault. The forest alone catches 3.
- It pays for that with more false-alarm periods (3/9 vs 1/9). The overall CARE score ties the
  baseline rather than beating it.
- Random reaches 0.55 on farm B: with 15 datasets, differences of ±0.03 are noise.

## Limitations, stated plainly
- **Naming the failed component is weak.** The top NBM sensor matched the failed component in
  3 of 18 faults:
  - A-40 generator bearing → bearing sensor, but through a sensor reading pinned at 205 °C, not a
    thermal drift;
  - A-45 hydraulic group → hydraulic oil temperature;
  - B-34 transformer cell → transformer cell temperature, but the alarm came 0.7 days after the
    fault.

  Bearing faults on farm B surfaced on the slip-ring temperature.
- Several farm A faults (gearbox ×2, transformer, hydraulic ×3) show no temperature signature above
  the noise. They need vibration or oil-debris data, which this dataset does not have.
- Small samples: 12 + 6 faults.

## Next steps that would move the number
- A sensor-health check (stuck or saturated values) as a separate alarm class. Event A-40 is a
  sensor failure that an operator wants flagged as one, not as overheating.
- Fault-type-specific models: transformer temperatures for transformer faults.
- Farm C (17.8 GB) as a third farm.
