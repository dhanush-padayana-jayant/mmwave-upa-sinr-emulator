# mmWave 28 GHz UPA SINR Simulation and ML Emulator

Python code from my M.Tech thesis at **IIT Bhilai** (Electronics and Communication Engineering), supervised by **Dr. Aditya Singh**:
*ML-Based Network SINR Emulation for 28 GHz 5G Base-Station Antenna Arrays.*

The idea: evaluating a base-station antenna array design by Monte Carlo simulation is slow, because every design has to be re-simulated. This project simulates a 28 GHz 5G network, then trains machine-learning models to predict the downlink SINR (signal-to-interference-plus-noise ratio) of an antenna array directly, avoiding repeated simulation runs.

## Thesis results

| Model | nRMSE | RMSE | R² |
|---|---|---|---|
| Random Forest | 0.68% | 0.24 dB | 0.9990 |
| Linear Regression | 1.51% | 0.52 dB | 0.9949 |

Dataset: about 1.58 million simulation records across 80 antenna-array configurations, evaluated on a held-out 70/30 train/test split. nRMSE is range-normalised: RMSE / (y_max − y_min) × 100.

## Model benchmark: more models, unseen antenna arrays, conformal intervals, speed

`benchmark_models.py` adds LightGBM, XGBoost and a PyTorch residual MLP next to Linear Regression and Random Forest, and tests generalisation to antenna arrays the models never saw.

**Setup.** A *configuration* is an array size and spacing, `(Nx, Nz, d)` with `dx = dz = d` wavelengths, `Nx, Nz` in {2, 4, 6, 8, 10, 12, 16} and `d` in {lambda/4, lambda/2, 3lambda/4, lambda, 5lambda/4}. The script picks 80 of the 245 possible configurations and runs the thesis simulator 5,000 times for each, giving 393,479 records. Features and target are the ones the thesis script uses (13 features, target `UPA_SINR_dB`). Two splits are compared:

- **random 70/30** over records (all 80 configurations appear in training and test), and
- **unseen arrays**: 64 configurations for training, the other 16 for testing. The same `Nx`, `Nz` and `d` values still appear in training, only not in these combinations.

Every model is fitted on 80% of its training rows; the other 20% calibrate a split-conformal 90% interval. Percentile columns are absolute SINR error in dB (5th / 50th / 95th).

**Random 70/30 split** (118,044 test records)

| Model | nRMSE | RMSE | R2 | abs. error p5 / p50 / p95 (dB) | 90% interval coverage | us per row (batch of 10,000) |
|---|---|---|---|---|---|---|
| Linear Regression | 5.76% | 5.28 dB | 0.8909 | 0.21 / 2.26 / 12.22 | 89.7% | 0.0 |
| Random Forest | 4.68% | 4.28 dB | 0.9282 | 0.09 / 1.25 / 10.04 | 89.8% | 24.8 |
| LightGBM | 4.50% | 4.12 dB | 0.9335 | 0.08 / 1.16 / 9.65 | 89.7% | 14.5 |
| XGBoost | 4.51% | 4.13 dB | 0.9331 | 0.07 / 1.10 / 9.65 | 89.7% | 6.3 |
| PyTorch Residual MLP | 4.43% | 4.06 dB | 0.9356 | 0.06 / 1.05 / 9.43 | 89.7% | 1.6 |

**Unseen-array split** (78,667 test records from 16 unseen configurations)

| Model | nRMSE | RMSE | R2 | abs. error p5 / p50 / p95 (dB) | 90% interval coverage | us per row (batch of 10,000) |
|---|---|---|---|---|---|---|
| Linear Regression | 5.85% | 5.12 dB | 0.8958 | 0.21 / 2.34 / 11.71 | 90.7% | 0.0 |
| Random Forest | 5.02% | 4.39 dB | 0.9234 | 0.18 / 1.89 / 10.04 | 89.3% | 9.8 |
| LightGBM | 4.59% | 4.02 dB | 0.9358 | 0.13 / 1.43 / 9.27 | 90.0% | 13.1 |
| XGBoost | 4.65% | 4.07 dB | 0.9343 | 0.13 / 1.49 / 9.35 | 89.8% | 5.9 |
| PyTorch Residual MLP | 4.35% | 3.81 dB | 0.9424 | 0.06 / 1.00 / 8.87 | 90.9% | 1.6 |

![benchmark](benchmark.png)

**Speed.** The simulator took about 171 us per record on this 2-core CPU machine. The surrogates took 0.04 to 25 us per row in batches of 10,000 (table above), which is roughly 7x (Random Forest, random-split run) to about 107x (PyTorch MLP) faster per row. Two caveats: the surrogate's inputs include the reference-antenna measurements (`Ref_*`), which come from the same simulation, so the saving applies to evaluating additional array designs rather than replacing the whole network simulation; and single-row calls are much slower than batches (Random Forest about 23 ms per call, mostly parallel-job overhead).

**Reading the results honestly**
- LightGBM, XGBoost and the MLP are close to each other (nRMSE 4.4 to 4.7% across both splits) and come from one run with one seed, so I would not call one clearly better. Random Forest is somewhat worse on unseen arrays (5.0%). The MLP had the lowest nRMSE in both splits.
- Accuracy on unseen arrays is about the same as on the random split, but the test combinations reuse `Nx`, `Nz` and `d` values seen in training, so this tests interpolation between array designs, not entirely new geometries.
- Conformal coverage is close to the 90% target on both splits (89.3 to 90.9%).
- **These numbers are not the thesis table.** They come from a new dataset made with the same simulator. Running the original single-script pipeline in this repository as written (50,000 random designs, Random Forest, 70/30 split) gave R2 0.923, RMSE 4.25 dB, nRMSE 5.05%. The thesis results above (0.68% nRMSE, R2 0.9990) were obtained on the 1.58M-record thesis dataset, which is not included here, and I could not reproduce them from the code in this repository. The difference is unexplained.

Run it: `pip install -r requirements.txt && python benchmark_models.py` (about 8 minutes on 2 cores; writes to `results/`). `benchmark_results.csv`, `benchmark_meta.json` and `benchmark.png` in this repository are the run behind the tables (the script writes them to `results/`; they sit at the repository root here).

## What is in this repository

| File | What it does |
|---|---|
| `mmwave_upa_simulator_and_sinr_predictor.py` | Monte Carlo simulator of a 2D uniform planar array (UPA) base station in a 2 km² Poisson-distributed network, plus a Random Forest that predicts UPA SINR from a single-element reference antenna and the array geometry. |
| `upa_spacing_sweep_template.py` | The same simulator with a fixed element spacing *d* (dx = dz = d). Replace the `__D__`, `__LABEL__` and `__CSV__` placeholders to make one script per spacing. |
| `benchmark_models.py` | LightGBM, XGBoost, PyTorch MLP, unseen-array split, conformal intervals and speed benchmark (see above). |
| `compare_spacings.py` | Loads the five spacing runs (λ/4, λ/2, 3λ/4, λ, 5λ/4), prints a summary table and draws six comparison plots. |

### Simulation model

- **Network:** base stations drawn from a Poisson point process (15–120 BS/km²) over a 2 km² circular area; the serving cell is the one with the lowest path loss.
- **Channel:** NYU 28 GHz three-state model (outage / LOS / NLOS) with multipath clusters.
- **Antenna:** 3GPP single-element pattern multiplied by an exact 2D array factor, sin(NΨ/2) / (N sin(Ψ/2)), in azimuth and elevation. The array auto-steers to the strongest cluster.
- **Design parameters varied per run:** Nx, Nz ∈ {2, 4, 6, 8, 10, 12, 16}, and element spacing.
- **Outputs per run:** serving distance and path loss, reference-antenna and UPA gain, INR and SINR, and the locked steering angles.
- **System parameters:** 28 GHz, 30 dBm transmit power, 500 MHz bandwidth, 7 dB noise figure.

## Setup and usage

```bash
pip install -r requirements.txt

# 1. Simulator + Random Forest SINR predictor (runs 50,000 iterations)
python mmwave_upa_simulator_and_sinr_predictor.py

# 2. Spacing sweep: make one script per spacing from the template
sed 's/__D__/0.50/; s/__LABEL__/lambda\/2/; s/__CSV__/mmWave_UPA_d0p50.csv/' \
    upa_spacing_sweep_template.py > upa_d_0p50.py
python upa_d_0p50.py          # repeat for 0.25, 0.75, 1.00, 1.25

# 3. Compare all spacings (needs the five CSV files)
python compare_spacings.py
```

CSV outputs and figures are written to the working directory.

## Tech

Python · NumPy · pandas · scikit-learn · LightGBM · XGBoost · PyTorch · Matplotlib · LaTeX (thesis)

## Author

**Dhanush Padayana Jayant**: M.Tech ECE, IIT Bhilai · B.Tech CSE (Data Science), Presidency University, Bangalore
[LinkedIn](https://www.linkedin.com/in/dhanush-padayana-jayant)
