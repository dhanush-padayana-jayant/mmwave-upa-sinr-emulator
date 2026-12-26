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

## What is in this repository

| File | What it does |
|---|---|
| `mmwave_upa_simulator_and_sinr_predictor.py` | Monte Carlo simulator of a 2D uniform planar array (UPA) base station in a 2 km² Poisson-distributed network, plus a Random Forest that predicts UPA SINR from a single-element reference antenna and the array geometry. |
| `upa_spacing_sweep_template.py` | The same simulator with a fixed element spacing *d* (dx = dz = d). Replace the `__D__`, `__LABEL__` and `__CSV__` placeholders to make one script per spacing. |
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

Python · NumPy · pandas · scikit-learn · Matplotlib · LaTeX (thesis)

## Author

**Dhanush Padayana Jayant**: M.Tech ECE, IIT Bhilai · B.Tech CSE (Data Science), Presidency University, Bangalore
[LinkedIn](https://www.linkedin.com/in/dhanush-padayana-jayant)
