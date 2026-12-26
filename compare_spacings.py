"""
Loads the 5 CSVs (d = lambda/4, lambda/2, 3lambda/4, lambda, 5lambda/4),
prints a summary table and draws comparison plots.
Run AFTER the five upa_d_*.py scripts.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [
    (0.25, "lambda/4",   "mmWave_UPA_d0p25.csv", "tab:purple"),
    (0.50, "lambda/2",   "mmWave_UPA_d0p50.csv", "tab:blue"),
    (0.75, "3*lambda/4", "mmWave_UPA_d0p75.csv", "tab:green"),
    (1.00, "lambda",     "mmWave_UPA_d1p00.csv", "tab:orange"),
    (1.25, "5*lambda/4", "mmWave_UPA_d1p25.csv", "tab:red"),
]

data = {d: pd.read_csv(f) for d, _, f, _ in RUNS}

# ---------- summary table ----------
rows = []
for d, lab, _, _ in RUNS:
    df = data[d]
    rows.append({
        "d/lambda": d, "d": lab, "runs": len(df),
        "Ref_SINR_mean_dB": df["Ref_SINR_dB"].mean(),
        "UPA_SINR_mean_dB": df["UPA_SINR_dB"].mean(),
        "UPA_SINR_5pct_dB": df["UPA_SINR_dB"].quantile(0.05),
        "UPA_SINR_median_dB": df["UPA_SINR_dB"].median(),
        "UPA_Gain_mean_dB": df["UPA_Gain_Serving_dB"].mean(),
        "UPA_INR_mean_dB": df["UPA_INR_dB"].mean(),
    })
summary = pd.DataFrame(rows).round(2)
summary.to_csv("summary_all_d.csv", index=False)
print(summary.to_string(index=False))

# ---------- plots ----------
fig, ax = plt.subplots(2, 3, figsize=(19, 10))
ax = ax.ravel()

# 1. Array-factor cut for 8x8 at each d (shows grating lobes when d > lambda/2)
ang = np.linspace(-90, 90, 4000)
N = 8
for d, lab, _, c in RUNS:
    psi = 2 * np.pi * d * (np.sin(np.deg2rad(ang)) - np.sin(np.deg2rad(15.0)))
    h = psi / 2
    s = np.sin(h)
    af = np.where(np.abs(s) < 1e-12, 1.0, np.sin(N * h) / (N * np.where(np.abs(s) < 1e-12, 1.0, s)))
    ax[0].plot(ang, 20 * np.log10(np.maximum(np.abs(af), 1e-4)), color=c, lw=1.3, label=f"d = {lab}")
ax[0].set_ylim(-40, 3)
ax[0].set_title("1. Array factor |sin(NΨ/2)/(N sin(Ψ/2))|, N=8, steer 15°")
ax[0].set_xlabel("Angle (deg)"); ax[0].set_ylabel("dB"); ax[0].grid(alpha=.4); ax[0].legend(fontsize=8)

# 2. SINR CDF
for d, lab, _, c in RUNS:
    v = np.sort(data[d]["UPA_SINR_dB"].values)
    ax[1].plot(v, np.linspace(0, 1, len(v)), color=c, lw=2, label=f"UPA d = {lab}")
v = np.sort(data[0.5]["Ref_SINR_dB"].values)
ax[1].plot(v, np.linspace(0, 1, len(v)), 'k:', lw=2, label="Reference 1x1")
ax[1].set_title("2. SINR CDF (all array sizes)"); ax[1].set_xlabel("SINR (dB)")
ax[1].set_ylabel("CDF"); ax[1].grid(alpha=.4); ax[1].legend(fontsize=8)

# 3. Mean SINR / gain vs d
ds = [d for d, *_ in RUNS]
ax[2].plot(ds, summary["UPA_SINR_mean_dB"], 'o-', color='navy', lw=2, label="Mean UPA SINR")
ax[2].plot(ds, summary["Ref_SINR_mean_dB"], 's--', color='k', label="Mean Ref SINR")
ax[2].plot(ds, summary["UPA_Gain_mean_dB"], '^-', color='crimson', label="Mean UPA serving gain")
ax[2].set_title("3. Mean metrics vs d/λ"); ax[2].set_xlabel("d/λ"); ax[2].set_ylabel("dB")
ax[2].set_xticks(ds); ax[2].grid(alpha=.4); ax[2].legend(fontsize=8)

# 4. Boxplot of UPA SINR
_box_labels = [lab for _, lab, _, _ in RUNS]
_box_data = [data[d]["UPA_SINR_dB"].values for d in ds]
try:  # matplotlib >= 3.9
    ax[3].boxplot(_box_data, tick_labels=_box_labels, showfliers=False)
except TypeError:  # older matplotlib
    ax[3].boxplot(_box_data, labels=_box_labels, showfliers=False)
ax[3].set_title("4. UPA SINR distribution per d"); ax[3].set_ylabel("SINR (dB)"); ax[3].grid(alpha=.4)

# 5. Mean UPA SINR vs number of elements per d
for d, lab, _, c in RUNS:
    g = data[d].groupby("Total_Elements")["UPA_SINR_dB"].mean()
    ax[4].plot(g.index, g.values, 'o-', color=c, label=f"d = {lab}")
ax[4].set_title("5. Mean UPA SINR vs total elements"); ax[4].set_xlabel("Nx·Nz")
ax[4].set_ylabel("dB"); ax[4].grid(alpha=.4); ax[4].legend(fontsize=8)

# 6. SINR improvement over reference
for d, lab, _, c in RUNS:
    imp = data[d]["UPA_SINR_dB"] - data[d]["Ref_SINR_dB"]
    v = np.sort(imp.values)
    ax[5].plot(v, np.linspace(0, 1, len(v)), color=c, lw=2, label=f"d = {lab}")
ax[5].set_title("6. SINR gain over reference (UPA − Ref)"); ax[5].set_xlabel("dB")
ax[5].set_ylabel("CDF"); ax[5].grid(alpha=.4); ax[5].legend(fontsize=8)

plt.tight_layout()
plt.savefig("comparison_all_d.png", dpi=140)
print("Saved comparison_all_d.png and summary_all_d.csv")
