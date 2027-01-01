"""Model benchmark for the mmWave UPA SINR emulator (extension of the thesis code).

What it does
  1. Builds a dataset from 80 antenna-array configurations. A configuration is
     (Nx, Nz, d) with d the element spacing in wavelengths (dx = dz = d).
     Each configuration gets `--iters` Monte Carlo runs from the thesis simulator.
  2. Trains Linear Regression, Random Forest, LightGBM, XGBoost and a PyTorch MLP
     on the thesis feature set to predict UPA_SINR_dB.
  3. Evaluates two splits: a random 70/30 split of records, and an unseen-array
     split (64 configurations for training, 16 completely unseen for testing).
  4. Adds split conformal prediction (90% intervals) and measures speed.

This is a NEW dataset made with the same simulator. It is not the 1.58M-record
thesis dataset, so numbers here are not directly comparable to the thesis table.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
import lightgbm as lgb
import xgboost as xgb
import torch
import torch.nn as nn

import mmwave_upa_simulator_and_sinr_predictor as sim

FEATURES = ['Ref_SINR_dB', 'Ref_INR_dB', 'Ref_Gain_Serving_dB', 'Serving_PathLoss_dB',
            'Serving_Dist_2D_m', 'Clusters_K', 'Nx', 'Nz', 'Total_Elements', 'dx_lambda',
            'dz_lambda', 'Locked_Azimuth_phi_deg', 'Locked_Elevation_theta_deg']
TARGET = 'UPA_SINR_dB'
SPACINGS = (0.25, 0.5, 0.75, 1.0, 1.25)   # lambda/4 ... 5 lambda/4, as in compare_spacings.py


def build_dataset(n_configs, iters, seed, cache):
    if os.path.exists(cache):
        return pd.read_csv(cache)
    cfg_space = [(nx, nz, d) for nx in sim.UPA2DSimConfig.nx_choices
                 for nz in sim.UPA2DSimConfig.nz_choices for d in SPACINGS]
    rng = np.random.RandomState(seed)
    chosen = [cfg_space[i] for i in rng.choice(len(cfg_space), n_configs, replace=False)]
    parts, t0 = [], time.time()
    for cid, (nx, nz, d) in enumerate(chosen):
        np.random.seed(seed * 1000 + cid)
        c = sim.UPA2DSimConfig(num_iterations=iters)
        df = sim.generate_50k_upa_dataset(c, design=(nx, nz, d, d), csv_filename=None, verbose=False)
        df['config_id'] = cid
        parts.append(df)
    data = pd.concat(parts, ignore_index=True)
    print(f"simulated {len(data):,} records over {n_configs} configurations in {time.time()-t0:.0f}s")
    data.to_csv(cache, index=False)
    return data


def nrmse(y, p):
    return root_mean_squared_error(y, p) / (y.max() - y.min()) * 100.0


class ResMLP(nn.Module):
    def __init__(self, d_in, width=128, blocks=3):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                                   nn.SiLU(), nn.Dropout(0.05), nn.Linear(width, width))
                                     for _ in range(blocks)])
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h).squeeze(-1)


class TorchRegressor:
    """Scikit-learn style wrapper: residual MLP, Huber loss, standardised inputs/target."""
    def __init__(self, epochs=30, seed=0):
        self.epochs, self.seed = epochs, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-8
        self.my, self.sy = y.mean(), y.std() + 1e-8
        Xt = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)
        yt = torch.tensor((y - self.my) / self.sy, dtype=torch.float32)
        self.net = ResMLP(X.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=self.epochs * ((len(Xt) + 1023) // 1024))
        loss_fn = nn.HuberLoss(delta=1.0)
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 1024):
                idx = perm[i:i + 1024]
                opt.zero_grad()
                loss_fn(self.net(Xt[idx]), yt[idx]).backward()
                opt.step(); sched.step()
        return self

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)).numpy()
        return out * self.sy + self.my


def make_models(seed):
    return {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=120, max_depth=16, n_jobs=-1, random_state=seed),
        'LightGBM': lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                      subsample_freq=1, colsample_bytree=0.9, random_state=seed, verbose=-1, n_jobs=2),
        'XGBoost': xgb.XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.8,
                                    colsample_bytree=0.9, random_state=seed, n_jobs=2, tree_method='hist'),
        'PyTorch Residual MLP': TorchRegressor(epochs=30, seed=seed),
    }


def evaluate(name, split, model_fn, Xtr, ytr, Xte, yte, seed, alpha=0.1):
    """Fit on 80% of the training rows, calibrate conformal on the other 20%, test on the held-out set."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(Xtr)); k = int(0.8 * len(idx))
    fit_i, cal_i = idx[:k], idx[k:]
    m = model_fn()
    t0 = time.time(); m.fit(Xtr[fit_i], ytr[fit_i]); fit_s = time.time() - t0
    pred = m.predict(Xte)
    err = np.abs(yte - pred)
    cal_res = np.abs(ytr[cal_i] - m.predict(Xtr[cal_i]))
    n = len(cal_res)
    q = np.quantile(cal_res, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method='higher')
    # speed: batch of 10,000 rows, and single-row latency (median of 200 calls)
    Xb = Xte[:10000]
    t0 = time.time(); m.predict(Xb); batch_us = (time.time() - t0) / len(Xb) * 1e6
    lat = []
    for i in range(200):
        t0 = time.perf_counter(); m.predict(Xte[i:i + 1]); lat.append((time.perf_counter() - t0) * 1e3)
    return dict(model=name, split=split, n_train=len(fit_i), n_test=len(yte),
                nRMSE_pct=nrmse(yte, pred), RMSE_dB=root_mean_squared_error(yte, pred), R2=r2_score(yte, pred),
                abs_err_p5=np.percentile(err, 5), abs_err_p50=np.percentile(err, 50), abs_err_p95=np.percentile(err, 95),
                conformal_q90_dB=float(q), coverage_90=float(np.mean(err <= q)),
                fit_seconds=fit_s, batch_us_per_row=batch_us, single_row_ms_p50=float(np.median(lat)),
                single_row_ms_p95=float(np.percentile(lat, 95)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', type=int, default=80)
    ap.add_argument('--iters', type=int, default=5000, help='Monte Carlo runs per configuration')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = build_dataset(a.configs, a.iters, a.seed, os.path.join(a.out, 'benchmark_dataset.csv'))
    X, y, cid = data[FEATURES].values, data[TARGET].values, data['config_id'].values

    rng = np.random.RandomState(a.seed)
    # split A: random 70/30 over records
    perm = rng.permutation(len(X)); k = int(0.7 * len(X))
    A = (X[perm[:k]], y[perm[:k]], X[perm[k:]], y[perm[k:]])
    # split B: 64 configurations train, 16 unseen configurations test
    cfgs = rng.permutation(a.configs); tr_c = set(cfgs[:int(0.8 * a.configs)].tolist())
    mtr = np.array([c in tr_c for c in cid])
    B = (X[mtr], y[mtr], X[~mtr], y[~mtr])
    print(f"random split: {len(A[0]):,} train / {len(A[2]):,} test | unseen-array split: {len(B[0]):,} train / {len(B[2]):,} test "
          f"({len(tr_c)} / {a.configs - len(tr_c)} configurations)")

    rows = []
    for split, (Xtr, ytr, Xte, yte) in (('random 70/30', A), ('unseen arrays 64/16', B)):
        for name in make_models(a.seed):
            r = evaluate(name, split, lambda n=name: make_models(a.seed)[n], Xtr, ytr, Xte, yte, a.seed)
            rows.append(r)
            print(f"{split:20s} {name:22s} nRMSE {r['nRMSE_pct']:.2f}%  RMSE {r['RMSE_dB']:.2f} dB  R2 {r['R2']:.4f}  "
                  f"cov90 {r['coverage_90']:.3f}  {r['batch_us_per_row']:.1f} us/row", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, 'benchmark_results.csv'), index=False)

    # simulator speed for comparison (same machine): one Monte Carlo record
    np.random.seed(1)
    t0 = time.time(); d = sim.generate_50k_upa_dataset(sim.UPA2DSimConfig(num_iterations=3000), design=(8, 8, .5, .5),
                                                      csv_filename=None, verbose=False)
    sim_us = (time.time() - t0) / len(d) * 1e6
    json.dump({'simulator_us_per_record': sim_us, 'n_records': int(len(data)), 'n_configs': a.configs,
               'torch': torch.__version__}, open(os.path.join(a.out, 'benchmark_meta.json'), 'w'), indent=1)
    print(f"simulator: {sim_us:.0f} us per record")

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    names = list(make_models(0).keys()); w = 0.38; xs = np.arange(len(names))
    for j, (sp, col) in enumerate((('random 70/30', 'tab:blue'), ('unseen arrays 64/16', 'tab:red'))):
        v = [res[(res.model == n) & (res.split == sp)].nRMSE_pct.iloc[0] for n in names]
        ax[0].bar(xs + (j - .5) * w, v, w, label=sp, color=col)
    ax[0].set_xticks(xs); ax[0].set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
    ax[0].set_ylabel('nRMSE (%)'); ax[0].set_title('Random vs unseen-array split'); ax[0].legend()
    for n, mk in zip(names, 'osD^v'):
        r = res[(res.model == n) & (res.split == 'unseen arrays 64/16')].iloc[0]
        ax[1].scatter(r.batch_us_per_row, r.nRMSE_pct, marker=mk, s=70, label=n)
    ax[1].axvline(sim_us, color='k', ls='--', label='simulator (per record)')
    ax[1].set_xscale('log'); ax[1].set_xlabel('time per row (us, log), batch of 10,000'); ax[1].set_ylabel('nRMSE (%), unseen arrays')
    ax[1].set_title('Accuracy vs speed'); ax[1].legend(fontsize=7)
    for j, (sp, col) in enumerate((('random 70/30', 'tab:blue'), ('unseen arrays 64/16', 'tab:red'))):
        v = [res[(res.model == n) & (res.split == sp)].coverage_90.iloc[0] * 100 for n in names]
        ax[2].bar(xs + (j - .5) * w, v, w, label=sp, color=col)
    ax[2].axhline(90, color='k', ls='--'); ax[2].set_ylim(60, 100)
    ax[2].set_xticks(xs); ax[2].set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
    ax[2].set_ylabel('empirical coverage (%)'); ax[2].set_title('Split-conformal 90% intervals'); ax[2].legend(loc='lower left')
    plt.tight_layout(); plt.savefig(os.path.join(a.out, 'benchmark.png'), dpi=130)


if __name__ == '__main__':
    main()
