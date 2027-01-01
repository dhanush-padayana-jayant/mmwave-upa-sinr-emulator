import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

# =====================================================================
# 1. PARAMETERIZED SIMULATION CONFIGURATION (NO FIXED MAGIC VALUES)
# =====================================================================
@dataclass
class UPA2DSimConfig:
    num_iterations: int = 50000
    area_sq_km: float = 2.0                  # 2.0 km^2 deployment area
    lambda_bs_range: tuple = (15.0, 120.0)   # Dynamic BS density range (BS/km^2)
    lambda_k: float = 1.8                    # NYU multipath cluster parameter
    bs_height_m: float = 10.0                # BS height (m) for elevation tilt
    ue_height_m: float = 1.5                 # UE height (m)
    min_dist_m: float = 1.0

    # RF System Parameters (Section IV of p4.pdf)
    freq_ghz: float = 28.0
    p_tx_dbm: float = 30.0
    bw_hz: float = 500e6
    nf_db: float = 7.0
    n0_dbm_hz: float = -174.0

    # Dynamic 2D UPA Parameter Ranges (Varied per iteration so nothing is fixed)
    nx_choices: tuple = (2, 4, 6, 8, 10, 12, 16)
    nz_choices: tuple = (2, 4, 6, 8, 10, 12, 16)
    dx_lambda_range: tuple = (0.4, 0.8)      # Horizontal spacing range (in wavelengths)
    dz_lambda_range: tuple = (0.4, 0.8)      # Vertical spacing range (in wavelengths)

    # 3GPP Single-Element Radiation Parameters (Equations 1-3 of p4.pdf)
    g_elem_max_dbi: float = 8.0
    theta_3db_deg: float = 65.0
    phi_3db_deg: float = 65.0
    sla_v_db: float = 30.0
    a_m_db: float = 30.0

    # NYU 28 GHz 3-State Channel Constants
    a_out: float = 1.0 / 30.0
    b_out: float = 5.2
    a_los: float = 1.0 / 67.1
    alpha_los: float = 61.4
    beta_los: float = 2.0
    alpha_nlos: float = 72.0
    beta_nlos: float = 2.92
    zenith_spread_deg: float = 8.0


# =====================================================================
# 2. 3GPP ELEMENT & 2D UPA RADIATION PATTERN ENGINE
# =====================================================================
def compute_3gpp_element_gain_linear(theta_deg, phi_deg, cfg: UPA2DSimConfig):
    """Computes the Reference Antenna (1x1 3GPP patch element) linear gain."""
    phi_wrapped = ((phi_deg + 180.0) % 360.0) - 180.0
    a_ev = -np.minimum(12.0 * ((theta_deg - 90.0) / cfg.theta_3db_deg)**2, cfg.sla_v_db)
    a_eh = -np.minimum(12.0 * (phi_wrapped / cfg.phi_3db_deg)**2, cfg.a_m_db)
    a_e_db = cfg.g_elem_max_dbi - np.minimum(-(a_ev + a_eh), cfg.a_m_db)
    return 10.0**(a_e_db / 10.0)


def compute_2d_upa_gain_linear(theta_deg, phi_deg, theta_s_deg, phi_s_deg,
                               nx, nz, dx_lam, dz_lam, cfg: UPA2DSimConfig):
    """
    Computes the full 2D UPA radiation pattern:
      A_A(theta, phi) = A_E(theta, phi) * AF_2D(theta, phi)
    using exact sin(N * psi / 2) / (N * sin(psi / 2)) in azimuth and elevation.
    """
    # 1. Reference Element Gain A_E(theta, phi)
    a_e_lin = compute_3gpp_element_gain_linear(theta_deg, phi_deg, cfg)

    # 2. 2D Array Factor AF(theta, phi)
    th = np.deg2rad(theta_deg)
    ph = np.deg2rad(phi_deg)
    th_s = np.deg2rad(theta_s_deg)
    ph_s = np.deg2rad(phi_s_deg)

    psi_x = 2.0 * np.pi * dx_lam * (np.sin(th) * np.sin(ph) - np.sin(th_s) * np.sin(ph_s))
    psi_z = 2.0 * np.pi * dz_lam * (np.cos(th) - np.cos(th_s))

    half_x = psi_x / 2.0
    half_z = psi_z / 2.0

    sin_hx = np.sin(half_x)
    sin_hz = np.sin(half_z)

    af_x = np.where(
        np.abs(sin_hx) < 1e-12,
        1.0,
        np.sin(nx * half_x) / (nx * np.where(np.abs(sin_hx) < 1e-12, 1.0, sin_hx))
    )
    af_z = np.where(
        np.abs(sin_hz) < 1e-12,
        1.0,
        np.sin(nz * half_z) / (nz * np.where(np.abs(sin_hz) < 1e-12, 1.0, sin_hz))
    )

    # Peak directivity scales dynamically with Nx, Nz, dx, dz
    d_max = 4.0 * np.pi * nx * nz * dx_lam * dz_lam
    af_lin = d_max * (np.abs(af_x * af_z)**2)

    return a_e_lin * af_lin


# =====================================================================
# 3. 50,000-ITERATION MONTE CARLO SIMULATOR
# =====================================================================
def generate_50k_upa_dataset(cfg: UPA2DSimConfig, design=None, csv_filename="mmWave_28GHz_50k_2D_UPA_and_RefAntenna.csv", verbose=True):
    """design=(nx, nz, dx_lambda, dz_lambda) fixes the array for every iteration;
    design=None keeps the original behaviour (array drawn at random each iteration)."""
    t0 = time.time()
    p_tx_w = 10.0**((cfg.p_tx_dbm - 30.0) / 10.0)
    noise_dbm = cfg.n0_dbm_hz + 10.0 * np.log10(cfg.bw_hz) + cfg.nf_db
    noise_w = 10.0**((noise_dbm - 30.0) / 10.0)

    # 2.0 km^2 circular deployment radius (~797.88 meters)
    area_radius_m = np.sqrt(cfg.area_sq_km / np.pi) * 1000.0
    delta_h = cfg.bs_height_m - cfg.ue_height_m

    records = []
    if verbose:
        print(f"Starting {cfg.num_iterations} Monte Carlo runs over {cfg.area_sq_km} km^2...")

    for it in range(cfg.num_iterations):
        # Sample dynamic network density and dynamic 2D antenna parameters
        lambda_bs = np.random.uniform(*cfg.lambda_bs_range)
        if design is None:
            nx = int(np.random.choice(cfg.nx_choices))
            nz = int(np.random.choice(cfg.nz_choices))
            dx_lam = np.random.uniform(*cfg.dx_lambda_range)
            dz_lam = np.random.uniform(*cfg.dz_lambda_range)
        else:
            nx, nz, dx_lam, dz_lam = design

        num_bs = np.random.poisson(lambda_bs * cfg.area_sq_km)
        if num_bs == 0:
            continue

        # 2D and 3D distances
        d_2d = np.maximum(area_radius_m * np.sqrt(np.random.rand(num_bs)), cfg.min_dist_m)
        d_3d = np.sqrt(d_2d**2 + delta_h**2)

        # Elevation angle theta (tilts up/down based on distance & height difference)
        theta_geom_deg = 90.0 + np.rad2deg(np.arctan2(delta_h, d_2d))

        # NYU 3-State Probabilities (Outage, LOS, NLOS)
        p_out = np.clip(1.0 - np.exp(-cfg.a_out * d_2d + cfg.b_out), 0.0, 1.0)
        p_los = (1.0 - p_out) * np.exp(-cfg.a_los * d_2d)
        p_nlos = 1.0 - p_out - p_los

        u = np.random.rand(num_bs)
        is_los = u < p_los
        is_nlos = (u >= p_los) & (u < (p_los + p_nlos))

        # Deterministic Path Loss (dB is strictly consistent for a given distance)
        pl_db = np.full(num_bs, np.inf)
        pl_db[is_los] = cfg.alpha_los + 10.0 * cfg.beta_los * np.log10(d_3d[is_los])
        pl_db[is_nlos] = cfg.alpha_nlos + 10.0 * cfg.beta_nlos * np.log10(d_3d[is_nlos])

        if np.all(np.isinf(pl_db)):
            continue

        pl_lin = 10.0**(pl_db / 10.0)
        serving_idx = int(np.argmin(pl_lin))
        serving_pl_lin = pl_lin[serving_idx]
        serving_pl_db = pl_db[serving_idx]
        serving_d2d = d_2d[serving_idx]
        serving_state = 1 if is_los[serving_idx] else 0  # 1 = LOS, 0 = NLOS

        # --- Multipath Clusters (K ~ max(Poiss(1.8), 1)) ---
        k_clusters = max(1, np.random.poisson(cfg.lambda_k))
        p_c = np.random.exponential(1.0, k_clusters)
        p_c /= np.sum(p_c)

        # Cluster arrival angles in Azimuth [-60, 60] and Elevation (up/down around geometric tilt)
        phi_c = np.random.uniform(-60.0, 60.0, k_clusters)
        theta_c = np.clip(np.random.normal(theta_geom_deg[serving_idx], cfg.zenith_spread_deg, k_clusters), 10.0, 170.0)

        # =================================================================
        # A. REFERENCE ANTENNA (1x1 3GPP ELEMENT) BASELINE MEASUREMENT
        # =================================================================
        ref_elem_gains_serv = compute_3gpp_element_gain_linear(theta_c, phi_c, cfg)
        g_ref_serv_lin = np.sum(p_c * ref_elem_gains_serv)
        p_rx_ref_w = (p_tx_w / serving_pl_lin) * g_ref_serv_lin

        # =================================================================
        # B. 2D UPA AUTO-STEERING IN AZIMUTH (phi_s) & ELEVATION (theta_s)
        # =================================================================
        gains_matrix = compute_2d_upa_gain_linear(
            theta_deg=theta_c[:, None],
            phi_deg=phi_c[:, None],
            theta_s_deg=theta_c[None, :],
            phi_s_deg=phi_c[None, :],
            nx=nx, nz=nz, dx_lam=dx_lam, dz_lam=dz_lam, cfg=cfg
        )
        m_candidates = np.sum(p_c[:, None] * gains_matrix, axis=0)
        best_idx = int(np.argmax(m_candidates))

        locked_theta_s = theta_c[best_idx]
        locked_phi_s = phi_c[best_idx]
        g_upa_serv_lin = m_candidates[best_idx]
        p_rx_upa_w = (p_tx_w / serving_pl_lin) * g_upa_serv_lin

        # =================================================================
        # C. INTERFERENCE FOR BOTH REFERENCE ANTENNA AND 2D UPA
        # =================================================================
        valid_mask = ~np.isinf(pl_lin)
        valid_mask[serving_idx] = False
        interf_pl_lin = pl_lin[valid_mask]
        num_interf = len(interf_pl_lin)

        if num_interf > 0:
            interf_phi = np.random.uniform(-180.0, 180.0, num_interf)
            interf_theta = theta_geom_deg[valid_mask]

            # Reference Antenna Interference
            g_ref_int_lin = compute_3gpp_element_gain_linear(interf_theta, interf_phi, cfg)
            i_total_ref_w = np.sum((p_tx_w * g_ref_int_lin) / interf_pl_lin)

            # 2D UPA Interference (evaluated at locked 3D steering angle)
            g_upa_int_lin = compute_2d_upa_gain_linear(
                theta_deg=interf_theta,
                phi_deg=interf_phi,
                theta_s_deg=locked_theta_s,
                phi_s_deg=locked_phi_s,
                nx=nx, nz=nz, dx_lam=dx_lam, dz_lam=dz_lam, cfg=cfg
            )
            i_total_upa_w = np.sum((p_tx_w * g_upa_int_lin) / interf_pl_lin)
        else:
            i_total_ref_w = 0.0
            i_total_upa_w = 0.0

        # Reference Antenna Metrics
        inr_ref_db = 10.0 * np.log10(i_total_ref_w / noise_w) if i_total_ref_w > 0 else -100.0
        sinr_ref_db = 10.0 * np.log10(p_rx_ref_w / (i_total_ref_w + noise_w))

        # 2D UPA Target Metrics
        inr_upa_db = 10.0 * np.log10(i_total_upa_w / noise_w) if i_total_upa_w > 0 else -100.0
        sinr_upa_db = 10.0 * np.log10(p_rx_upa_w / (i_total_upa_w + noise_w))

        records.append({
            'Iteration': it + 1,
            'Area_sq_km': cfg.area_sq_km,
            'BS_Density_per_km2': round(lambda_bs, 2),
            'Total_Active_Interferers': num_interf,
            'Serving_Dist_2D_m': round(serving_d2d, 2),
            'Serving_State_LOS': serving_state,
            'Serving_PathLoss_dB': round(serving_pl_db, 2),
            'Clusters_K': k_clusters,
            # --- Reference Antenna Baseline Features ---
            'Ref_Gain_Serving_dB': round(10.0 * np.log10(g_ref_serv_lin), 2),
            'Ref_INR_dB': round(inr_ref_db, 2),
            'Ref_SINR_dB': round(sinr_ref_db, 2),
            # --- Dynamic 2D UPA Design Parameters ---
            'Nx': nx,
            'Nz': nz,
            'Total_Elements': nx * nz,
            'dx_lambda': round(dx_lam, 3),
            'dz_lambda': round(dz_lam, 3),
            'Locked_Azimuth_phi_deg': round(locked_phi_s, 2),
            'Locked_Elevation_theta_deg': round(locked_theta_s, 2),
            # --- 2D UPA Outputs ---
            'UPA_Gain_Serving_dB': round(10.0 * np.log10(g_upa_serv_lin), 2),
            'UPA_INR_dB': round(inr_upa_db, 2),
            'UPA_SINR_dB': round(sinr_upa_db, 2)
        })

    df = pd.DataFrame(records)
    if csv_filename:
        df.to_csv(csv_filename, index=False)
    if verbose:
        print(f"Done in {time.time() - t0:.1f}s! Saved {len(df)} runs to '{csv_filename}'.")
    return df


# =====================================================================
# 4. PREDICTING 2D UPA SINR FROM REFERENCE ANTENNA + GEOMETRY
# =====================================================================
def train_and_plot_sinr_predictor(df: pd.DataFrame, cfg: UPA2DSimConfig):
    """
    Uses the Reference Antenna baseline (Ref_SINR_dB, Ref_INR_dB, PathLoss)
    + 2D UPA Geometry (Nx, Nz, dx, dz, steering angles) to predict UPA_SINR_dB.
    """
    feature_cols = [
        'Ref_SINR_dB', 'Ref_INR_dB', 'Ref_Gain_Serving_dB',
        'Serving_PathLoss_dB', 'Serving_Dist_2D_m', 'Clusters_K',
        'Nx', 'Nz', 'Total_Elements', 'dx_lambda', 'dz_lambda',
        'Locked_Azimuth_phi_deg', 'Locked_Elevation_theta_deg'
    ]
    X = df[feature_cols].values
    y = df['UPA_SINR_dB'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training Reference-Antenna-to-UPA SINR Predictor...")
    model = RandomForestRegressor(n_estimators=120, max_depth=16, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    print(f"Prediction Accuracy -> R^2: {r2:.4f} | MAE: {mae:.2f} dB | RMSE: {rmse:.2f} dB")

    # --- Plotting Suite (3 Subplots) ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    # Plot 1: 2D Radiation Pattern Cut (Azimuth & Elevation sin(Nx)/Nsin(x) lobes)
    angles = np.linspace(-90, 90, 1000)
    g_az = compute_2d_upa_gain_linear(90.0, angles, 90.0, 15.0, 8, 8, 0.5, 0.5, cfg)
    g_el = compute_2d_upa_gain_linear(90.0 + angles, 0.0, 105.0, 0.0, 8, 8, 0.5, 0.5, cfg)
    g_ref = compute_3gpp_element_gain_linear(90.0, angles, cfg)

    axes[0].plot(angles, 10 * np.log10(np.maximum(g_az, 1e-5)), color='blue', lw=1.8,
                 label=r'2D UPA Azimuth ($\phi_s=15^\circ$)')
    axes[0].plot(angles, 10 * np.log10(np.maximum(g_el, 1e-5)), color='crimson', ls='--', lw=1.8,
                 label=r'2D UPA Elevation Tilt ($\theta_s=105^\circ$)')
    axes[0].plot(angles, 10 * np.log10(np.maximum(g_ref, 1e-5)), color='black', ls=':', lw=2.0,
                 label='Reference Antenna (1x1 3GPP)')
    axes[0].set_title(r"1. 2D UPA $\sin(N\psi/2)/(N\sin(\psi/2))$ vs. Ref Antenna", fontweight='bold')
    axes[0].set_xlabel("Angle Offset from Broadside (deg)")
    axes[0].set_ylabel("Radiation Gain (dB)")
    axes[0].set_ylim(-30, 32)
    axes[0].grid(True, linestyle=':', alpha=0.7)
    axes[0].legend(loc='lower left', fontsize=9)

    # Plot 2: SINR CDF Comparison (Reference Antenna vs. Different 2D UPA Sizes)
    ref_sorted = np.sort(df['Ref_SINR_dB'].values)
    axes[1].plot(ref_sorted, np.linspace(0, 1, len(ref_sorted)), color='black', ls=':', lw=2.2,
                 label='Reference Antenna (1x1)')

    for n_val, col in [(4, 'darkorange'), (8, 'blue'), (16, 'forestgreen')]:
        sub = df[(df['Nx'] == n_val) & (df['Nz'] == n_val)]['UPA_SINR_dB'].values
        if len(sub) > 10:
            s_sorted = np.sort(sub)
            axes[1].plot(s_sorted, np.linspace(0, 1, len(s_sorted)), color=col, lw=2.2,
                         label=f'2D UPA {n_val}x{n_val} (Dynamic $d_x, d_z$)')

    axes[1].set_title(r"2. SINR CDF in $2.0\text{ km}^2$ Area (Ref vs. 2D UPAs)", fontweight='bold')
    axes[1].set_xlabel("Downlink SINR (dB)")
    axes[1].set_ylabel("Empirical CDF")
    axes[1].set_xlim(-25, 65)
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, linestyle='--', alpha=0.7)
    axes[1].legend(loc='upper left', fontsize=9)

    # Plot 3: Predicted UPA SINR vs. Actual Simulated UPA SINR (Using Ref Antenna)
    sample_idx = np.random.choice(len(y_test), size=min(1500, len(y_test)), replace=False)
    axes[2].scatter(y_test[sample_idx], y_pred[sample_idx], alpha=0.35, color='teal', edgecolors='none', s=18,
                    label='Test Samples')
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[2].plot(lims, lims, 'r--', lw=2, label='Ideal 1:1 Prediction')
    axes[2].set_title(f"3. UPA SINR Predicted from Ref Antenna\n($R^2 = {r2:.3f}$, MAE = {mae:.2f} dB)", fontweight='bold')
    axes[2].set_xlabel("Actual Simulated 2D UPA SINR (dB)")
    axes[2].set_ylabel("Predicted 2D UPA SINR (dB)")
    axes[2].grid(True, linestyle=':', alpha=0.7)
    axes[2].legend(loc='upper left', fontsize=9)

    plt.tight_layout()
    plt.show()

# =====================================================================
# 5. EXECUTE 50,000 RUNS AND SINR PREDICTION
# =====================================================================
if __name__ == "__main__":
    config = UPA2DSimConfig(num_iterations=50000, area_sq_km=2.0)
    df_50k = generate_50k_upa_dataset(config)
    train_and_plot_sinr_predictor(df_50k, config)