"""
2D UPA mmWave (28 GHz) Monte Carlo simulation
Element spacing: d = __LABEL__  (d/lambda = __D__) for BOTH dx and dz
Iterations: 5000
Output CSV: __CSV__
"""
import time
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class Cfg:
    num_iterations: int = 5000
    d_lambda: float = __D__                  # FIXED spacing d/lambda (dx = dz = d)
    area_sq_km: float = 2.0
    lambda_bs_range: tuple = (15.0, 120.0)
    lambda_k: float = 1.8
    bs_height_m: float = 10.0
    ue_height_m: float = 1.5
    min_dist_m: float = 1.0
    p_tx_dbm: float = 30.0
    bw_hz: float = 500e6
    nf_db: float = 7.0
    n0_dbm_hz: float = -174.0
    nx_choices: tuple = (2, 4, 6, 8, 10, 12, 16)
    nz_choices: tuple = (2, 4, 6, 8, 10, 12, 16)
    g_elem_max_dbi: float = 8.0
    theta_3db_deg: float = 65.0
    phi_3db_deg: float = 65.0
    sla_v_db: float = 30.0
    a_m_db: float = 30.0
    a_out: float = 1.0 / 30.0
    b_out: float = 5.2
    a_los: float = 1.0 / 67.1
    alpha_los: float = 61.4
    beta_los: float = 2.0
    alpha_nlos: float = 72.0
    beta_nlos: float = 2.92
    zenith_spread_deg: float = 8.0


def element_gain_linear(theta_deg, phi_deg, cfg):
    phi_w = ((phi_deg + 180.0) % 360.0) - 180.0
    a_ev = -np.minimum(12.0 * ((theta_deg - 90.0) / cfg.theta_3db_deg) ** 2, cfg.sla_v_db)
    a_eh = -np.minimum(12.0 * (phi_w / cfg.phi_3db_deg) ** 2, cfg.a_m_db)
    a_e_db = cfg.g_elem_max_dbi - np.minimum(-(a_ev + a_eh), cfg.a_m_db)
    return 10.0 ** (a_e_db / 10.0)


def upa_gain_linear(theta_deg, phi_deg, theta_s_deg, phi_s_deg, nx, nz, d_lam, cfg):
    """A_A = A_E * Dmax * |AF_x * AF_z|^2, with
       Psi_x = 2*pi*d_x/lambda*(sin th sin ph - sin th_s sin ph_s)
       Psi_z = 2*pi*d_z/lambda*(cos th - cos th_s)
       AF_N  = sin(N Psi/2) / (N sin(Psi/2))"""
    a_e = element_gain_linear(theta_deg, phi_deg, cfg)
    th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    ths, phs = np.deg2rad(theta_s_deg), np.deg2rad(phi_s_deg)

    psi_x = 2.0 * np.pi * d_lam * (np.sin(th) * np.sin(ph) - np.sin(ths) * np.sin(phs))
    psi_z = 2.0 * np.pi * d_lam * (np.cos(th) - np.cos(ths))

    hx, hz = psi_x / 2.0, psi_z / 2.0
    sx, sz = np.sin(hx), np.sin(hz)
    af_x = np.where(np.abs(sx) < 1e-12, 1.0,
                    np.sin(nx * hx) / (nx * np.where(np.abs(sx) < 1e-12, 1.0, sx)))
    af_z = np.where(np.abs(sz) < 1e-12, 1.0,
                    np.sin(nz * hz) / (nz * np.where(np.abs(sz) < 1e-12, 1.0, sz)))

    d_max = 4.0 * np.pi * nx * nz * d_lam * d_lam
    return a_e * d_max * np.abs(af_x * af_z) ** 2


def run(cfg):
    t0 = time.time()
    p_tx_w = 10.0 ** ((cfg.p_tx_dbm - 30.0) / 10.0)
    noise_dbm = cfg.n0_dbm_hz + 10.0 * np.log10(cfg.bw_hz) + cfg.nf_db
    noise_w = 10.0 ** ((noise_dbm - 30.0) / 10.0)
    radius = np.sqrt(cfg.area_sq_km / np.pi) * 1000.0
    delta_h = cfg.bs_height_m - cfg.ue_height_m
    d_lam = cfg.d_lambda
    records = []

    for it in range(cfg.num_iterations):
        lambda_bs = np.random.uniform(*cfg.lambda_bs_range)
        nx = int(np.random.choice(cfg.nx_choices))
        nz = int(np.random.choice(cfg.nz_choices))

        num_bs = np.random.poisson(lambda_bs * cfg.area_sq_km)
        if num_bs == 0:
            continue

        d_2d = np.maximum(radius * np.sqrt(np.random.rand(num_bs)), cfg.min_dist_m)
        d_3d = np.sqrt(d_2d ** 2 + delta_h ** 2)
        theta_geom = 90.0 + np.rad2deg(np.arctan2(delta_h, d_2d))

        p_out = np.clip(1.0 - np.exp(-cfg.a_out * d_2d + cfg.b_out), 0.0, 1.0)
        p_los = (1.0 - p_out) * np.exp(-cfg.a_los * d_2d)
        p_nlos = 1.0 - p_out - p_los
        u = np.random.rand(num_bs)
        is_los = u < p_los
        is_nlos = (u >= p_los) & (u < p_los + p_nlos)

        pl_db = np.full(num_bs, np.inf)
        pl_db[is_los] = cfg.alpha_los + 10.0 * cfg.beta_los * np.log10(d_3d[is_los])
        pl_db[is_nlos] = cfg.alpha_nlos + 10.0 * cfg.beta_nlos * np.log10(d_3d[is_nlos])
        if np.all(np.isinf(pl_db)):
            continue

        pl_lin = 10.0 ** (pl_db / 10.0)
        s = int(np.argmin(pl_lin))

        k = max(1, np.random.poisson(cfg.lambda_k))
        p_c = np.random.exponential(1.0, k)
        p_c /= p_c.sum()
        phi_c = np.random.uniform(-60.0, 60.0, k)
        theta_c = np.clip(np.random.normal(theta_geom[s], cfg.zenith_spread_deg, k), 10.0, 170.0)

        # Reference antenna (1x1 element)
        g_ref = np.sum(p_c * element_gain_linear(theta_c, phi_c, cfg))
        p_rx_ref = (p_tx_w / pl_lin[s]) * g_ref

        # UPA auto-steering toward best cluster
        gm = upa_gain_linear(theta_c[:, None], phi_c[:, None],
                             theta_c[None, :], phi_c[None, :], nx, nz, d_lam, cfg)
        m = np.sum(p_c[:, None] * gm, axis=0)
        b = int(np.argmax(m))
        th_s, ph_s = theta_c[b], phi_c[b]
        g_upa = m[b]
        p_rx_upa = (p_tx_w / pl_lin[s]) * g_upa

        # Interference
        mask = ~np.isinf(pl_lin)
        mask[s] = False
        ipl = pl_lin[mask]
        n_int = len(ipl)
        if n_int > 0:
            iphi = np.random.uniform(-180.0, 180.0, n_int)
            ith = theta_geom[mask]
            i_ref = np.sum(p_tx_w * element_gain_linear(ith, iphi, cfg) / ipl)
            i_upa = np.sum(p_tx_w * upa_gain_linear(ith, iphi, th_s, ph_s, nx, nz, d_lam, cfg) / ipl)
        else:
            i_ref = i_upa = 0.0

        records.append({
            'Iteration': it + 1,
            'd_lambda': d_lam,
            'BS_Density_per_km2': round(lambda_bs, 2),
            'Total_Active_Interferers': n_int,
            'Serving_Dist_2D_m': round(d_2d[s], 2),
            'Serving_State_LOS': 1 if is_los[s] else 0,
            'Serving_PathLoss_dB': round(pl_db[s], 2),
            'Clusters_K': k,
            'Nx': nx, 'Nz': nz, 'Total_Elements': nx * nz,
            'Locked_Azimuth_phi_deg': round(ph_s, 2),
            'Locked_Elevation_theta_deg': round(th_s, 2),
            'Ref_Gain_Serving_dB': round(10 * np.log10(g_ref), 2),
            'Ref_INR_dB': round(10 * np.log10(i_ref / noise_w), 2) if i_ref > 0 else -100.0,
            'Ref_SINR_dB': round(10 * np.log10(p_rx_ref / (i_ref + noise_w)), 2),
            'UPA_Gain_Serving_dB': round(10 * np.log10(g_upa), 2),
            'UPA_INR_dB': round(10 * np.log10(i_upa / noise_w), 2) if i_upa > 0 else -100.0,
            'UPA_SINR_dB': round(10 * np.log10(p_rx_upa / (i_upa + noise_w)), 2),
        })

    df = pd.DataFrame(records)
    df.to_csv("__CSV__", index=False)
    print(f"[d = __LABEL__ | d/lambda = {d_lam}] {len(df)} runs saved to '__CSV__' in {time.time() - t0:.1f}s")
    print(f"  Mean Ref SINR : {df['Ref_SINR_dB'].mean():6.2f} dB")
    print(f"  Mean UPA SINR : {df['UPA_SINR_dB'].mean():6.2f} dB")
    print(f"  Mean UPA gain : {df['UPA_Gain_Serving_dB'].mean():6.2f} dB")
    return df


if __name__ == "__main__":
    np.random.seed(42)
    run(Cfg())
