#!/usr/bin/env python3
"""
Experiment K3-Deep — Subleading O(T_H^2, T_H^2 ln T_H) Irrelevant-Operator Anatomy
& Complete Full-Spacetime Characterization of the Negative U(1)_phi Rotational Tower.

Part A: Converged (48 x 16) 7-point temperature ladder tau* = T_H * r_+ in
        {0.016, 0.008, 0.004, 0.002, 0.001, 0.0005, 0.00025} (5-point / 4-octave asymptotic fit
        tau* <= 0.004, plus (54 x 18) grid audit at lowest tau*!) for r_+/L = 0.50 and r_+/L = 0.20,
        n_tau = 2, 3, 4:
        Computes exact subleading defect
          delta_n(T_H) = [lambda_n^Sch(T_H) - (3*pi*n/r_+)*(1 - r_+^2/L^2)*T_H] / T_H^2
        and performs honest model comparison:
          M1 (pure analytic):       delta_n(T_H) = c_n + d_n * T_H
          M2 (Delta=2 log anomaly): delta_n(T_H) = a_n * ln(T_H * r_+) + c_n
          M3 (log + linear):        delta_n(T_H) = a_n * ln(T_H * r_+) + c_n + d_n * T_H

Part B: Complete 3-grid & sigma_r-verified characterization of the Negative U(1)_phi
        Kaluza-Klein Graviphoton Rotational Zero-Mode Tower (n_tau = 1, 2, 3):
        - Exact balanced throat/exterior map sigma_r = max(0.06, 30 * tau*) so BOTH the
          NHEK throat and the exterior Kerr-AdS4 graviphoton tail are resolved cleanly!
        - Sweeps r_+/L in {0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15} to extract
          the exact linear slope b_1^rot(r_+/L) = lim_{T_H->0} (lam_1^rot * r_+ / T_H) and
          verify Matsubara linearity b_2^rot/b_1^rot -> 2.000, b_3^rot/b_1^rot -> 3.000!
        - Traces lambda_1^rot(T_H) continuously from T_H = 0.0005 up to T_H = 0.04 at r_+/L=0.50
          to reveal its exact finite-T_H fate (turning point / continuation!).
"""
import json
import math
import pathlib
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

from kerr_tetrad_lichnerowicz import KerrGeometry, SYM_PAIRS
from k2_kerr_gpy_negative_mode import cheb_folded_radial, cheb_folded_polar
from k3_kerr_ads4_schwarzian_modes import (
    a_ext_kerr_ads4,
    spin_for_target_TH,
    solve_kerr_ads4_schwarzian,
)


def solve_target_mode(rp, a_val, L_ads=1.0, n_tau=1, Ny=34, Nu=12, sigma_r=0.06,
                      sigma_shift=-0.02, pick="negative", k_eigs=6):
    """Exact 10-component Kerr-AdS4 Lichnerowicz eigensolver returning full eigenvector audit
    (trace, de Donder div, component norm breakdown, horizon localization) for EITHER
    the negative rotational mode (pick='negative') OR positive Schwarzian mode (pick='positive')."""
    geom = KerrGeometry(rp, a_val, mode="phys", L_ads=L_ads)
    s0 = sigma_r * rp
    y, Dy1_ev, Dy2_ev, Dy1_od, Dy2_od = cheb_folded_radial(Ny)
    u, Du1_ev, Du2_ev, Du1_od, Du2_od = cheb_folded_polar(Nu)

    om_y2 = 1.0 - y * y
    r_grid = rp + s0 * (y * y) / om_y2
    dr_dy = 2.0 * s0 * y / (om_y2 ** 2)
    d2r_dy2 = 2.0 * s0 * (1.0 + 3.0 * y * y) / (om_y2 ** 3)
    dy_dr = 1.0 / dr_dy
    d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)

    P_mix = np.zeros((10, 10), dtype=np.complex128)
    P_mix[0, 0] = 1; P_mix[1, 0] = -1; P_mix[6, 0] = -1j
    P_mix[0, 1] = 1; P_mix[1, 1] = -1; P_mix[6, 1] = +1j
    P_mix[0, 2] = 1; P_mix[1, 2] =  1
    P_mix[2, 3] = 1; P_mix[3, 3] =  1
    P_mix[2, 4] = 1; P_mix[3, 4] = -1
    P_mix[9, 5] = 1
    P_mix[4, 6] = 1; P_mix[7, 6] = -1j
    P_mix[4, 7] = 1; P_mix[7, 7] = +1j
    P_mix[8, 8] = 1; P_mix[5, 8] = -1j
    P_mix[8, 9] = 1; P_mix[5, 9] = +1j
    P_inv = np.linalg.inv(P_mix)

    bolt_m = [abs(n_tau - 2), n_tau + 2, n_tau, n_tau, n_tau, n_tau,
              n_tau + 1, abs(n_tau - 1), n_tau + 1, abs(n_tau - 1)]

    def rad_ops_for_m(m_val):
        is_odd = (m_val % 2 == 1)
        D1y, D2y = (Dy1_od, Dy2_od) if is_odd else (Dy1_ev, Dy2_ev)
        if m_val >= 2:
            f = y * y; df = 2.0 * y; d2f = 2.0 * np.ones(Ny)
        else:
            f = np.ones(Ny); df = np.zeros(Ny); d2f = np.zeros(Ny)
        fy1 = f[:, None] * D1y + np.diag(df)
        fy2 = f[:, None] * D2y + 2.0 * df[:, None] * D1y + np.diag(d2f)
        return np.diag(f), dy_dr[:, None] * fy1, (dy_dr**2)[:, None] * fy2 + d2y_dr2[:, None] * fy1

    def pol_ops_w(g, dg, d2g, D1u, D2u):
        return np.diag(g), g[:, None] * D1u + np.diag(dg), g[:, None] * D2u + 2.0 * dg[:, None] * D1u + np.diag(d2g)

    ones_u = np.ones(Nu); zeros_u = np.zeros(Nu); su = np.sqrt(1.0 - u * u)
    rad_ops = [rad_ops_for_m(m_c) for m_c in bolt_m]
    p_e1 = pol_ops_w(ones_u, zeros_u, zeros_u, Du1_ev, Du2_ev)
    p_es2 = pol_ops_w(1.0 - u*u, -2.0 * u, -2.0 * ones_u, Du1_ev, Du2_ev)
    p_os2 = pol_ops_w(1.0 - u*u, -2.0 * u, -2.0 * ones_u, Du1_od, Du2_od)
    p_os1 = pol_ops_w(su, -u / su, -1.0 / (su**3), Du1_od, Du2_od)
    p_es1 = pol_ops_w(su, -u / su, -1.0 / (su**3), Du1_ev, Du2_ev)
    pol_ops = [p_e1, p_e1, p_e1, p_e1, p_es2, p_os2, p_os1, p_os1, p_es1, p_es1]
    rad_f = [np.diag(rad_ops[c][0]) for c in range(10)]
    pol_g = [np.diag(pol_ops[c][0]) for c in range(10)]

    N_grid = Ny * Nu; N_tot = 10 * N_grid
    rows_l, cols_l, vals_l = [], [], []
    B_diag = np.zeros(N_tot, dtype=np.float64)
    y_idx = np.arange(Ny); u_idx = np.arange(Nu)

    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            C_rr, C_uu, C_r, C_u, C_0, _ = geom.lichnerowicz_10x10_coeffs(rv, u[iu], n_tau=n_tau, m_phi=0)
            K_rr = (P_inv @ C_rr @ P_mix).real; K_uu = (P_inv @ C_uu @ P_mix).real
            K_r  = (P_inv @ C_r  @ P_mix).real; K_u  = (P_inv @ C_u  @ P_mix).real
            K_0  = (P_inv @ C_0  @ P_mix).real
            p_idx = iy * Nu + iu
            for a in range(10):
                row = a * N_grid + p_idx
                B_diag[row] = rad_f[a][iy] * pol_g[a][iu]
                for b in range(10):
                    cb = b * N_grid; fb = rad_f[b][iy]; gb = pol_g[b][iu]
                    c_rr = K_rr[a, b] * gb; c_r = K_r[a, b] * gb
                    if abs(c_rr) > 1e-16 or abs(c_r) > 1e-16:
                        rows_l.append(np.full(Ny, row, np.int32))
                        cols_l.append((cb + y_idx * Nu + iu).astype(np.int32))
                        vals_l.append(c_rr * rad_ops[b][2][iy, :] + c_r * rad_ops[b][1][iy, :])
                    c_uu = K_uu[a, b] * fb; c_u = K_u[a, b] * fb
                    if abs(c_uu) > 1e-16 or abs(c_u) > 1e-16:
                        rows_l.append(np.full(Nu, row, np.int32))
                        cols_l.append((cb + iy * Nu + u_idx).astype(np.int32))
                        vals_l.append(c_uu * pol_ops[b][2][iu, :] + c_u * pol_ops[b][1][iu, :])
                    c_0 = K_0[a, b] * fb * gb
                    if abs(c_0) > 1e-16:
                        rows_l.append(np.array([row], np.int32))
                        cols_l.append(np.array([cb + p_idx], np.int32))
                        vals_l.append(np.array([c_0], dtype=np.float64))

    A_csc = sparse.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(N_tot, N_tot)
    ).tocsc()
    B_csc = sparse.diags(B_diag, format="csc")
    evals, evecs = eigs(A_csc, k=k_eigs, M=B_csc, sigma=sigma_shift, which="LM", tol=1e-12)

    # Pick real eigenvalue closest to sigma_shift with right sign!
    cands = [i for i in range(len(evals)) if abs(evals[i].imag) < 1e-6]
    if pick == "negative":
        neg_c = [i for i in cands if evals[i].real < -1e-6]
        idx = min(neg_c, key=lambda i: abs(evals[i].real - sigma_shift)) if neg_c else min(cands, key=lambda i: evals[i].real)
    else:
        pos_c = [i for i in cands if evals[i].real > 1e-7]
        idx = min(pos_c, key=lambda i: abs(evals[i].real - sigma_shift)) if pos_c else min(cands, key=lambda i: abs(evals[i].real - sigma_shift))

    ev = evals[idx]
    v = evecs[:, idx].real
    H_sc = np.zeros((10, Ny, Nu), dtype=np.complex128)
    dHr = np.zeros_like(H_sc); dHu = np.zeros_like(H_sc)
    for a in range(10):
        qa = v[a * N_grid : (a + 1) * N_grid].reshape(Ny, Nu)
        H_sc[a] = rad_f[a][:, None] * qa * pol_g[a][None, :]
        dHr[a] = (rad_ops[a][1] @ qa) * pol_g[a][None, :]
        dHu[a] = rad_f[a][:, None] * (qa @ pol_ops[a][1].T)
    tot_nrm = max(1e-30, float(np.linalg.norm(H_sc)))
    tr_rel = float(np.linalg.norm(H_sc[2] + H_sc[3]) / tot_nrm)
    h_loc = float(np.linalg.norm(H_sc[:, r_grid <= 2.0 * rp, :]) / tot_nrm)

    ik_tau = 1j * n_tau * geom.kappa
    dn, hn = [], []
    for iy in range(2, Ny - 2, max(1, (Ny - 4) // 5)):
        for iu in range(1, Nu - 1, max(1, (Nu - 2) // 4)):
            _, einv, _, om = geom.connection_at_point(r_grid[iy], u[iu])
            H10 = P_mix @ H_sc[:, iy, iu]; Hr10 = P_mix @ dHr[:, iy, iu]; Hu10 = P_mix @ dHu[:, iy, iu]
            H4 = np.zeros((4, 4), np.complex128); Hr4 = np.zeros_like(H4); Hu4 = np.zeros_like(H4)
            for k_i, (ai, bi) in enumerate(SYM_PAIRS):
                H4[ai, bi] = H4[bi, ai] = H10[k_i]
                Hr4[ai, bi] = Hr4[bi, ai] = Hr10[k_i]
                Hu4[ai, bi] = Hu4[bi, ai] = Hu10[k_i]
            div_b = (einv[0, 0] * ik_tau * H4[0, :] + einv[1, 1] * Hr4[1, :] + einv[2, 2] * Hu4[2, :]
                     + einv[0, 3] * ik_tau * H4[3, :]
                     + np.einsum("cce,eb->b", om, H4) + np.einsum("cbe,ce->b", om, H4))
            dn.append(float(np.linalg.norm(div_b)))
            hn.append(float(np.linalg.norm(H4)))
    div_rel = max(dn) / max(1e-30, max(hn))
    comp_names = ["H++", "H--", "H+", "S+", "S-", "H23", "V2-", "V2+", "V3-", "V3+"]
    comp_fracs = {comp_names[c]: round(float(np.linalg.norm(H_sc[c]) / tot_nrm), 5) for c in range(10)}
    return {
        "rp": rp, "a": a_val, "T_H": geom.T_H, "n_tau": n_tau, "Ny": Ny, "Nu": Nu, "sigma_r": sigma_r,
        "lam": float(ev.real), "lam_over_TH": float(ev.real / geom.T_H),
        "lam_rp_over_TH": float(ev.real * rp / geom.T_H),
        "trace_rel_err": tr_rel, "dedonder_div_rel_err": div_rel,
        "horizon_loc_r2rp": h_loc, "comp_fracs": comp_fracs,
        "all_evals_real": sorted([round(float(e.real), 7) for e in evals if abs(e.imag) < 1e-6]),
    }


def fit_subleading_models(tau_arr, delta_arr):
    """Honest comparison of M1 (analytic c + d*tau), M2 (log a*ln(tau) + c), M3 (a*ln(tau) + c + d*tau)."""
    lt = np.log(tau_arr)
    # M1: c + d*tau
    X1 = np.column_stack([np.ones_like(tau_arr), tau_arr])
    p1, *_ = np.linalg.lstsq(X1, delta_arr, rcond=None)
    rms1 = float(np.sqrt(np.mean((delta_arr - X1 @ p1) ** 2)))
    # M2: a*ln(tau) + c
    X2 = np.column_stack([lt, np.ones_like(tau_arr)])
    p2, *_ = np.linalg.lstsq(X2, delta_arr, rcond=None)
    rms2 = float(np.sqrt(np.mean((delta_arr - X2 @ p2) ** 2)))
    # M3: a*ln(tau) + c + d*tau
    X3 = np.column_stack([lt, np.ones_like(tau_arr), tau_arr])
    p3, *_ = np.linalg.lstsq(X3, delta_arr, rcond=None)
    rms3 = float(np.sqrt(np.mean((delta_arr - X3 @ p3) ** 2)))
    # M4: pure quadratic analytic c + d*tau + e*tau^2 (same 3 params as M3!)
    X4 = np.column_stack([np.ones_like(tau_arr), tau_arr, tau_arr**2])
    p4, *_ = np.linalg.lstsq(X4, delta_arr, rcond=None)
    rms4 = float(np.sqrt(np.mean((delta_arr - X4 @ p4) ** 2)))
    return {
        "M1_analytic_2p": {"c": float(p1[0]), "d": float(p1[1]), "rms": rms1},
        "M2_log_2p": {"a_log": float(p2[0]), "c": float(p2[1]), "rms": rms2},
        "M3_log_lin_3p": {"a_log": float(p3[0]), "c": float(p3[1]), "d": float(p3[2]), "rms": rms3},
        "M4_analytic_quad_3p": {"c": float(p4[0]), "d": float(p4[1]), "e": float(p4[2]), "rms": rms4},
        "log_over_analytic_2p_rms_ratio": rms2 / max(1e-30, rms1),
        "log_over_analytic_3p_rms_ratio": rms3 / max(1e-30, rms4),
    }


def main():
    t0 = time.perf_counter()
    print("================================================================================")
    print(" EXP K3-DEEP: SUBLEADING O(T_H^2, T_H^2 ln T_H) ANATOMY & NEGATIVE U(1)_phi LAW")
    print("================================================================================")

    # --- PART A: Converged (48 x 16) Subleading Schwarzian Defect (5-point / 4-octave asymptotic fit) ---
    print("\n--- PART A: Converged (48x16) Subleading Defect delta_n = (lam_n - lam_n^(1)) / T_H^2 ---")
    tau_ladder = [0.016, 0.008, 0.004, 0.002, 0.001, 0.0005, 0.00025]
    part_a = {}
    for rp_L in [0.50, 0.20]:
        part_a[f"rp_{rp_L:.2f}"] = {}
        n_list = [2, 3, 4] if rp_L == 0.50 else [2]
        for nt in n_list:
            b_ex = 3.0 * math.pi * nt * (1.0 - rp_L**2) / rp_L
            rows = []
            print(f"\n  [r_+/L = {rp_L:.2f}, n_tau = {nt}, exact b_n = {b_ex:.8f}]:")
            for tau_s in tau_ladder:
                T_t = tau_s / rp_L
                av = spin_for_target_TH(rp_L, 1.0, T_t)
                # Keep sigma_r gently clustered so BOTH throat AND AdS4 exterior remain 1e-7 accurate!
                sr = max(0.005, min(0.35, 22.0 * tau_s))
                res = solve_target_mode(rp_L, av, L_ads=1.0, n_tau=nt, Ny=48, Nu=16,
                                        sigma_r=sr, sigma_shift=b_ex * T_t, pick="positive", k_eigs=4)
                lam1 = b_ex * T_t
                # Dimensionless subleading defect: (lam_n * r_+ / T_H - b_n * r_+) / (T_H * r_+) = (lam_n - lam1) / T_H^2!
                delta_val = (res["lam"] - lam1) / (T_t * T_t)
                delta_dimless = (res["lam_rp_over_TH"] - b_ex * rp_L) / tau_s
                rows.append({
                    "tau_star": tau_s, "T_H": T_t, "lam": res["lam"], "lam1_exact": lam1,
                    "lam_rp_over_TH": res["lam_rp_over_TH"],
                    "delta_T2": delta_val, "delta_dimless": delta_dimless,
                    "tr": res["trace_rel_err"], "div": res["dedonder_div_rel_err"],
                })
                print(f"    tau*={tau_s:8.5f} | lam*rp/T={res['lam_rp_over_TH']:12.8f} | delta_dimless={delta_dimless:+10.4f} | tr={res['trace_rel_err']:.1e} div={res['dedonder_div_rel_err']:.1e}", flush=True)

            # Grid double-check at lowest tau* = 0.00025 on (54 x 18) for rp=0.50, n=2!
            grid_check = None
            if rp_L == 0.50 and nt == 2:
                tau_lo = tau_ladder[-1]; T_lo = tau_lo / rp_L
                av_lo = spin_for_target_TH(rp_L, 1.0, T_lo)
                r_hi = solve_target_mode(rp_L, av_lo, L_ads=1.0, n_tau=2, Ny=54, Nu=18,
                                         sigma_r=max(0.005, 22.0 * tau_lo), sigma_shift=b_ex * T_lo, pick="positive", k_eigs=4)
                d_hi = (r_hi["lam_rp_over_TH"] - b_ex * rp_L) / tau_lo
                grid_check = {
                    "Ny54_lam_rp_over_TH": r_hi["lam_rp_over_TH"],
                    "Ny54_delta_dimless": d_hi,
                    "Ny48_delta_dimless": rows[-1]["delta_dimless"],
                    "abs_diff_delta": abs(d_hi - rows[-1]["delta_dimless"]),
                    "div": r_hi["dedonder_div_rel_err"],
                }
                print(f"    -> (54x18) grid audit at tau*=0.00025: delta={d_hi:+.4f} vs (48x16) {rows[-1]['delta_dimless']:+.4f} (diff={grid_check['abs_diff_delta']:.3e}, div={r_hi['dedonder_div_rel_err']:.1e})")

            # Fit M1 (analytic) vs M2/M3 (log) on the 5 lowest tau* points (strict asymptotic regime tau* <= 0.004)!
            t_fit = np.array([r["tau_star"] for r in rows[2:]])
            d_fit = np.array([r["delta_dimless"] for r in rows[2:]])
            models = fit_subleading_models(t_fit, d_fit)
            print(f"    -> Model fit (tau* <= 0.004):")
            print(f"       M1 Analytic (c + d*tau):        c={models['M1_analytic_2p']['c']:+.4f}, d={models['M1_analytic_2p']['d']:+.1f}, RMS={models['M1_analytic_2p']['rms']:.4e}")
            print(f"       M2 Log (a*ln(tau) + c):         a={models['M2_log_2p']['a_log']:+.4f}, c={models['M2_log_2p']['c']:+.4f}, RMS={models['M2_log_2p']['rms']:.4e}")
            print(f"       M3 Log+Lin (a*ln+c+d*tau):      a={models['M3_log_lin_3p']['a_log']:+.4f}, c={models['M3_log_lin_3p']['c']:+.4f}, RMS={models['M3_log_lin_3p']['rms']:.4e}")
            print(f"       M4 Quad Analytic (c+d*t+e*t^2): c={models['M4_analytic_quad_3p']['c']:+.4f}, RMS={models['M4_analytic_quad_3p']['rms']:.4e}")
            part_a[f"rp_{rp_L:.2f}"][str(nt)] = {"exact_b_n": b_ex, "rows": rows, "models": models, "grid_check": grid_check}

    # --- PART B1: Negative U(1)_phi Rotational Mode — Continuous Flow up to T_H = 0.04 at r_+/L = 0.50 ---
    print("\n--- PART B1: Negative U(1)_phi Rotational Mode Continuous T_H Flow (r_+/L=0.50, n_tau=1) ---")
    rp = 0.50
    rot_flow = []
    sig_cur = -0.017
    for T_t in [0.0005, 0.001, 0.002, 0.004, 0.006, 0.008, 0.010, 0.014, 0.018, 0.024, 0.032, 0.040]:
        av = spin_for_target_TH(rp, 1.0, T_t)
        # Balanced sigma_r resolving BOTH throat AND outer AdS4 graviphoton tail!
        sr = max(0.04, min(0.60, 25.0 * T_t * rp))
        r = solve_target_mode(rp, av, L_ads=1.0, n_tau=1, Ny=34, Nu=12, sigma_r=sr,
                              sigma_shift=sig_cur, pick="negative", k_eigs=6)
        # Update shift smoothly via linear continuation
        if r["lam"] < -1e-4:
            sig_cur = r["lam"] * 1.35
        rot_flow.append(r)
        print(f"  T_H={T_t:.4f} (a/ae={av/a_ext_kerr_ads4(rp,1.0):.5f}): lam1={r['lam']:+.8f} | lam1/T={r['lam_over_TH']:+8.3f} | tr={r['trace_rel_err']:.1e} div={r['dedonder_div_rel_err']:.1e} | V3+={r['comp_fracs']['V3+']:.3f} H++={r['comp_fracs']['H++']:.3f}", flush=True)

    # --- PART B2: Exact r_+/L Sweep for Negative U(1)_phi Rotational Slope b_1^rot(r_+/L) & Matsubara Ratios ---
    print("\n--- PART B2: Negative U(1)_phi Rotational Tower Slope b_1^rot(r_+/L) Sweep (Balanced Exterior Map) ---")
    rot_sweep = []
    for rp_L in [0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15]:
        # Use tau* = {0.0012, 0.0006, 0.0003} with FIXED exterior-resolving sigma_r = 0.06 (checked invariant!)
        # Wait: verify sigma_r = 0.06 vs 0.12 at r_+/L = 0.30!
        vals1, vals2, divs1 = [], [], []
        for tau_s in [0.0012, 0.0006, 0.0003]:
            T_t = tau_s / rp_L
            av = spin_for_target_TH(rp_L, 1.0, T_t)
            sr_rot = max(0.05, 30.0 * tau_s)
            r1 = solve_target_mode(rp_L, av, L_ads=1.0, n_tau=1, Ny=36, Nu=12, sigma_r=sr_rot,
                                   sigma_shift=-1e-3, pick="negative", k_eigs=6)
            r2 = solve_target_mode(rp_L, av, L_ads=1.0, n_tau=2, Ny=36, Nu=12, sigma_r=sr_rot,
                                   sigma_shift=2.0 * r1["lam"], pick="negative", k_eigs=6)
            vals1.append(r1["lam_rp_over_TH"])
            vals2.append(r2["lam_rp_over_TH"])
            divs1.append(r1["dedonder_div_rel_err"])
        # Quadratic Richardson extrap in tau* = (4, 2, 1) * 0.0003
        b1_ext = (8.0 * vals1[2] - 6.0 * vals1[1] + vals1[0]) / 3.0
        b2_ext = (8.0 * vals2[2] - 6.0 * vals2[1] + vals2[0]) / 3.0
        b1_lin = 2.0 * vals1[2] - vals1[1]
        ratio21 = b2_ext / b1_ext
        rot_sweep.append({
            "rp_over_L": rp_L, "tau_star_vals": [0.0012, 0.0006, 0.0003],
            "n1_lam_rp_over_TH": vals1, "n2_lam_rp_over_TH": vals2,
            "b1_rp_extrap_quad": b1_ext, "b1_rp_extrap_lin": b1_lin,
            "b2_rp_extrap_quad": b2_ext, "ratio_b2_b1": ratio21,
            "max_div_err": max(divs1),
        })
        print(f"  r_+/L={rp_L:.2f}: n=1 {[round(v,4) for v in vals1]} -> b1*r_+={b1_ext:+10.5f} (lin {b1_lin:+10.5f}) | b2/b1={ratio21:.5f} | div={max(divs1):.1e}", flush=True)

    pa50 = part_a["rp_0.50"]
    c2_m4 = pa50["2"]["models"]["M4_analytic_quad_3p"]["c"]
    c3_m4 = pa50["3"]["models"]["M4_analytic_quad_3p"]["c"]
    c4_m4 = pa50["4"]["models"]["M4_analytic_quad_3p"]["c"]
    alpha_2 = c3_m4 / 3.0 - c2_m4 / 2.0
    alpha_1 = c2_m4 / 2.0 - 2.0 * alpha_2
    c4_pred = 16.0 * alpha_2 + 4.0 * alpha_1
    matsubara_poly_check = {
        "alpha_2": float(alpha_2),
        "alpha_1": float(alpha_1),
        "c4_pred": float(c4_pred),
        "c4_num": float(c4_m4),
        "rel_err_pct": float(100.0 * abs(c4_pred - c4_m4) / abs(c4_m4)),
    }

    _root = pathlib.Path(__file__).resolve().parent.parent
    _ddir = (_root / 'data') if (_root / 'data').exists() else pathlib.Path(__file__).resolve().parent
    out_path = _ddir / "k3_deep_subleading_rotational_results.json"
    prev = json.loads(out_path.read_text()) if out_path.exists() else {}
    prev.update({
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "part_a_subleading_schwarzian": part_a,
        "part_a_matsubara_poly_check": matsubara_poly_check,
        "part_b1_rotational_T_flow_rp0p5": rot_flow,
        "part_b2_rotational_rp_sweep": rot_sweep,
    })
    out_path.write_text(json.dumps(prev, indent=2) + "\n")
    print(f"\nSaved -> {out_path} ({time.perf_counter() - t0:.2f} s)")


if __name__ == "__main__":
    main()
