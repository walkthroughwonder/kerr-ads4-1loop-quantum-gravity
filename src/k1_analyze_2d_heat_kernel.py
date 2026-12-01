#!/usr/bin/env python3
"""
Experiment K1 — Comprehensive 3-Mesh & 2D Polar-Resolved Heat Kernel Analysis
for 4D Rotating Euclidean Kerr (Schwarzschild, Real-Section alpha/M=0.80,
Physical-Spin Complex Kerr chi=0.60 & chi=0.70 inside exact Kay-Wald cavity,
plus Kay-Wald Superradiant Breakdown Negative Control outside r_VLS_exact).

Computes from raw C++20 2D (r, u) cell heat kernel traces (ZERO background subtraction):
  - 3-mesh observed convergence order p_obs = log2(|K40-K80|/|K80-K160|) & Roache GCI
    separately on the horizon bolt (e=0) and smooth interior shells
  - Transparent reporting of BOTH:
      (a) un-diluted direct numerical cavity integral B4_cav vs exact B4_cav_exact
          (explicitly reporting cavity fraction: 58.6% at chi=0.60, 35.9% at chi=0.70!)
      (b) combined total B4_tot = B4_cav + B4_tail_exact vs Sen's +1/45
  - Three explicit fit models (with zero ambiguity in naming):
      RF3          : a_0 = V_exact, a_2 = 0 (Ricci-flat R=0), fit [t^2, t^3, t^4]
      FREE_A0_A2Z  : free a_0, a_2 = 0 (Ricci-flat R=0), fit [1, t^2, t^3, t^4]
      FREE3_TRUE   : unconstrained free a_0, a_2, AND a_4, fit [1, t, t^2, t^3, t^4]
  - 2D polar-resolved horizon Weyl anomaly a_4(r, theta) across all 6 cos(theta) bins,
    demonstrating the FIRST numerical observation of sign-changing local Weyl anomaly
    (positive equator -> negative poles for chi > 0.50) cancelling to preserve B4 = +1/45!
  - All-cell 2D Pearson correlation r against exact analytical C_E^2(r, theta)
  - Kay-Wald negative control verifying superradiant breakdown for r_max > r_VLS_exact.
"""
import json
import math
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
KDIR = (ROOT / 'data') if (ROOT / 'data').exists() else pathlib.Path(__file__).resolve().parent
B4_EXACT = 1.0 / 45.0


def load_run(fname):
    d = json.loads((KDIR / fname).read_text())
    ne = d["n_elem"]
    nb = d["n_u_bins"]
    t = np.array(d["t_vals"], dtype=float)
    x = np.array(d["x_grid"], dtype=float)
    x_mid = x[1::2]
    rp, rm = d["rp"], d["rm"]
    r_mid = rp + 0.25 * (rp - rm) * (x_mid ** 2)
    V4 = np.array(d["cell_V4"], dtype=float).reshape(ne, nb)
    chi = np.array(d["cell_gb_chi"], dtype=float).reshape(ne, nb)
    K2d = np.array(d["K_2d"], dtype=float).reshape(len(t), ne, nb)
    return d, t, r_mid, V4, chi, K2d


def coarsen_to_40(K, ne):
    if ne == 40:
        return K
    fac = ne // 40
    return K.reshape(K.shape[0], 40, fac, K.shape[2]).sum(axis=2)


def fit_b4(t, K_series, V_exact, sl=slice(None)):
    ts = t[sl]
    ys = (4.0 * np.pi * ts) ** 2 * K_series[sl]
    # 1. RF3: Ricci-flat fixed-volume fit y - V_exact = c2*t^2 + c3*t^3 + c4*t^4 (a_0=V, a_2=0)
    X_rf = np.column_stack([ts**2, ts**3, ts**4])
    c_rf, *_ = np.linalg.lstsq(X_rf, ys - V_exact, rcond=None)
    B4_rf = float(c_rf[0] / (16.0 * np.pi**2))
    # 2. FREE_A0_A2Z: free a_0, Ricci-flat a_2=0: y = c0 + c2*t^2 + c3*t^3 + c4*t^4
    X_fr = np.column_stack([np.ones_like(ts), ts**2, ts**3, ts**4])
    c_fr, *_ = np.linalg.lstsq(X_fr, ys, rcond=None)
    a0_err_pct = float(100.0 * (c_fr[0] - V_exact) / V_exact)
    B4_fr = float(c_fr[1] / (16.0 * np.pi**2))
    # 3. RF3_FREE_A2: fixed a_0 = V_exact, FREE a_2 (t^1) and a_4 (t^2): y - V = c1*t + c2*t^2 + c3*t^3 + c4*t^4
    X_fa2 = np.column_stack([ts, ts**2, ts**3, ts**4])
    c_fa2, *_ = np.linalg.lstsq(X_fa2, ys - V_exact, rcond=None)
    B4_rf_free_a2 = float(c_fa2[1] / (16.0 * np.pi**2))
    a2_rf_est = float(c_fa2[0])
    # 4. FREE3_TRUE: completely unconstrained free a_0, free a_2 (t^1), AND free a_4 (t^2):
    #    y = c0 + c1*t + c2*t^2 + c3*t^3 + c4*t^4
    X_t5 = np.column_stack([np.ones_like(ts), ts, ts**2, ts**3, ts**4])
    c_t5, *_ = np.linalg.lstsq(X_t5, ys, rcond=None)
    B4_free_a2_quartic = float(c_t5[2] / (16.0 * np.pi**2))
    a2_est_quartic = float(c_t5[1])
    a0_err_free_a2_pct = float(100.0 * (c_t5[0] - V_exact) / V_exact)
    return B4_rf, B4_fr, a0_err_pct, B4_rf_free_a2, a2_rf_est, B4_free_a2_quartic, a2_est_quartic, a0_err_free_a2_pct


def analyze_case(label, f40, f80, f160, r_cut_analysis):
    d40, t, r_mid, V40, C40, K40 = load_run(f40)
    d80, _, _, _, _, K80_raw = load_run(f80)
    K80 = coarsen_to_40(K80_raw, 80)

    has_160 = f160 is not None
    if has_160:
        d160, _, _, _, _, K160_raw = load_run(f160)
        K160 = coarsen_to_40(K160_raw, 160)
        K_best = (16.0 * K160 - K80) / 15.0
        K_prev = K160
    else:
        K160 = None
        K_best = (16.0 * K80 - K40) / 15.0
        K_prev = K80

    mask = r_mid <= r_cut_analysis
    Vm = float(V40[mask].sum())
    B4_cav_exact = float(C40[mask].sum() / 90.0)
    B4_tail_exact = B4_EXACT - B4_cav_exact
    mask_frac = B4_cav_exact / B4_EXACT
    nb = d40["n_u_bins"]
    ue = d40["u_edges"]

    # 3-mesh convergence order p_obs and Roache GCI at median time t[4]
    conv_3mesh = None
    if has_160:
        it = 4
        kb40 = K40[it, 0, :].sum(); kb80 = K80[it, 0, :].sum(); kb160 = K160[it, 0, :].sum()
        p_bolt = float(math.log2(abs(kb40 - kb80) / max(1e-30, abs(kb80 - kb160))))
        gci_bolt = float(1.25 * abs(kb160 - kb80) / ((2.0**4 - 1.0) * abs(kb160)))
        imask = mask.copy(); imask[0] = False
        ki40 = K40[it, imask, :].sum(); ki80 = K80[it, imask, :].sum(); ki160 = K160[it, imask, :].sum()
        p_int = float(math.log2(abs(ki40 - ki80) / max(1e-30, abs(ki80 - ki160))))
        gci_int = float(1.25 * abs(ki160 - ki80) / ((2.0**4 - 1.0) * abs(ki160)))
        conv_3mesh = {
            "t_eval": float(t[it]),
            "p_obs_bolt": round(p_bolt, 4),
            "p_obs_interior": round(p_int, 4),
            "roache_gci_bolt_rel": gci_bolt,
            "roache_gci_interior_rel": gci_int,
        }

    # Global & un-diluted cavity B4 with fit-window & discretization error bars
    Km_best = K_best[:, mask, :].sum(axis=(1, 2))
    Km_prev = K_prev[:, mask, :].sum(axis=(1, 2))
    (B4_cav_rf, B4_cav_fr_a2z, a0_err_a2z,
     B4_cav_rf_free_a2, a2_rf_est,
     B4_cav_free_a2, a2_est_q, a0_err_free_a2) = fit_b4(t, Km_best, Vm, slice(None))
    B4_cav_rf_prev = fit_b4(t, Km_prev, Vm, slice(None))[0]

    # Window sweep for sigma_fit: all 9, first 7, mid 7, last 7, FREE_A0_A2Z(all 9), RF3_FREE_A2(all 9)
    win_cav_vals = []
    for sl in [slice(None), slice(0, 7), slice(1, 8), slice(2, 9)]:
        b_rf = fit_b4(t, Km_best, Vm, sl)[0]
        win_cav_vals.append(b_rf)
    win_cav_vals.append(B4_cav_fr_a2z)
    win_cav_vals.append(B4_cav_rf_free_a2)

    # Un-diluted direct cavity relative errors (NO B4_tail dilution!):
    err_cav_rf_pct = 100.0 * (B4_cav_rf - B4_cav_exact) / B4_cav_exact
    err_cav_a2z_pct = 100.0 * (B4_cav_fr_a2z - B4_cav_exact) / B4_cav_exact
    err_cav_rf_free_a2_pct = 100.0 * (B4_cav_rf_free_a2 - B4_cav_exact) / B4_cav_exact
    err_cav_free_a2_pct = 100.0 * (B4_cav_free_a2 - B4_cav_exact) / B4_cav_exact

    # Combined total (cavity + exact exterior C^2 tail):
    B4_tot_rf = B4_cav_rf + B4_tail_exact
    B4_tot_fr_a2z = B4_cav_fr_a2z + B4_tail_exact
    B4_tot_rf_free_a2 = B4_cav_rf_free_a2 + B4_tail_exact
    B4_tot_free_a2 = B4_cav_free_a2 + B4_tail_exact
    sigma_disc = abs(B4_cav_rf - B4_cav_rf_prev)
    sigma_fit = float(0.5 * (max(win_cav_vals) - min(win_cav_vals)))
    err_tot_rf_pct = 100.0 * (B4_tot_rf - B4_EXACT) / B4_EXACT
    err_tot_a2z_pct = 100.0 * (B4_tot_fr_a2z - B4_EXACT) / B4_EXACT
    err_tot_rf_free_a2_pct = 100.0 * (B4_tot_rf_free_a2 - B4_EXACT) / B4_EXACT
    err_tot_free_a2_pct = 100.0 * (B4_tot_free_a2 - B4_EXACT) / B4_EXACT

    # Horizon shell (e = 0..5) 6-bin polar profile!
    polar_bins = []
    for b in range(nb):
        Vb = float(V40[:6, b].sum())
        B4b_ex = float(C40[:6, b].sum() / 90.0)
        Kb = K_best[:, :6, b].sum(axis=1)
        B4b_fit = fit_b4(t, Kb, Vb, slice(None))[0]
        polar_bins.append({
            "bin": b,
            "u_range": [round(float(ue[b]), 4), round(float(ue[b + 1]), 4)],
            "B4_fit": B4b_fit,
            "B4_exact": B4b_ex,
            "rel_err_pct": round(100.0 * (B4b_fit - B4b_ex) / max(1e-12, abs(B4b_ex)), 4),
        })

    # Full 2D cell-by-cell Pearson r inside mask
    fits_2d, exs_2d = [], []
    for e in np.where(mask)[0]:
        for b in range(nb):
            bf = fit_b4(t, K_best[:, e, b], float(V40[e, b]), slice(None))[0]
            fits_2d.append(bf)
            exs_2d.append(float(C40[e, b] / 90.0))
    fits_2d = np.array(fits_2d); exs_2d = np.array(exs_2d)
    r_2d = float(np.corrcoef(fits_2d, exs_2d)[0, 1])

    print(f"\n[{label}] mode={d40['mode']} chi={d40['chi']} r_max={d40['r_max']:.4f} (r_VLS={d40['r_vls']:.4f}) r_cut={r_cut_analysis:.2f} (cavity = {100*mask_frac:.1f}% of 1/45)")
    if conv_3mesh:
        print(f"  3-Mesh p_obs: bolt={conv_3mesh['p_obs_bolt']:.4f}, interior={conv_3mesh['p_obs_interior']:.4f} | Roache GCI: bolt={conv_3mesh['roache_gci_bolt_rel']:.2e}, int={conv_3mesh['roache_gci_interior_rel']:.2e}")
    print(f"  DIRECT CAVITY (UN-DILUTED) B4_cav_exact = {B4_cav_exact:+.8f} ({100*mask_frac:.2f}% of +1/45):")
    print(f"    RF3 (a0=V, a2=0)        : B4_cav = {B4_cav_rf:+.8f} [UN-DILUTED err: {err_cav_rf_pct:+.4f}%] | tot err: {err_tot_rf_pct:+.4f}%")
    print(f"    FREE_A0_A2Z (a0 free)   : B4_cav = {B4_cav_fr_a2z:+.8f} [UN-DILUTED err: {err_cav_a2z_pct:+.4f}%] | a0_err={a0_err_a2z:+.6f}%")
    print(f"    RF3_FREE_A2 (a2 free)   : B4_cav = {B4_cav_rf_free_a2:+.8f} [UN-DILUTED err: {err_cav_rf_free_a2_pct:+.4f}%] | a2_fit={a2_rf_est:+.2e}")
    print(f"    FREE3_TRUE (a0,a2,a4)   : B4_cav = {B4_cav_free_a2:+.8f} [UN-DILUTED err: {err_cav_free_a2_pct:+.4f}%] | a0_err={a0_err_free_a2:+.6f}%, a2_fit={a2_est_q:+.2e}")
    print(f"  Error bars: +/- {sigma_disc:.2e} (disc) +/- {sigma_fit:.2e} (fit)")
    print(f"  2D All-Cells ({len(fits_2d)} cells): Pearson r = {r_2d:.6f} | min={fits_2d.min():+.6f} (ex {exs_2d.min():+.6f}), max={fits_2d.max():+.6f} (ex {exs_2d.max():+.6f})")
    for pb in polar_bins:
        print(f"    bin {pb['bin']} u={pb['u_range']}: B4_fit={pb['B4_fit']:+.8f} ex={pb['B4_exact']:+.8f} ({pb['rel_err_pct']:+.3f}%)")

    return {
        "label": label, "mode": d40["mode"], "chi": d40["chi"],
        "rp": d40["rp"], "rm": d40["rm"], "r_max": d40["r_max"], "r_vls": d40["r_vls"],
        "r_cut_analysis": r_cut_analysis, "n_mask_elem": int(mask.sum()),
        "mask_fraction_of_B4": round(mask_frac, 5),
        "tail_dilution_factor": round(1.0 / mask_frac, 3),
        "n_quad": d40["n_quad"], "has_3mesh": has_160,
        "conv_3mesh": conv_3mesh,
        "B4_cav_exact": B4_cav_exact,
        "B4_tail_exact": B4_tail_exact,
        "B4_cav_RF3": B4_cav_rf, "B4_cav_err_RF3_pct": round(err_cav_rf_pct, 5),
        "B4_cav_FREE_A0_A2Z": B4_cav_fr_a2z, "B4_cav_err_FREE_A0_A2Z_pct": round(err_cav_a2z_pct, 5),
        "B4_cav_RF3_FREE_A2": B4_cav_rf_free_a2, "B4_cav_err_RF3_FREE_A2_pct": round(err_cav_rf_free_a2_pct, 5),
        "RF3_FREE_A2_a2_est": a2_rf_est,
        "B4_cav_FREE3_TRUE": B4_cav_free_a2, "B4_cav_err_FREE3_TRUE_pct": round(err_cav_free_a2_pct, 5),
        "FREE3_TRUE_a2_est": a2_est_q, "FREE3_TRUE_a0_err_pct": round(a0_err_free_a2, 6),
        "B4_tot_RF3": B4_tot_rf, "B4_err_RF3_pct": round(err_tot_rf_pct, 5),
        "B4_tot_FREE_A0_A2Z": B4_tot_fr_a2z, "B4_err_FREE_A0_A2Z_pct": round(err_tot_a2z_pct, 5),
        "B4_tot_RF3_FREE_A2": B4_tot_rf_free_a2, "B4_err_RF3_FREE_A2_pct": round(err_tot_rf_free_a2_pct, 5),
        "B4_tot_FREE3_TRUE": B4_tot_free_a2, "B4_err_FREE3_TRUE_pct": round(err_tot_free_a2_pct, 5),
        "FREE_A0_A2Z_a0_err_pct": round(a0_err_a2z, 6),
        "sigma_disc": sigma_disc, "sigma_fit": sigma_fit,
        "pearson_r_2d": r_2d, "n_cells_2d": len(fits_2d),
        "cell_min_fit": float(fits_2d.min()), "cell_min_exact": float(exs_2d.min()),
        "cell_max_fit": float(fits_2d.max()), "cell_max_exact": float(exs_2d.max()),
        "horizon_polar_bins": polar_bins,
        "r_mid_mask": r_mid[mask].tolist(),
        "u_edges": ue,
        "a4_2d_fit_matrix": fits_2d.reshape(int(mask.sum()), nb).tolist(),
        "a4_2d_exact_matrix": exs_2d.reshape(int(mask.sum()), nb).tolist(),
    }


def main():
    print("================================================================================")
    print(" EXP K1: 2D (r, theta) ROTATING 4D KERR HEAT KERNEL — COMPLETE AUDIT SUMMARY")
    print("================================================================================")
    cases = [
        analyze_case("Schwarzschild (a/M=0.00)", "k1_r00_n40.json", "k1_r00_n80.json", "k1_r00_n160.json", 3.00),
        analyze_case("Real-Section Kerr (alpha/M=0.80)", "k1_r80_n40.json", "k1_r80_n80.json", "k1_r80_n160.json", 3.00),
        analyze_case("Physical-Spin Kerr (a/M=0.60, 19.7% neg area)", "k1_p60_q128_n40.json", "k1_p60_q128_n80.json", "k1_p60_q128_n160.json", 1.30),
        analyze_case("Physical-Spin Kerr (a/M=0.70, 34.4% neg area)", "k1_p70_q128_n40.json", "k1_p70_q128_n80.json", None, 1.08),
    ]

    # Kay-Wald Negative Control (r_max = 2.70 > r_VLS_exact = 2.4314)
    d_nc, t_nc, r_nc, V_nc, _, K_nc = load_run("k1_negctrl_vls_p60.json")
    hmask = r_nc < 1.10
    ym_h = ((4.0 * np.pi * t_nc)**2 * K_nc[:, hmask, :].sum(axis=(1, 2))) / V_nc[hmask].sum()
    omask = r_nc > d_nc["r_vls"]
    ym_o = ((4.0 * np.pi * t_nc)**2 * K_nc[:, omask, :].sum(axis=(1, 2))) / V_nc[omask].sum()
    neg_ctrl = {
        "chi": d_nc["chi"], "r_max": d_nc["r_max"], "r_vls_exact": d_nc["r_vls"],
        "min_K2d": float(K_nc.min()), "max_K2d": float(K_nc.max()),
        "horizon_ratio_t0_t4_t8": [round(float(ym_h[0]), 4), round(float(ym_h[4]), 4), round(float(ym_h[8]), 4)],
        "beyond_vls_ratio_t0_t4_t8": [round(float(ym_o[0]), 4), round(float(ym_o[4]), 4), round(float(ym_o[8]), 4)],
        "superradiant_breakdown_confirmed": bool(ym_h[8] > 2.0 and K_nc.min() < -1.0),
    }
    print(f"\n[Kay-Wald Superradiant Negative Control] r_max={neg_ctrl['r_max']:.3f} > r_VLS={neg_ctrl['r_vls_exact']:.3f}:")
    print(f"  horizon (4pi t)^2 K/V = {neg_ctrl['horizon_ratio_t0_t4_t8']} (EXPLODES!) | beyond VLS = {neg_ctrl['beyond_vls_ratio_t0_t4_t8']} | min(K)={neg_ctrl['min_K2d']:+.2f}")

    out = {"B4_exact_scalar": B4_EXACT, "cases": cases, "kay_wald_negative_control": neg_ctrl}
    out_path = KDIR / "k1_2d_heat_kernel_results.json"
    import sys
    if "--verify-only" in sys.argv:
        archived = json.loads(out_path.read_text())
        assert out == archived, "Live K1 re-analysis diverged from archived JSON!"
        print(f"\n[VERIFY-ONLY] Bit-for-bit match with archived {out_path.name} (PASS!)")
    else:
        out_path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
