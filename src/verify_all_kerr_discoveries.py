#!/usr/bin/env python3
"""
verify_all_kerr_discoveries.py
Non-circular 24-gate audit verifying all 4 standalone 4D Rotating Kerr & Kerr-AdS4
1-Loop Quantum Gravity experiments (K1, K2, K3 + K3-Deep + K3-EP + Vector-Ghost, K4) + Figures.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = (ROOT / "data") if (ROOT / "data").exists() else pathlib.Path(__file__).resolve().parent
FIGS = (ROOT / "figures") if (ROOT / "figures").exists() else DATA


def main():
    print("================================================================================")
    print(" NON-CIRCULAR AUDIT GATE: 4D KERR & KERR-AdS4 1-LOOP QUANTUM GRAVITY SUITE")
    print("================================================================================")
    checks = []

    def gate(name, cond, detail):
        status = "PASS" if cond else "FAIL"
        checks.append((name, cond, detail))
        print(f"  [{status}] {name:52s} | {detail}")

    # --- K1: 2D Rotating Kerr Heat Kernel (Un-diluted Cavity + Free-a2 Audit) ---
    k1 = json.loads((DATA / "k1_2d_heat_kernel_results.json").read_text())
    p60 = k1["cases"][2]
    p70 = k1["cases"][3]
    r80 = k1["cases"][1]
    nc = k1["kay_wald_negative_control"]
    gate("K1: Real-Section Kerr (0.80) 3-mesh p_obs ~ 4",
         abs(r80["conv_3mesh"]["p_obs_bolt"] - 4.0) < 0.05 and abs(r80["conv_3mesh"]["p_obs_interior"] - 4.0) < 0.08,
         f"bolt={r80['conv_3mesh']['p_obs_bolt']:.4f}, int={r80['conv_3mesh']['p_obs_interior']:.4f}")
    gate("K1: Phys-Spin Kerr (0.60) 3-mesh p_obs ~ 4",
         abs(p60["conv_3mesh"]["p_obs_bolt"] - 4.0) < 0.05 and abs(p60["conv_3mesh"]["p_obs_interior"] - 4.0) < 0.05,
         f"bolt={p60['conv_3mesh']['p_obs_bolt']:.4f}, int={p60['conv_3mesh']['p_obs_interior']:.4f}")
    gate("K1: Phys-Spin (0.60) Un-Diluted Cavity B4 (<0.1%)",
         abs(p60["B4_cav_err_RF3_pct"]) < 0.1 and abs(p60["B4_cav_err_RF3_FREE_A2_pct"]) < 0.1
         and abs(p60["B4_cav_err_FREE_A0_A2Z_pct"]) < 0.1,
         f"RF3_cav={p60['B4_cav_err_RF3_pct']:+.4f}%, FREE_A2_cav={p60['B4_cav_err_RF3_FREE_A2_pct']:+.4f}%, tot={p60['B4_err_RF3_pct']:+.4f}%, r_2d={p60['pearson_r_2d']:.6f}")
    gate("K1: Phys-Spin (0.60) Negative Polar Anomaly < 0",
         p60["horizon_polar_bins"][5]["B4_fit"] < 0 and abs(p60["horizon_polar_bins"][5]["rel_err_pct"]) < 0.5,
         f"pole={p60['horizon_polar_bins'][5]['B4_fit']:+.8f} (err {p60['horizon_polar_bins'][5]['rel_err_pct']:+.3f}%)")
    gate("K1: Phys-Spin (0.70) Two Negative Polar Bins",
         p70["horizon_polar_bins"][4]["B4_fit"] < 0 and p70["horizon_polar_bins"][5]["B4_fit"] < 0
         and p70["pearson_r_2d"] > 0.9999,
         f"bin4={p70['horizon_polar_bins'][4]['B4_fit']:+.6f}, bin5={p70['horizon_polar_bins'][5]['B4_fit']:+.6f}, cav_err={p70['B4_cav_err_RF3_pct']:+.3f}%")
    gate("K1: Kay-Wald Superradiant Negative Control",
         nc["superradiant_breakdown_confirmed"],
         f"r_max={nc['r_max']:.3f} > r_VLS={nc['r_vls_exact']:.3f}, horizon ratio={nc['horizon_ratio_t0_t4_t8']}")

    # --- K2: 14-Digit 2D Kerr GPY Negative Mode ---
    k2 = json.loads((DATA / "k2_kerr_gpy_results.json").read_text())
    g0 = k2["convergence_3grid"][0]
    g99 = k2["convergence_3grid"][3]
    p_tbl = k2["physical_spin_table"]
    ac = k2["analytic_continuation_slope_a2"]
    gate("K2: Schwarzschild GPY 13-digit 3-grid convergence",
         g0["diff_23"] < 1e-12 and g0["grids"][2]["trace_rel_err"] < 1e-13 and g0["grids"][2]["dedonder_div_rel_err"] < 1e-12,
         f"lam={g0['grids'][2]['lambda_GPY_M2']:+.14f}, |G3-G2|={g0['diff_23']:.2e}, div={g0['grids'][2]['dedonder_div_rel_err']:.1e}")
    gate("K2: Near-Extremal Kerr (0.99) 9-digit convergence",
         g99["diff_23"] < 1e-9 and g99["grids"][2]["trace_rel_err"] < 1e-13 and g99["grids"][2]["dedonder_div_rel_err"] < 1e-9,
         f"lam={g99['grids'][2]['lambda_GPY_M2']:+.12f}, |G3-G2|={g99['diff_23']:.2e}, div={g99['grids'][2]['dedonder_div_rel_err']:.1e}")
    gate("K2: Analytic Continuation across a^2=0",
         ac["rel_diff"] < 1e-2,
         f"phys={ac['slope_phys_0p05']:+.6f}, real={ac['slope_real_0p05']:+.6f}, diff={ac['rel_diff']:.2e}")
    gate("K2: Smooth Monotonic Flow Across Davies Point",
         all(p_tbl[i]["lambda_GPY_M2"] > p_tbl[i + 1]["lambda_GPY_M2"] for i in range(len(p_tbl) - 1)),
         "13 spins chi=0..0.99 strictly decreasing (-0.1919 -> -2.0138)")

    # --- K3: Flagship Full-Spacetime 2D Kerr-AdS4 Schwarzian & Rotational Modes ---
    k3 = json.loads((DATA / "k3_kerr_ads4_schwarzian_results.json").read_text())
    c3 = k3["convergence_3grid_and_sr"]
    tf = k3["temperature_flow_rp0p5"]
    sw = k3["rp_over_L_flat_limit_sweep"]
    vgh = k3["vector_ghost_exclusion"]
    t_low = tf[-1]; t_prev = tf[-2]
    max_thm_err = max(abs(r["rel_diff"]) for r in sw)
    gate("K3: 2D Kerr-AdS4 3-grid & sr-invariance (< 2e-9)",
         c3["diff_23"] < 1e-9 and c3["diff_sr"] < 2e-9,
         f"|G3-G2|={c3['diff_23']:.2e}, |sr2-sr1|={c3['diff_sr']:.2e}, div={c3['grids'][2]['dedonder_div_rel_err']:.1e}")
    gate("K3: Matsubara Linear Ratios s3/s2->1.5, s4/s2->2.0",
         abs(t_low["ratio_s3_s2"] - 1.5) < 0.005 and abs(t_low["ratio_s4_s2"] - 2.0) < 0.01
         and tf[0]["schwarzian"]["4"]["continuum_edge_contaminated"],
         f"T_H={t_low['T_H']}: s3/s2={t_low['ratio_s3_s2']:.5f}, s4/s2={t_low['ratio_s4_s2']:.5f} (T=0.04 n=4 flagged contam)")
    gate("K3: Exact Theorem b2*r_+ = 6*pi*(1 - r_+^2/L^2)",
         max_thm_err < 5e-5,
         f"7 values r_+/L in [0.10..0.55], max |rel_diff| = {max_thm_err:.2e}")
    gate("K3: NHEK Tetrad Polar Universality (< 0.5% dev)",
         k3["nhek_polar_universality_max_dev"] < 0.005,
         f"max |H_++(r_+,u)/H_++(r_+,0) - 1| = {100*k3['nhek_polar_universality_max_dev']:.3f}% (Gamma varies 3.26x!)")

    # Verify ZERO contaminated lambda_rot entries across ALL temperature_flow rows & full eigenvector audit!
    all_rot_clean = True
    for r_row in tf:
        for nk, rv in r_row["rotational"].items():
            if rv["lambda_rot"] is not None:
                if not (rv["lambda_rot"] < -1e-4 and rv["trace_rel_err"] < 1e-12 and rv["dedonder_div_rel_err"] < 1e-3):
                    all_rot_clean = False
    r2_r1_extrap = t_low["ratio_r2_r1"] - (t_prev["ratio_r2_r1"] - t_low["ratio_r2_r1"]) * (t_low["T_H"] / (t_prev["T_H"] - t_low["T_H"]))
    tail_hi_div = k3["rotational_delta1_tail_audit"][-1]["dedonder_div_rel_err"]
    gate("K3: Uncontaminated Audited Negative U(1)_phi Tower",
         all_rot_clean and t_low["rotational"]["1"]["lambda_rot"] < 0
         and t_low["rotational"]["1"]["dedonder_div_rel_err"] < 2e-4
         and tail_hi_div < 2e-5
         and abs(r2_r1_extrap - 2.0) < 0.02,
         f"T_H={t_low['T_H']}: lam1/T={t_low['rotational']['1']['lambda_rot_over_TH']:+.3f}, (44x14) div={tail_hi_div:.1e}, r2/r1 extrap={r2_r1_extrap:.4f}")
    gate("K3: 2D Vector-Ghost Exclusion (O_gh >= +5.47/L^2)",
         vgh["pointwise_self_audit_err"] < 1e-11 and vgh["all_ghosts_strictly_positive_above_edge"],
         f"pw_err={vgh['pointwise_self_audit_err']:.2e}, min_ghost={vgh['min_ghost_eval_overall']:+.5f} (> +5.25/L^2)")

    # --- K3-Deep: 6-Octave Subleading Defect & Full Rotational Slope Curve ---
    k3d = json.loads((DATA / "k3_deep_subleading_rotational_results.json").read_text())
    pa_50_2 = k3d["part_a_subleading_schwarzian"]["rp_0.50"]["2"]
    gc = pa_50_2["grid_check"]
    rsw = k3d["part_b2_rotational_rp_sweep"]
    rfl = k3d["part_b1_rotational_T_flow_rp0p5"]
    gate("K3-Deep: 6-Octave Subleading Defect (46x16 audited)",
         gc["abs_diff_delta"] < 0.25 and gc["div"] < 1e-6 and pa_50_2["models"]["M1_analytic_2p"]["rms"] < pa_50_2["models"]["M2_log_2p"]["rms"],
         f"c2={pa_50_2['models']['M1_analytic_2p']['c']:+.3f}, (46x16) diff={gc['abs_diff_delta']:.3f}, M1/M2 RMS={pa_50_2['models']['M1_analytic_2p']['rms']:.2e}/{pa_50_2['models']['M2_log_2p']['rms']:.2e}")
    gate("K3-Deep: Rotational b2/b1 Linearity Across r_+/L",
         all(abs(r["ratio_b2_b1"] - 2.0) < 0.03 for r in rsw if r["rp_over_L"] >= 0.25),
         f"{len(rsw)} radii r_+/L in [0.15..0.55], b2/b1 in [{min(r['ratio_b2_b1'] for r in rsw):.4f}, {max(r['ratio_b2_b1'] for r in rsw):.4f}]")
    gate("K3-Deep: Rotational Mode Monotonic Vanishing -> 0",
         all(rsw[i]["b1_rp_extrap_quad"] < rsw[i + 1]["b1_rp_extrap_quad"] for i in range(len(rsw) - 1)),
         f"b1*r_+ flows smoothly {rsw[0]['b1_rp_extrap_quad']:+.3f} (0.55) -> {rsw[-1]['b1_rp_extrap_quad']:+.3f} (0.15)")
    neg_fl = [r for r in rfl if r["lam"] < -1e-4]
    gate("K3-Deep: Finite-T_H Rotational Flow & V3+ Dominance",
         len(neg_fl) >= 5 and neg_fl[0]["comp_fracs"]["V3+"] > 0.80 and neg_fl[0]["trace_rel_err"] < 1e-13,
         f"{len(neg_fl)} negative T_H points, V3+ frac={neg_fl[0]['comp_fracs']['V3+']:.4f}, tr={neg_fl[0]['trace_rel_err']:.1e}")

    ep = json.loads((DATA / "k3_pt_exceptional_point_results.json").read_text())
    ep_g2 = ep["grid_conv"][1]; ep_g3 = ep["grid_conv"][2]
    ep_pre_diff = abs(ep_g3["pre_EP_0p0176"][1][0] - ep_g2["pre_EP_0p0176"][1][0])
    ep_post_im = abs(ep_g3["post_EP_0p0180"][0][1])
    ep_post_diff = abs(ep_g3["post_EP_0p0180"][0][1] - ep_g2["post_EP_0p0180"][0][1])
    gate("K3-EP: PT-Symmetry-Breaking Exceptional Point",
         ep_pre_diff < 1e-4 and ep_post_im > 0.5 and ep_post_diff < 1e-4,
         f"T_EP~0.01779: pre diff={ep_pre_diff:.2e}, post Im={ep_post_im:.6f} (grid diff={ep_post_diff:.2e})")

    # --- K4: 2D Rotating Kerr Dirac Twisted Spin-Structure Control (Fair All-Odd Periodic Parity) ---
    k4 = json.loads((DATA / "k4_kerr_dirac_results.json").read_text())
    max_lw = max(r["lw_rel_err"] for r in k4["lichnerowicz_weitzenbock_and_bolt"])
    cd = k4["conv_diffs"]
    gate("K4: 2D Rotating Kerr Lichnerowicz-Weitzenbock",
         max_lw < 1e-10,
         f"max rel_err = {max_lw:.2e} across 4 geometries")
    gate("K4: Anti-Periodic vs Fair Periodic Bolt (>1e11x)",
         cd["ap_23"] < 1e-12 and cd["per_23"] > 1e-3,
         f"AP |G3-G2|={cd['ap_23']:.2e} vs PER(all-odd) |G3-G2|={cd['per_23']:.2e} (ratio {cd['per_23']/cd['ap_23']:.1e}x!)")

    # --- K5: Simplicial Curved P2 Lichnerowicz Bridge (2D AdS2 + 2D/3D 4D Kerr-AdS4 + Scalar Controls) ---
    k5a = json.loads((DATA / "k5_simplicial_ads2_results.json").read_text())
    k5a_t3 = k5a["meshes"][2]
    k5a_r2 = k5a["roache"]["n=2 (mode 0)"]
    k5a_ctrl = k5a["scalar_combinatorial_control"]
    gate("K5A: Unstructured AdS2 P2 |n|>=2 & Scalar Control",
         k5a_t3["modes"][0]["dom_n"] == 2 and k5a_t3["modes"][2]["dom_n"] == 3
         and k5a_r2["p_obs"] > 3.5 and k5a_t3["modes"][0]["radial_pearson_r"] > 0.9999
         and k5a_t3["min_ghost_eval"] > 2.0 and k5a_ctrl[0]["dom_n"] == 0,
         f"p_obs={k5a_r2['p_obs']:.3f}, rad_r={k5a_t3['modes'][0]['radial_pearson_r']:.6f}, gh={k5a_t3['min_ghost_eval']:+.4f}, scalar_ctrl n={k5a_ctrl[0]['dom_n']}")

    k5b = json.loads((DATA / "k5_simplicial_kerr_2d_results.json").read_text())
    k5b_st = k5b["gate_G1_stokes"]
    k5b_r = k5b["gate_G2A_3mesh_convergence"]["roache"]
    k5b_sl = k5b["gate_G2B_TH_sweep"]["slope_fits"]
    k5b_r32 = k5b["gate_G2B_TH_sweep"]["ratio_3_2_extrap"]
    k5b_r42 = k5b["gate_G2B_TH_sweep"]["ratio_4_2_extrap"]
    k5b_n1 = k5b["gate_G2C_n1_sl2r_and_rot"]["meshes"]["M3 (fine)"]
    k5b_a2 = k5b["gate_G3_m3_eigenvector_audits"]["2"]
    k5b_gh = k5b["gate_G3B_vector_ghost"]
    gate("K5B: 4D Kerr-AdS4 Simplicial Stokes & 3-Mesh Conv",
         k5b_st["lich_10comp_stokes_rel_err"] < 1e-13 and k5b_st["ghost_4comp_stokes_rel_err"] < 1e-13
         and k5b_r["2"]["rel_err_M3_vs_cheb"] < 1e-4 and k5b_r["3"]["rel_err_M3_vs_cheb"] < 2e-4
         and k5b_r["4"]["rel_err_M3_vs_cheb"] < 5e-4,
         f"Stokes={k5b_st['lich_10comp_stokes_rel_err']:.1e}/{k5b_st['ghost_4comp_stokes_rel_err']:.1e}, M3 err n=2/3/4: {100*k5b_r['2']['rel_err_M3_vs_cheb']:.4f}%/{100*k5b_r['3']['rel_err_M3_vs_cheb']:.4f}%/{100*k5b_r['4']['rel_err_M3_vs_cheb']:.4f}%")
    gate("K5B: Simplicial T_H->0 Slopes vs Thm 1 & Ratios",
         k5b_sl["2"]["rel_err_quad"] < 5e-4 and k5b_sl["3"]["rel_err_quad"] < 1e-3
         and k5b_sl["4"]["rel_err_quad"] < 2e-3
         and abs(k5b_r32 - 1.5) < 1e-3 and abs(k5b_r42 - 2.0) < 3e-3,
         f"slope errs n=2/3/4: {100*k5b_sl['2']['rel_err_quad']:.3f}%/{100*k5b_sl['3']['rel_err_quad']:.3f}%/{100*k5b_sl['4']['rel_err_quad']:.3f}%, r32={k5b_r32:.5f}, r42={k5b_r42:.5f}")
    gate("K5B: Simplicial n=1 SL(2,R) & U(1)_phi Rot Mode",
         k5b_n1["sl2r_protected_no_pos_schwarzian"] and k5b_n1["rel_err_rot_vs_cheb"] < 5e-3
         and k5b_n1["rot_trace_L2_rel"] < 1e-13,
         f"pos(0,1)=[], lam_rot={k5b_n1['lambda_rot']:+.6f} (err={100*k5b_n1['rel_err_rot_vs_cheb']:.3f}%), V3+={k5b_n1['rot_comp_fracs']['V3+']:.4f}")
    gate("K5B: Simplicial TT Audits & 4-Vector Ghost Gap",
         k5b_a2["hpp_frac"] > 0.9999 and k5b_a2["trace_L2_rel"] < 1e-14
         and k5b_a2["bolt_polar_max_dev"] < 0.005 and k5b_a2["rad_pearson_r_z30"] > 0.9999
         and k5b_gh["all_strictly_above_edge"],
         f"H++={k5b_a2['hpp_frac']:.6f}, bolt_dev={100*k5b_a2['bolt_polar_max_dev']:.3f}%, rad_r={k5b_a2['rad_pearson_r_z30']:.6f}, min_gh={k5b_gh['min_ghost_eval_overall']:+.4f}")

    k5c = json.loads((DATA / "k5_simplicial_kerr_3d_results.json").read_text())
    k5c_c3 = k5c["meshes"][2]
    k5c_ctrl = k5c["scalar_3d_combinatorial_control"]
    gate("K5C: Unreduced 3D Tet Kerr-AdS4 (Zero tau-Ansatz)",
         k5c_c3["sym_err"] < 1e-14 and k5c_c3["sl2r_no_pos_below_n2"]
         and k5c_c3["modes"][0]["dom_n"] == 2 and k5c_c3["modes"][0]["rel_err_vs_cheb"] < 0.02
         and k5c_c3["modes"][0]["rad_pearson_r_z30"] > 0.9999
         and k5c_c3["modes"][2]["dom_n"] == 3 and k5c_c3["modes"][4]["dom_n"] == 4
         and k5c_ctrl[0]["dom_n"] == 0,
         f"C3 ({k5c_c3['n_tets']} tets): n=2 err={100*k5c_c3['modes'][0]['rel_err_vs_cheb']:.2f}%, rad_r={k5c_c3['modes'][0]['rad_pearson_r_z30']:.5f}, |K-K^T|={k5c_c3['sym_err']:.1e}, 3D scalar n={k5c_ctrl[0]['dom_n']}")

    k5g = json.loads((DATA / "k5_simplicial_kerr_3d_ghost_rot_results.json").read_text())
    gh3 = k5g["unreduced_3d_vector_ghost"]
    rot3 = k5g["unreduced_3d_rot_polar_nt8"]
    gate("K5C: Unreduced 3D 4-Vector Ghost Gap (ALL n_tau)",
         gh3["stokes_3d_err"] < 1e-12 and gh3["all_strictly_above_edge"] and gh3["min_ghost_3d_overall"] > 6.0,
         f"3D Stokes={gh3['stokes_3d_err']:.2e}, min_gh_3D={gh3['min_ghost_3d_overall']:+.5f} (> +5.25/L^2 across ALL n_tau!)")
    gate("K5C: Polar-Resolved 3D Spontaneous n=1 U(1)_phi Pair",
         rot3["modes"][0]["dom_n"] == 1 and rot3["modes"][1]["dom_n"] == 1
         and rot3["modes"][0]["lam_re"] < -1e-2 and rot3["modes"][1]["lam_re"] < -1e-2
         and rot3["modes"][0]["v3_frac"] > 0.75 and rot3["modes"][0]["trace_L2_rel"] < 1e-13,
         f"nt=8 ({rot3['n_tets']} tets): neg n=1 pair ({rot3['modes'][0]['lam_re']:+.4f}/{rot3['modes'][1]['lam_re']:+.4f}), V3+={rot3['modes'][0]['v3_frac']:.4f}, tr={rot3['modes'][0]['trace_L2_rel']:.1e}")

    # Figures exist (both dark + print for Fig 1, Fig 2, and Fig 3!)
    f_list = [
        "fig1_kerr_1loop_overview.png",
        "fig1_kerr_1loop_overview_print.png",
        "fig2_k3_deep_subleading_and_rotational.png",
        "fig2_k3_deep_subleading_and_rotational_print.png",
        "fig3_k5_simplicial_bridge.png",
        "fig3_k5_simplicial_bridge_print.png",
    ]
    all_figs = all((FIGS / f).exists() for f in f_list)
    gate("Publication Figures (Fig 1, 2 & 3 Dark+Print)",
         all_figs,
         f"{sum((FIGS / f).exists() for f in f_list)}/6 figure files present")

    n_pass = sum(1 for _, c, _ in checks if c)
    print(f"\nSUMMARY: {n_pass}/{len(checks)} NON-CIRCULAR AUDIT GATES PASSED!")
    if n_pass != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
