#!/usr/bin/env python3
"""
Experiment K3-EP — Non-Hermitian PT-Symmetry-Breaking Exceptional Point
in the 4D Complex Euclidean Kerr-AdS4 (r_+/L = 0.50, n_tau = 1) Lichnerowicz Spectrum.

Upgraded for v1.2.0:
  - Archives full eigenvector trace, de Donder divergence, horizon localization, component
    norm fractions (V3+, H++, H+, S+), and right-eigenvector collinearity |<v1, v2>| across T_H!
  - Archives explicit 3-grid convergence ((24x10), (30x12), (38x14)) AND 3-sigma_r
    coordinate-invariance (sigma_r in {0.10, 0.20, 0.40}) at T_H = 0.0176 and T_H = 0.0180!
"""
import json
import pathlib
import time
import numpy as np
from scipy.sparse.linalg import eigs

from kerr_tetrad_lichnerowicz import KerrGeometry
from k3_kerr_ads4_schwarzian_modes import (
    spin_for_target_TH,
    a_ext_kerr_ads4,
    _assemble_10comp_system,
    _audit_eigenvector,
)


def solve_complex_eigs_n1(rp, T_t, Ny=32, Nu=12, sigma_r=0.20, sigma_shift=-3.2, k_eigs=10, audit=True):
    av = spin_for_target_TH(rp, 1.0, T_t)
    geom = KerrGeometry(rp, av, mode="phys", L_ads=1.0)
    A, B, P_mix, r_grid, u, rad_ops, pol_ops, rad_f, pol_g, _ = _assemble_10comp_system(
        geom, 1, Ny=Ny, Nu=Nu, sigma_r=sigma_r
    )
    ev, vr = eigs(A, k=k_eigs, M=B, sigma=sigma_shift, which="LM", tol=1e-12, maxiter=2000)
    neg_idx = [i for i in range(len(ev)) if ev[i].real < 0.0]
    neg_idx.sort(key=lambda i: (ev[i].real, ev[i].imag))
    neg_ev = [ev[i] for i in neg_idx]
    audits = []
    collinearity = None
    if audit and len(neg_idx) >= 1:
        if len(neg_idx) >= 2:
            v0 = vr[:, neg_idx[0]]
            v1 = vr[:, neg_idx[1]]
            collinearity = float(abs(np.vdot(v0, v1)) / (np.linalg.norm(v0) * np.linalg.norm(v1)))
        for idx in neg_idx[:2]:
            _, tr, div, hpp, hloc, cfracs = _audit_eigenvector(
                geom, 1, vr[:, idx], P_mix, r_grid, u, rad_ops, pol_ops, rad_f, pol_g
            )
            audits.append({
                "lam": [float(ev[idx].real), float(ev[idx].imag)],
                "trace_rel_err": float(tr),
                "dedonder_div_rel_err": float(div),
                "horizon_loc_r2rp": float(hloc),
                "comp_fracs": cfracs,
            })
    return av, neg_ev, audits, collinearity


def main():
    t0 = time.perf_counter()
    rp = 0.50
    ae = a_ext_kerr_ads4(rp, 1.0)
    print("================================================================================")
    print(" EXP K3-EP (v1.2.0): PT-SYMMETRY-BREAKING EXCEPTIONAL POINT + EIGENVECTOR AUDITS")
    print("================================================================================")
    T_scan = [0.0150, 0.0160, 0.0170, 0.0174, 0.0176, 0.01775, 0.0178, 0.0180, 0.0185, 0.0190, 0.0200]
    scan = []
    for T_t in T_scan:
        sig = -4.2 if T_t <= 0.0155 else (-3.8 if T_t <= 0.0165 else -3.2)
        av, evs, auds, col = solve_complex_eigs_n1(rp, T_t, Ny=32, Nu=12, sigma_r=0.20, sigma_shift=sig, k_eigs=10, audit=True)
        row = {
            "T_H": T_t, "a": av, "a_over_a_ext": av / ae,
            "neg_eigs": [[float(z.real), float(z.imag)] for z in evs[:2]],
            "right_collinearity": col,
            "mode_audits": auds,
        }
        scan.append(row)
        es = ", ".join([f"{z.real:+.6f}{z.imag:+.6f}i" for z in evs[:2]])
        dmax = max((a["dedonder_div_rel_err"] for a in auds), default=0.0)
        tmax = max((a["trace_rel_err"] for a in auds), default=0.0)
        col_s = f"{col:.5f}" if col is not None else "N/A    "
        print(f"  T_H={T_t:.5f} (a/ae={av/ae:.5f}): [{es}] | col={col_s} | tr={tmax:.1e} div={dmax:.1e}", flush=True)

    # 3-grid convergence + full TT eigenvector audit at T=0.0176 (pre-EP) and T=0.0180 (post-EP)
    grid_conv = []
    for (Ny, Nu) in [(24, 10), (30, 12), (38, 14)]:
        _, e_pre, a_pre, col_pre = solve_complex_eigs_n1(rp, 0.0176, Ny=Ny, Nu=Nu, sigma_r=0.20, sigma_shift=-3.2, audit=True)
        _, e_post, a_post, col_post = solve_complex_eigs_n1(rp, 0.0180, Ny=Ny, Nu=Nu, sigma_r=0.20, sigma_shift=-3.2, audit=True)
        grid_conv.append({
            "Ny": Ny, "Nu": Nu,
            "pre_EP_0p0176": [[float(z.real), float(z.imag)] for z in e_pre[:2]],
            "post_EP_0p0180": [[float(z.real), float(z.imag)] for z in e_post[:2]],
            "pre_collinearity": col_pre, "post_collinearity": col_post,
            "pre_audits": a_pre, "post_audits": a_post,
        })
        print(f"  3-Grid ({Ny}x{Nu}): T=0.0176 -> [{e_pre[0].real:+.7f}, {e_pre[1].real:+.7f}] (div={max(a['dedonder_div_rel_err'] for a in a_pre):.1e}) | "
              f"T=0.0180 -> {e_post[0].real:+.7f} +- {abs(e_post[0].imag):.7f}i (div={max(a['dedonder_div_rel_err'] for a in a_post):.1e})", flush=True)

    # Explicit sigma_r coordinate-invariance check across {0.10, 0.20, 0.40} on 34x12!
    sigr_check = []
    for sr in [0.10, 0.20, 0.40]:
        _, e_pre, _, _ = solve_complex_eigs_n1(rp, 0.0176, Ny=34, Nu=12, sigma_r=sr, sigma_shift=-3.2, audit=False)
        _, e_post, _, _ = solve_complex_eigs_n1(rp, 0.0180, Ny=34, Nu=12, sigma_r=sr, sigma_shift=-3.2, audit=False)
        sigr_check.append({
            "sigma_r": sr,
            "pre_EP_0p0176": [[float(z.real), float(z.imag)] for z in e_pre[:2]],
            "post_EP_0p0180": [[float(z.real), float(z.imag)] for z in e_post[:2]],
        })
    pre_spread = max(abs(r["pre_EP_0p0176"][1][0] - sigr_check[1]["pre_EP_0p0176"][1][0]) for r in sigr_check)
    post_spread = max(abs(abs(r["post_EP_0p0180"][0][1]) - abs(sigr_check[1]["post_EP_0p0180"][0][1])) for r in sigr_check)
    print(f"  sigma_r invariance (0.10/0.20/0.40 on 34x12): pre_spread={pre_spread:.2e}, post_im_spread={post_spread:.2e}", flush=True)

    _root = pathlib.Path(__file__).resolve().parent.parent
    _ddir = (_root / "data") if (_root / "data").exists() else pathlib.Path(__file__).resolve().parent
    out_path = _ddir / "k3_pt_exceptional_point_results.json"
    out_path.write_text(json.dumps({
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rp_over_L": rp, "n_tau": 1,
        "scan": scan, "grid_conv": grid_conv,
        "sigma_r_invariance": {
            "runs": sigr_check,
            "pre_spread": pre_spread,
            "post_im_spread": post_spread,
        },
    }, indent=2) + "\n")
    print(f"\nSaved -> {out_path} ({time.perf_counter() - t0:.2f} s)")


if __name__ == "__main__":
    main()
