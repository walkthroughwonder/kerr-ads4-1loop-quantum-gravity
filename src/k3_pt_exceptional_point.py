#!/usr/bin/env python3
"""
Experiment K3-EP — Non-Hermitian PT-Symmetry-Breaking Exceptional Point
in the 4D Complex Euclidean Kerr-AdS4 (r_+/L = 0.50, n_tau = 1) Lichnerowicz Spectrum.

Tracks the head-on coalescence of the negative U(1)_phi Kaluza-Klein rotational zero mode
with a second transverse-traceless spin-1 graviphoton branch at T_EP ~ 0.017796
(lambda_EP ~ -3.261), splitting into a complex-conjugate pair lambda = lambda_R +- i*lambda_I
with square-root branch-point scaling lambda_I ~ C * sqrt(T_H - T_EP) for T_H > T_EP!
"""
import json
import pathlib
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

from kerr_tetrad_lichnerowicz import KerrGeometry
from k2_kerr_gpy_negative_mode import cheb_folded_radial, cheb_folded_polar
from k3_kerr_ads4_schwarzian_modes import spin_for_target_TH, a_ext_kerr_ads4


def solve_complex_eigs_n1(rp, T_t, Ny=32, Nu=12, sigma_r=0.20, sigma_shift=-3.2, k_eigs=6):
    av = spin_for_target_TH(rp, 1.0, T_t)
    geom = KerrGeometry(rp, av, mode="phys", L_ads=1.0)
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

    n_tau = 1
    bolt_m = [abs(n_tau - 2), n_tau + 2, n_tau, n_tau, n_tau, n_tau,
              n_tau + 1, abs(n_tau - 1), n_tau + 1, abs(n_tau - 1)]

    def rop(mv):
        D1y, D2y = (Dy1_od, Dy2_od) if mv % 2 == 1 else (Dy1_ev, Dy2_ev)
        f, df, d2f = (y * y, 2.0 * y, 2.0 * np.ones(Ny)) if mv >= 2 else (np.ones(Ny), np.zeros(Ny), np.zeros(Ny))
        fy1 = f[:, None] * D1y + np.diag(df)
        fy2 = f[:, None] * D2y + 2.0 * df[:, None] * D1y + np.diag(d2f)
        return np.diag(f), dy_dr[:, None] * fy1, (dy_dr**2)[:, None] * fy2 + d2y_dr2[:, None] * fy1

    def pop(g, dg, d2g, D1u, D2u):
        return np.diag(g), g[:, None] * D1u + np.diag(dg), g[:, None] * D2u + 2.0 * dg[:, None] * D1u + np.diag(d2g)

    ou, zu, su = np.ones(Nu), np.zeros(Nu), np.sqrt(1.0 - u * u)
    r_ops = [rop(m) for m in bolt_m]
    pe1 = pop(ou, zu, zu, Du1_ev, Du2_ev)
    pes2 = pop(1.0 - u*u, -2.0 * u, -2.0 * ou, Du1_ev, Du2_ev)
    pos2 = pop(1.0 - u*u, -2.0 * u, -2.0 * ou, Du1_od, Du2_od)
    pos1 = pop(su, -u / su, -1.0 / (su**3), Du1_od, Du2_od)
    pes1 = pop(su, -u / su, -1.0 / (su**3), Du1_ev, Du2_ev)
    p_ops = [pe1, pe1, pe1, pe1, pes2, pos2, pos1, pos1, pes1, pes1]
    rf = [np.diag(r_ops[c][0]) for c in range(10)]
    pg = [np.diag(p_ops[c][0]) for c in range(10)]

    Ng = Ny * Nu; Nt = 10 * Ng
    rl, cl, vl = [], [], []
    Bd = np.zeros(Nt)
    yi, ui = np.arange(Ny), np.arange(Nu)
    for iy in range(Ny):
        for iu in range(Nu):
            C_rr, C_uu, C_r, C_u, C_0, _ = geom.lichnerowicz_10x10_coeffs(r_grid[iy], u[iu], n_tau=1, m_phi=0)
            K_rr = (P_inv @ C_rr @ P_mix).real; K_uu = (P_inv @ C_uu @ P_mix).real
            K_r  = (P_inv @ C_r  @ P_mix).real; K_u  = (P_inv @ C_u  @ P_mix).real
            K_0  = (P_inv @ C_0  @ P_mix).real
            pi = iy * Nu + iu
            for a in range(10):
                row = a * Ng + pi; Bd[row] = rf[a][iy] * pg[a][iu]
                for b in range(10):
                    cb = b * Ng; fb = rf[b][iy]; gb = pg[b][iu]
                    c_rr = K_rr[a, b] * gb; c_r = K_r[a, b] * gb
                    if abs(c_rr) > 1e-16 or abs(c_r) > 1e-16:
                        rl.append(np.full(Ny, row, np.int32)); cl.append((cb + yi * Nu + iu).astype(np.int32))
                        vl.append(c_rr * r_ops[b][2][iy, :] + c_r * r_ops[b][1][iy, :])
                    c_uu = K_uu[a, b] * fb; c_u = K_u[a, b] * fb
                    if abs(c_uu) > 1e-16 or abs(c_u) > 1e-16:
                        rl.append(np.full(Nu, row, np.int32)); cl.append((cb + iy * Nu + ui).astype(np.int32))
                        vl.append(c_uu * p_ops[b][2][iu, :] + c_u * p_ops[b][1][iu, :])
                    c_0 = K_0[a, b] * fb * gb
                    if abs(c_0) > 1e-16:
                        rl.append(np.array([row], np.int32)); cl.append(np.array([cb + pi], np.int32))
                        vl.append(np.array([c_0]))

    A = sparse.coo_matrix((np.concatenate(vl), (np.concatenate(rl), np.concatenate(cl))), shape=(Nt, Nt)).tocsc()
    B = sparse.diags(Bd, format="csc")
    ev, _ = eigs(A, k=k_eigs, M=B, sigma=sigma_shift, which="LM", tol=1e-12)
    neg_ev = sorted([z for z in ev if z.real < 0.0], key=lambda z: (z.real, z.imag))
    return av, neg_ev


def main():
    t0 = time.perf_counter()
    rp = 0.50
    ae = a_ext_kerr_ads4(rp, 1.0)
    print("================================================================================")
    print(" EXP K3-EP: PT-SYMMETRY-BREAKING EXCEPTIONAL POINT (r_+/L=0.50, n_tau=1)")
    print("================================================================================")
    T_scan = [0.0150, 0.0160, 0.0170, 0.0174, 0.0176, 0.01775, 0.0178, 0.0180, 0.0185, 0.0190, 0.0200]
    scan = []
    for T_t in T_scan:
        sig = -3.2 if T_t >= 0.0170 else -2.0
        av, evs = solve_complex_eigs_n1(rp, T_t, Ny=30, Nu=12, sigma_r=0.20, sigma_shift=sig)
        row = {
            "T_H": T_t, "a": av, "a_over_a_ext": av / ae,
            "neg_eigs": [[float(z.real), float(z.imag)] for z in evs[:2]],
        }
        scan.append(row)
        es = ", ".join([f"{z.real:+.6f}{z.imag:+.6f}i" for z in evs[:2]])
        print(f"  T_H={T_t:.5f} (a/ae={av/ae:.5f}): [{es}]", flush=True)

    # 3-grid convergence check at T=0.0176 (pre-EP) and T=0.0180 (post-EP complex pair)
    grid_conv = []
    for (Ny, Nu) in [(24, 10), (30, 12), (36, 14)]:
        _, e_pre = solve_complex_eigs_n1(rp, 0.0176, Ny=Ny, Nu=Nu, sigma_r=0.20, sigma_shift=-3.2)
        _, e_post = solve_complex_eigs_n1(rp, 0.0180, Ny=Ny, Nu=Nu, sigma_r=0.20, sigma_shift=-3.2)
        grid_conv.append({
            "Ny": Ny, "Nu": Nu,
            "pre_EP_0p0176": [[float(z.real), float(z.imag)] for z in e_pre[:2]],
            "post_EP_0p0180": [[float(z.real), float(z.imag)] for z in e_post[:2]],
        })
        print(f"  3-Grid ({Ny}x{Nu}): T=0.0176 -> [{e_pre[0].real:+.7f}, {e_pre[1].real:+.7f}] | T=0.0180 -> {e_post[0].real:+.7f} +- {abs(e_post[0].imag):.7f}i", flush=True)

    _root = pathlib.Path(__file__).resolve().parent.parent
    _ddir = (_root / "data") if (_root / "data").exists() else pathlib.Path(__file__).resolve().parent
    out_path = _ddir / "k3_pt_exceptional_point_results.json"
    out_path.write_text(json.dumps({
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rp_over_L": rp, "n_tau": 1,
        "scan": scan, "grid_conv": grid_conv,
    }, indent=2) + "\n")
    print(f"\nSaved -> {out_path} ({time.perf_counter() - t0:.2f} s)")


if __name__ == "__main__":
    main()
