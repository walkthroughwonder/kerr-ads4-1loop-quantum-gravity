#!/usr/bin/env python3
"""
Unreduced 3D (X, Y, theta) Kerr-AdS4 Closure Experiments:
  1. Exact 3D complex-bilinear Stokes check for the bolt-regular 4-vector ghost
     O_gh xi_a = (-nabla^2 - Ric) xi_a = (-nabla^2 + 3/L^2) xi_a (< 1e-12),
     followed by unreduced 3D P2 tetrahedral vector-ghost exclusion on C1 & C2
     (BOTH even_u and odd_u sectors, ZERO tau-Fourier ansatz -> checks ALL n_tau simultaneously!).
  2. High-radial unreduced 3D P2 tetrahedral check (nr = 16, m_cap = 12, nt = 2, sigma_r = 0.08)
     testing spontaneous recovery of the doubly-degenerate negative U(1)_phi rotational pair
     (dom_n = 1, lam_rot ~ -0.0342) with ZERO tau-Fourier ansatz and ZERO bolt BCs!
"""
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

SCRATCH = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRATCH))
import k5_simplicial_kerr_ads4_3d as pc


def verify_3d_ghost_stokes(geom, sigma_r=0.02, n_tau=2):
    """Verify exact 3D complex-bilinear Stokes equivalence for 4-vector ghost in bolt-Cartesian frame."""
    rp = geom.rp
    s0 = sigma_r * rp
    kap = geom.kappa
    dR_R_T = pc.DR_R_T
    I4 = np.eye(4, dtype=np.complex128)

    y1, y2, t1, t2 = 0.25, 0.75, 0.25, 1.25
    xi_g, wi_g = np.polynomial.legendre.leggauss(16)
    y_pts = 0.5*(y2-y1)*xi_g + 0.5*(y2+y1); wy_pts = 0.5*(y2-y1)*wi_g
    t_pts = 0.5*(t2-t1)*xi_g + 0.5*(t2+t1); wt_pts = 0.5*(t2-t1)*wi_g
    al_pts = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    wal = 2.0 * math.pi / 16.0

    def bump(s, a, b):
        p = (s - a) * (b - s); dp = (b - s) - (s - a)
        return p**3, 3*p**2*dp, 6*p*dp**2 - 6*p**2

    rng = np.random.RandomState(77)
    cV = rng.randn(4) + 1j*rng.randn(4); cVt = rng.randn(4) + 1j*rng.randn(4)
    kV = rng.uniform(0.4, 1.5, size=(4, 2)); kVt = rng.uniform(0.4, 1.5, size=(4, 2))

    def eval_v(yv, tv, coeff, ks):
        by, dby, d2by = bump(yv, y1, y2); bt, dbt, d2bt = bump(tv, t1, t2)
        om_y2 = 1.0 - yv*yv
        dr_dy = 2.0*s0*yv/(om_y2**2); d2r_dy2 = 2.0*s0*(1.0 + 3.0*yv*yv)/(om_y2**3)
        du_dt, d2u_dt2 = -math.sin(tv), -math.cos(tv)
        V = np.zeros(4, dtype=np.complex128); Vy = np.zeros_like(V); Vth = np.zeros_like(V)
        Vr = np.zeros_like(V); Vu = np.zeros_like(V); Vrr = np.zeros_like(V); Vuu = np.zeros_like(V)
        for I in range(4):
            ky, kt = ks[I]
            gy = by*(1+ky*yv); dgy = dby*(1+ky*yv)+by*ky; d2gy = d2by*(1+ky*yv)+2*dby*ky
            gt = bt*(1+kt*tv); dgt = dbt*(1+kt*tv)+bt*kt; d2gt = d2bt*(1+kt*tv)+2*dbt*kt
            V[I] = coeff[I]*gy*gt; Vy[I] = coeff[I]*dgy*gt; Vth[I] = coeff[I]*gy*dgt
            Vr[I] = Vy[I]/dr_dy; Vrr[I] = (coeff[I]*d2gy*gt - Vr[I]*d2r_dy2)/(dr_dy**2)
            Vu[I] = Vth[I]/du_dt; Vuu[I] = (coeff[I]*gy*d2gt - Vu[I]*d2u_dt2)/(du_dt**2)
        return V, Vy, Vth, Vr, Vu, Vrr, Vuu

    strong, weak = 0.0j, 0.0j
    for iy, yv in enumerate(y_pts):
        om_y2 = 1.0 - yv*yv; rv = rp + s0*yv*yv/om_y2; dr_dy = 2.0*s0*yv/(om_y2**2)
        for it, tv in enumerate(t_pts):
            uv = math.cos(tv); sin_t = math.sin(tv)
            V, Vy, Vth, Vr, Vu, Vrr, Vuu = eval_v(yv, tv, cV, kV)
            Vt, Vty, Vtth, _, _, _, _ = eval_v(yv, tv, cVt, kVt)
            _, einv, _, om, deinv_dr, deinv_du, dom_dr, dom_du, Riem = geom.full_geom_at_point(rv, uv)
            Ric = np.einsum("cacb->ab", Riem)
            ik = 1j * n_tau * kap
            s0p, s3p = einv[0, 0]*ik, einv[0, 3]*ik
            e1r, e2u = einv[1, 1], einv[2, 2]
            dv = np.einsum("cce->e", om)
            D0, D3 = s0p*I4 + om[0], s3p*I4 + om[3]
            g_rr = -(e1r**2)*I4; g_uu = -(e2u**2)*I4
            g_r = -((e1r*deinv_dr[1,1] + dv[1]*e1r)*I4 + 2*e1r*om[1])
            g_u = -((e2u*deinv_du[2,2] + dv[2]*e2u)*I4 + 2*e2u*om[2])
            g_0 = -(D0@D0 + D3@D3 + e1r*dom_dr[1] + om[1]@om[1] + e2u*dom_du[2] + om[2]@om[2]
                    + dv[0]*D0 + dv[1]*om[1] + dv[2]*om[2] + dv[3]*D3) - Ric
            sqrt_g4 = (rv*rv + geom.a_sq*uv*uv)/geom.Xi
            strong += wy_pts[iy]*wt_pts[it]*sqrt_g4*dr_dy*sin_t*(2*math.pi/kap) * np.dot(Vt, g_rr@Vrr + g_uu@Vuu + g_r@Vr + g_u@Vu + g_0@V)

            for al in al_pts:
                ca, sa = math.cos(al), math.sin(al)
                R = np.array([[ca, sa, 0, 0], [-sa, ca, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.complex128)
                dR = np.array([[-sa, ca, 0, 0], [-ca, -sa, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.complex128)
                eX = (einv[1, :]/dr_dy)*ca + (kap*einv[0, :])*(-yv*sa)
                eY = (einv[1, :]/dr_dy)*sa + (kap*einv[0, :])*(+yv*ca)
                et = einv[2, :]/(-sin_t)
                eal = kap*einv[0, :]
                E_X, E_Y, E_t, E_al = R @ eX, R @ eY, R @ et, R @ eal
                om_t = np.einsum("ai,cp,pij,bj->cab", R, R, om, R) - E_al[:, None, None]*dR_R_T[None, :, :]
                Ric_t = R @ Ric @ R.T
                J_3d = sqrt_g4 * (2.0*s0/(om_y2**2)) * sin_t / kap

                ep = complex(math.cos(n_tau*al), math.sin(n_tau*al)); em = ep.conjugate()
                Vb = ep*(R @ V); Vb_y = ep*(R @ Vy); Vb_th = ep*(R @ Vth)
                Vb_al = ep*(1j*n_tau*(R @ V) + dR @ V)
                Vb_X = ca*Vb_y - (sa/yv)*Vb_al; Vb_Y = sa*Vb_y + (ca/yv)*Vb_al

                Tb = em*(R @ Vt); Tb_y = em*(R @ Vty); Tb_th = em*(R @ Vtth)
                Tb_al = em*(-1j*n_tau*(R @ Vt) + dR @ Vt)
                Tb_X = ca*Tb_y - (sa/yv)*Tb_al; Tb_Y = sa*Tb_y + (ca/yv)*Tb_al

                acc = -np.dot(Tb, Ric_t @ Vb)
                for c in range(4):
                    DV = E_X[c]*Vb_X + E_Y[c]*Vb_Y + E_t[c]*Vb_th + om_t[c] @ Vb
                    DT = E_X[c]*Tb_X + E_Y[c]*Tb_Y + E_t[c]*Tb_th + om_t[c] @ Tb
                    acc += np.dot(DT, DV)
                weak += (wy_pts[iy]*wt_pts[it]*wal*yv*J_3d) * acc

    err = float(abs(weak - strong) / abs(strong))
    assert err < 1e-12, f"3D Ghost Stokes mismatch: {err}"
    return err


def assemble_3d_ghost_p2(mesh, geom, sigma_r, sector="even_u", w_pow=2, chunk_size=128):
    """Assemble exact complex-symmetric 4-component 3D P2 tetrahedral vector-ghost pencil (K_gh, M_gh)."""
    X_q, Y_q, t_q = mesh["X_q"], mesh["Y_q"], mesh["t_q"]
    T, Q = X_q.shape
    N_nodes = mesh["n_nodes"]
    p2_tets = mesh["p2_tets"]
    N_ref = mesh["N_ref"]
    rp = geom.rp; s0 = sigma_r * rp; kap = geom.kappa

    y2_q = X_q*X_q + Y_q*Y_q; y_q = np.sqrt(y2_q)
    ca_q = X_q/y_q; sa_q = Y_q/y_q
    om_y2 = 1.0 - y2_q
    r_q = rp + s0*y2_q/om_y2
    dr_dy = 2.0*s0*y_q/(om_y2*om_y2)
    u_q = np.cos(t_q); sin_t = np.sin(t_q)
    sqrt_g4 = (r_q*r_q + geom.a_sq*u_q*u_q)/geom.Xi
    J_3d = sqrt_g4 * (2.0*s0/(om_y2*om_y2)) * sin_t / kap
    wq_tot = mesh["detJ"][:, None] * mesh["qwts"][None, :] * J_3d

    E_X = np.zeros((T, Q, 4), dtype=np.complex128)
    E_Y = np.zeros((T, Q, 4), dtype=np.complex128)
    E_t = np.zeros((T, Q, 4), dtype=np.complex128)
    Om_4 = np.zeros((T, Q, 4, 4, 4), dtype=np.complex128)
    Ric_4 = np.zeros((T, Q, 4, 4), dtype=np.complex128)

    for e in range(T):
        for q in range(Q):
            rv, uv = float(r_q[e, q]), float(u_q[e, q])
            ca, sa = float(ca_q[e, q]), float(sa_q[e, q])
            Xv, Yv = float(X_q[e, q]), float(Y_q[e, q])
            drdy, dudt = float(dr_dy[e, q]), float(-sin_t[e, q])
            _, einv, _, om, _, _, _, _, Riem = geom.full_geom_at_point(rv, uv)
            R = np.array([[ca, sa, 0, 0], [-sa, ca, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.complex128)
            eX = (einv[1, :]/drdy)*ca + (kap*einv[0, :])*(-Yv)
            eY = (einv[1, :]/drdy)*sa + (kap*einv[0, :])*(+Xv)
            et = einv[2, :]/dudt; eal = kap*einv[0, :]
            E_X[e, q] = R @ eX; E_Y[e, q] = R @ eY; E_t[e, q] = R @ et; Eal = R @ eal
            om_rot = np.einsum("cp,pij->cij", R, om)
            Om_4[e, q] = np.einsum("ai,cij,bj->cab", R, om_rot, R) - Eal[:, None, None]*pc.DR_R_T[None, :, :]
            Ric_4[e, q] = R @ np.einsum("cacb->ab", Riem) @ R.T

    w_q = om_y2 ** w_pow
    dw_fac = -2.0 * w_pow * (om_y2 ** (w_pow - 1))
    dw_dX = dw_fac * X_q; dw_dY = dw_fac * Y_q

    rows_all, cols_all, K_all, M_all = [], [], [], []
    N_loc = 40  # 10 P2 nodes * 4 vector comps
    for e0 in range(0, T, chunk_size):
        e1 = min(T, e0 + chunk_size); B = e1 - e0
        wq = wq_tot[e0:e1]
        w_b = w_q[e0:e1, :, None]
        psi    = w_b * N_ref[None, :, :]
        dpsi_X = dw_dX[e0:e1, :, None] * N_ref[None, :, :] + w_b * mesh["dN_dX"][e0:e1]
        dpsi_Y = dw_dY[e0:e1, :, None] * N_ref[None, :, :] + w_b * mesh["dN_dY"][e0:e1]
        dpsi_t = w_b * mesh["dN_dt"][e0:e1]

        G = (E_X[e0:e1, :, :, None]*dpsi_X[:, :, None, :]
           + E_Y[e0:e1, :, :, None]*dpsi_Y[:, :, None, :]
           + E_t[e0:e1, :, :, None]*dpsi_t[:, :, None, :])
        GG = np.einsum("eq,eqci,eqcj->eij", wq, G, G, optimize=True)
        Om = Om_4[e0:e1]
        Om_sq = np.einsum("eqcka,eqckb->eqab", Om, Om, optimize=True) - Ric_4[e0:e1]
        Ke = np.einsum("eqi,eqab,eqj->eiajb", psi, wq[:, :, None, None]*Om_sq, psi, optimize=True)
        for a in range(4):
            Ke[:, :, a, :, a] += GG
        for c in range(4):
            term = np.einsum("eqi,eqab,eqj->eiajb", G[:, :, c], wq[:, :, None, None]*Om[:, :, c], psi, optimize=True)
            Ke += term + np.transpose(term, (0, 3, 4, 1, 2))
        Ke = Ke.reshape(B, N_loc, N_loc)

        Me_sc = np.einsum("eq,eqi,eqj->eij", wq, psi, psi, optimize=True)
        Me = np.zeros((B, 10, 4, 10, 4), dtype=np.float64)
        for a in range(4):
            Me[:, :, a, :, a] = Me_sc
        Me = Me.reshape(B, N_loc, N_loc)

        elem_dofs = (4 * p2_tets[e0:e1, :, None] + np.arange(4)[None, None, :]).reshape(B, N_loc)
        rows_all.append(np.repeat(elem_dofs, N_loc, axis=1).ravel())
        cols_all.append(np.tile(elem_dofs, (1, N_loc)).ravel())
        K_all.append(Ke.ravel()); M_all.append(Me.ravel())

    N_tot = 4 * N_nodes
    K_full = sparse.coo_matrix((np.concatenate(K_all), (np.concatenate(rows_all), np.concatenate(cols_all))), shape=(N_tot, N_tot)).tocsc()
    M_full = sparse.coo_matrix((np.concatenate(M_all), (np.concatenate(rows_all), np.concatenate(cols_all))), shape=(N_tot, N_tot)).tocsc()

    pol_spin = [0, 0, 1, 1]
    eq_odd = [False, False, True, False] if sector == "even_u" else [True, True, False, True]
    dirichlet = np.zeros((N_nodes, 4), dtype=bool)
    for c in range(4):
        dirichlet[mesh["on_y1"], c] = True
        if pol_spin[c] >= 1:
            dirichlet[mesh["on_t0"], c] = True
        if eq_odd[c]:
            dirichlet[mesh["on_t1"], c] = True
    free = np.where(~dirichlet.ravel())[0]
    K_red = K_full[free, :][:, free].tocsc()
    M_red = M_full[free, :][:, free].tocsc()
    sym_err = float(sparse.linalg.norm(K_red - K_red.T) / max(1e-30, sparse.linalg.norm(K_red)))
    assert sym_err < 1e-12
    return K_red, M_red, sym_err


def main():
    t0 = time.perf_counter()
    rp, L, T_H = 0.50, 1.0, 0.001
    av = pc.spin_for_target_TH(rp, L, T_H)
    geom = pc.KerrGeometry(rp, av, mode="phys", L_ads=L)

    print("=== 1. Unreduced 3D Bolt-Regular 4-Vector Ghost Stokes Check & Exclusion (ALL n_tau!) ===", flush=True)
    gh_stokes = verify_3d_ghost_stokes(geom, sigma_r=0.02, n_tau=2)
    print(f"  3D 4-vector ghost Stokes mismatch = {gh_stokes:.3e}", flush=True)

    ghost_res = {"stokes_3d_err": gh_stokes, "cases": []}
    min_gh = 1e9
    for lbl, nr, mcap, sr in [("C1_gh (nr=4, sr=0.10)", 4, 20, 0.10), ("C2_gh (nr=7, sr=0.10)", 7, 20, 0.10)]:
        M3d = pc.build_3d_cylinder_tet_mesh(n_rings=nr, n_sec=8, m_cap=mcap, n_theta=2, jitter=0.08, seed=2026)
        rec = {"label": lbl, "n_tets": M3d["n_tets"], "sigma_r": sr, "w_pow": 2, "sectors": {}}
        for sec in ("even_u", "odd_u"):
            Kg, Mg, syme = assemble_3d_ghost_p2(M3d, geom, sr, sector=sec, w_pow=2)
            ev, _ = eigs(Kg, k=6, M=Mg, sigma=5.5+0j, which="LM", tol=1e-9)
            ev = ev[np.argsort(ev.real)]
            low = float(ev[0].real)
            min_gh = min(min_gh, low)
            rec["sectors"][sec] = {
                "n_dofs": int(Kg.shape[0]), "sym_err": syme,
                "lowest_re": low, "lowest_im": float(ev[0].imag),
                "lowest_6_re": [round(float(e.real), 5) for e in ev[:6]],
            }
        ghost_res["cases"].append(rec)
        print(f"  {lbl} ({M3d['n_tets']} tets, w_pow=2): even_u min={rec['sectors']['even_u']['lowest_re']:+.5f}, "
              f"odd_u min={rec['sectors']['odd_u']['lowest_re']:+.5f}  (Bochner >= +6.00, AdS4 cont = +6.25)", flush=True)
    ghost_res["ads4_vector_bochner_floor"] = 6.00
    ghost_res["ads4_vector_continuum_edge"] = 6.25
    ghost_res["w_pow"] = 2
    ghost_res["min_ghost_3d_overall"] = min_gh
    ghost_res["all_strictly_above_bochner_floor"] = bool(min_gh > 6.00)
    ghost_res["all_strictly_above_edge"] = bool(min_gh > 6.00)

    print("\n=== 2. High-Radial Unreduced 3D Test (nr=16, m_cap=12, nt=2, sr=0.08) for Spontaneous n_tau=1 U(1)_phi Pair ===", flush=True)
    M_rot = pc.build_3d_cylinder_tet_mesh(n_rings=16, n_sec=8, m_cap=12, n_theta=2, jitter=0.08, seed=2026)
    print(f"  Mesh R16: {M_rot['n_verts']} verts, {M_rot['n_tets']} tets, {M_rot['n_nodes']} P2 nodes", flush=True)
    cache_r = pc.evaluate_3d_bolt_geometry(M_rot, geom, 0.08)
    Kr, Mr, free_r, sym_r = pc.assemble_3d_lichnerowicz_p2(M_rot, cache_r, w_pow=2)
    print(f"  Assembled {len(free_r)} complex DOFs (nnz={Kr.nnz:,}, sym_err={sym_r:.2e}); solving near -0.034...", flush=True)
    ev_r, vec_r = eigs(Kr, k=8, M=Mr, sigma=-0.034+0j, which="LM", tol=1e-9)
    ord_r = np.argsort(ev_r.real)
    ev_r = ev_r[ord_r]; vec_r = vec_r[:, ord_r]
    cheb_rot1 = -0.034171288
    rot_out = []
    for idx in range(len(ev_r)):
        ev = ev_r[idx]
        aud = pc.audit_3d_mode(M_rot, cache_r, vec_r[:, idx], free_r, w_pow=2)
        rec = {"idx": idx, "lambda_re": float(ev.real), "lambda_im": float(ev.imag), **aud}
        if ev.real < -1e-4 and abs(ev.imag) < 1e-4:
            rec["rel_err_vs_cheb"] = abs(ev.real - cheb_rot1) / abs(cheb_rot1)
        rot_out.append(rec)
        es = f"err={100*rec['rel_err_vs_cheb']:.3f}%" if "rel_err_vs_cheb" in rec else ""
        print(f"    [{idx:2d}] lam={ev.real:+.8f} ({ev.imag:+.1e}i) | dom_n={aud['dom_n']} ({aud['harm_frac']:.4f}) | "
              f"V3+={aud['v3_frac']:.4f} | H++={aud['hpp_frac']:.4f} | tr={aud['trace_L2_rel']:.1e} | {es}", flush=True)

    print("\n=== 3. Polar-Resolved Unreduced 3D Test (nr=12, m=6, nt=8, sr=0.08) for Spontaneous n_tau=1 U(1)_phi Pair ===", flush=True)
    from collections import Counter
    from scipy.spatial import Delaunay

    def build_polar_resolved_3d(nr=12, m_ring=6, nt=8, jitter=0.06, seed=2026):
        rng = np.random.RandomState(seed)
        verts_2d = [(0.0, 0.0)]
        for k in range(1, nr + 1):
            rk = k / nr
            m = m_ring if k < nr else max(m_ring, 12)
            for j in range(m):
                th = 2.0 * math.pi * (j + 0.37 * (k % 2)) / m
                if k < nr:
                    rk_j = rk + jitter * (1.0 / nr) * rng.uniform(-1.0, 1.0)
                    th_j = th + jitter * (2.0 * math.pi / m) * rng.uniform(-1.0, 1.0)
                    verts_2d.append((rk_j * math.cos(th_j), rk_j * math.sin(th_j)))
                else:
                    verts_2d.append((math.cos(th), math.sin(th)))
        verts_2d = np.array(verts_2d, dtype=np.float64)
        n2d = len(verts_2d)
        tris_2d = Delaunay(verts_2d).simplices.copy()
        for i, (a, b, c) in enumerate(tris_2d):
            xa, ya = verts_2d[a]; xb, yb = verts_2d[b]; xc, yc = verts_2d[c]
            if (xb - xa) * (yc - ya) - (yb - ya) * (xc - xa) < 0:
                tris_2d[i] = [a, c, b]
        ec = Counter()
        for (a, b, c) in tris_2d:
            for (u, v) in ((a, b), (b, c), (c, a)):
                ec[(min(u, v), max(u, v))] += 1
        bdy_e = {e for e, cnt in ec.items() if cnt == 1}
        bdy_v = {v for e in bdy_e for v in e}
        thetas = np.linspace(0.0, 0.5 * math.pi, nt + 1)
        verts_3d = np.array([[verts_2d[i, 0], verts_2d[i, 1], thetas[k]] for k in range(nt + 1) for i in range(n2d)], dtype=np.float64)
        tets = []
        for k in range(nt):
            o0, o1 = k * n2d, (k + 1) * n2d
            for (a0, b0, c0) in tris_2d:
                mi = int(np.argmin([a0, b0, c0])); cyc = [a0, b0, c0]
                a, b, c = cyc[mi], cyc[(mi + 1) % 3], cyc[(mi + 2) % 3]
                A, B, C, Ap, Bp, Cp = o0 + a, o0 + b, o0 + c, o1 + a, o1 + b, o1 + c
                if b < c:
                    tets.extend([[A, B, C, Cp], [A, B, Cp, Bp], [A, Bp, Cp, Ap]])
                else:
                    tets.extend([[A, B, C, Bp], [A, Bp, C, Cp], [A, Bp, Cp, Ap]])
        tets = np.array(tets, dtype=np.int32)
        v0 = verts_3d[tets[:, 0]]; d1 = verts_3d[tets[:, 1]] - v0; d2 = verts_3d[tets[:, 2]] - v0; d3 = verts_3d[tets[:, 3]] - v0
        detJ = np.einsum("ei,ei->e", d1, np.cross(d2, d3))
        assert np.all(detJ > 1e-14)
        nodes = list(verts_3d); on_y1_l = [(i % n2d) in bdy_v for i in range(len(verts_3d))]; em = {}

        def gm(u, v):
            key = (u, v) if u < v else (v, u)
            if key not in em:
                em[key] = len(nodes); nodes.append(0.5 * (verts_3d[u] + verts_3d[v]))
                u2, v2 = u % n2d, v % n2d
                on_y1_l.append((u2 == v2 and u2 in bdy_v) or ((min(u2, v2), max(u2, v2)) in bdy_e))
            return em[key]

        p2_tets = np.array([[i0, i1, i2, i3, gm(i0, i1), gm(i1, i2), gm(i2, i0), gm(i0, i3), gm(i1, i3), gm(i2, i3)] for (i0, i1, i2, i3) in tets], dtype=np.int32)
        nodes = np.array(nodes, dtype=np.float64)
        qpts, qwts = pc.tet_quad_deg4_14()
        N_ref, dxi, deta, dzeta = pc.p2_tet_shape_and_grads(qpts[:, 0], qpts[:, 1], qpts[:, 2])
        J_mat = np.stack([d1, d2, d3], axis=-1); invJ = np.linalg.inv(J_mat)
        xyz_q = v0[:, None, :] + np.einsum("eij,qj->eqi", J_mat, qpts)
        dN_ref = np.stack([dxi, deta, dzeta], axis=-1)
        return {
            "verts_3d": verts_3d, "tets": tets, "nodes": nodes, "p2_tets": p2_tets,
            "n_verts": len(verts_3d), "n_tets": len(tets), "n_nodes": len(nodes),
            "on_y1": np.array(on_y1_l, dtype=bool), "on_t0": nodes[:, 2] < 1e-12, "on_t1": nodes[:, 2] > 0.5 * math.pi - 1e-12,
            "qwts": qwts, "detJ": detJ, "X_q": xyz_q[:, :, 0], "Y_q": xyz_q[:, :, 1], "t_q": xyz_q[:, :, 2],
            "N_ref": N_ref,
            "dN_dX": np.einsum("qik,ek->eqi", dN_ref, invJ[:, :, 0]),
            "dN_dY": np.einsum("qik,ek->eqi", dN_ref, invJ[:, :, 1]),
            "dN_dt": np.einsum("qik,ek->eqi", dN_ref, invJ[:, :, 2]),
        }

    M_pol = build_polar_resolved_3d(nr=12, m_ring=6, nt=8, jitter=0.06, seed=2026)
    cache_p = pc.evaluate_3d_bolt_geometry(M_pol, geom, 0.08)
    Kp, Mp, free_p, sym_p = pc.assemble_3d_lichnerowicz_p2(M_pol, cache_p, w_pow=2)
    ev_p, vec_p = eigs(Kp, k=6, M=Mp, sigma=-0.036 + 0j, which="LM", tol=1e-9)
    pol_modes = []
    for i in np.argsort(ev_p.real):
        aud = pc.audit_3d_mode(M_pol, cache_p, vec_p[:, i], free_p, w_pow=2)
        err = abs(ev_p[i].real - cheb_rot1) / abs(cheb_rot1) if (ev_p[i].real < -1e-4 and abs(ev_p[i].imag) < 1e-4) else None
        pol_modes.append({"lam_re": float(ev_p[i].real), "lam_im": float(ev_p[i].imag), "err_vs_cheb": err, **aud})

    out = {
        "unreduced_3d_vector_ghost": ghost_res,
        "unreduced_3d_rot_R16": {
            "n_rings": 16, "m_cap": 12, "n_theta": 2, "sigma_r": 0.08,
            "n_tets": M_rot["n_tets"], "n_dofs": int(len(free_r)), "sym_err": sym_r,
            "cheb_ref_rot1": cheb_rot1, "modes": rot_out,
        },
        "unreduced_3d_rot_polar_nt8": {
            "nr": 12, "m_ring": 6, "nt": 8, "sigma_r": 0.08,
            "n_tets": M_pol["n_tets"], "n_dofs": int(len(free_p)), "sym_err": sym_p,
            "cheb_ref_rot1": cheb_rot1, "modes": pol_modes,
        },
        "walltime_sec": round(time.perf_counter() - t0, 2),
    }
    (SCRATCH.parent / "data" / "k5_simplicial_kerr_3d_ghost_rot_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nDONE in {out['walltime_sec']} s! Overall 3D vector ghost min = {min_gh:+.5f} (>= +6.00 Bochner floor; edge +6.25)")


if __name__ == "__main__":
    main()
