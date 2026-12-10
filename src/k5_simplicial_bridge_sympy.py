#!/usr/bin/env python3
"""
Exp. K5 (Gate G1 — Exact Symbolic & 3D Bolt-Regular Stokes Foundation):
  1. Exact SymPy proof on 2D Poincare AdS2:
       - Orthonormal frame, Levi-Civita spin connection (torsion == 0), Ricci R_{ab} = (-1/L^2) delta_{ab}
       - Exact pure-gauge intertwining O_EH(nabla_(a xi_b)) == nabla_(a (K_gh xi)_b)  (0 == 0)
       - Exact holomorphic zero modes h_{zz}^{(n)} = z^{n-2} (n = 2, 3, 4): tr == 0, div == 0, O_EH == 0
       - Exact coordinate identity (1 - r^2)^4 == (1 + z_rad/2)^{-4} under r^2 = z_rad/(2 + z_rad)
  2. Exact 4D rotating Kerr-AdS4 (r_+/L = 0.50, T_H = 0.001) SO(2) bolt-desingularized
     3D Cartesian tetrad {E_0, E_1, E_2, E_3} regularity check (canceling the 1/y bolt
     singularity in om_tilde) AND exact 3D complex-bilinear Stokes equivalence vs. Paper I's
     strong-form Carter-tetrad lichnerowicz_10x10_coeffs (< 1e-12).
"""
import math
import pathlib
import sys
import numpy as np
import sympy as sp

SRC_DIR = pathlib.Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kerr_tetrad_lichnerowicz import KerrGeometry, SYM_PAIRS
from k3_kerr_ads4_schwarzian_modes import spin_for_target_TH

W10 = np.array([1.0 if a == b else 2.0 for (a, b) in SYM_PAIRS], dtype=np.float64)


def verify_ads2_sympy():
    x, y = sp.symbols("x y", real=True)
    L = sp.Symbol("L", positive=True)
    r2 = x**2 + y**2
    Omega = 2 * L / (1 - r2)
    invOm = (1 - r2) / (2 * L)

    def e_deriv(a, f):
        return invOm * (sp.diff(f, x) if a == 0 else sp.diff(f, y))

    w0_01 = sp.simplify(+sp.diff(Omega, y) / Omega**2)
    w1_01 = sp.simplify(-sp.diff(Omega, x) / Omega**2)

    def omega(c, a, b):
        if a == b:
            return sp.Integer(0)
        val = w0_01 if c == 0 else w1_01
        return val if (a == 0 and b == 1) else -val

    f_test = sp.Function("f")(x, y)
    comm_01 = sp.simplify(e_deriv(0, e_deriv(1, f_test)) - e_deriv(1, e_deriv(0, f_test)))
    torsion_rhs = sum((omega(0, a, 1) - omega(1, a, 0)) * e_deriv(a, f_test) for a in (0, 1))
    assert sp.simplify(torsion_rhs - comm_01) == 0

    V = [sp.Function("V0")(x, y), sp.Function("V1")(x, y)]

    def cov_vec(c, Vvec):
        return [e_deriv(c, Vvec[a]) + sum(omega(c, a, b) * Vvec[b] for b in (0, 1)) for a in (0, 1)]

    def cov2_vec(c, d, Vvec):
        T = [cov_vec(e, Vvec) for e in (0, 1)]
        return [
            e_deriv(c, T[d][a])
            + sum(omega(c, a, b) * T[d][b] for b in (0, 1))
            + sum(omega(c, d, e) * T[e][a] for e in (0, 1))
            for a in (0, 1)
        ]

    comm_V = [sp.simplify(cov2_vec(0, 1, V)[a] - cov2_vec(1, 0, V)[a]) for a in (0, 1)]
    Ric_00 = sp.simplify(comm_V[0].coeff(V[1]))
    assert sp.simplify(Ric_00 - (-1 / L**2)) == 0
    Lambda2 = -1 / L**2

    def Riem(a, b, c, d):
        if a == b or c == d:
            return sp.Integer(0)
        sgn = (1 if (a, b) == (0, 1) else -1) * (1 if (c, d) == (0, 1) else -1)
        return sgn * (-1 / L**2)

    def cov_sym2(c, H):
        res = [[sp.Integer(0)] * 2 for _ in range(2)]
        for a in (0, 1):
            for b in (0, 1):
                val = e_deriv(c, H[a][b])
                for d in (0, 1):
                    val += omega(c, a, d) * H[d][b] + omega(c, b, d) * H[a][d]
                res[a][b] = val
        return res

    def laplacian_sym2(H):
        grad = [cov_sym2(c, H) for c in (0, 1)]
        res = [[sp.Integer(0)] * 2 for _ in range(2)]
        for a in (0, 1):
            for b in (0, 1):
                val = sp.Integer(0)
                for c in (0, 1):
                    val += e_deriv(c, grad[c][a][b])
                    for d in (0, 1):
                        val += (
                            omega(c, c, d) * grad[d][a][b]
                            + omega(c, a, d) * grad[c][d][b]
                            + omega(c, b, d) * grad[c][a][d]
                        )
                res[a][b] = val
        return res

    def laplacian_vec(Vvec):
        return [sum(cov2_vec(c, c, Vvec)[a] for c in (0, 1)) for a in (0, 1)]

    def sym_grad(Vvec):
        gV = [cov_vec(c, Vvec) for c in (0, 1)]
        return [[gV[a][b] + gV[b][a] for b in (0, 1)] for a in (0, 1)]

    xi_test = [x**2 * y + y**3 + sp.Rational(1, 3) * x, x**3 - x * y**2 + sp.Rational(1, 5) * y]
    H_pg = sym_grad(xi_test)
    lap_H = laplacian_sym2(H_pg)
    K_gh_xi = [sp.simplify(-laplacian_vec(xi_test)[a] - Lambda2 * xi_test[a]) for a in (0, 1)]
    rhs_pg = sym_grad(K_gh_xi)
    for a in (0, 1):
        for b in (0, 1):
            riem_t = sum(Riem(a, c, b, d) * H_pg[c][d] for c in (0, 1) for d in (0, 1))
            assert sp.simplify(-lap_H[a][b] - 2 * riem_t - rhs_pg[a][b]) == 0

    for n in (2, 3, 4):
        zn = sp.expand((x + sp.I * y) ** (n - 2))
        P, Q = sp.re(zn), sp.im(zn)
        H_n = [[P / Omega**2, -Q / Omega**2], [-Q / Omega**2, -P / Omega**2]]
        lap_Hn = laplacian_sym2(H_n)
        assert sp.simplify(H_n[0][0] + H_n[1][1]) == 0
        grad_Hn = [cov_sym2(c, H_n) for c in (0, 1)]
        for b in (0, 1):
            assert sp.simplify(grad_Hn[0][0][b] + grad_Hn[1][1][b]) == 0
        for a in (0, 1):
            for b in (0, 1):
                riem_t = sum(Riem(a, c, b, d) * H_n[c][d] for c in (0, 1) for d in (0, 1))
                assert sp.simplify(-lap_Hn[a][b] - 2 * riem_t) == 0

    r_s, z_rad = sp.symbols("r z_rad", positive=True)
    sub_z = sp.simplify(((1 - r_s**2) ** 4).subs(r_s**2, z_rad / (2 + z_rad)))
    assert sp.simplify(sub_z - (1 + z_rad / 2) ** (-4)) == 0
    print("  [PASS] SymPy 2D Poincare AdS2: torsion=0, Ric=-1/L^2, gauge intertwining=0, h_zz^(2,3,4)=0, (1+z/2)^-4 exact")


def verify_3d_bolt_frame_stokes():
    rp, L, T_H, sigma_r = 0.50, 1.0, 0.001, 0.02
    av = spin_for_target_TH(rp, L, T_H)
    geom = KerrGeometry(rp, av, mode="phys", L_ads=L)
    s0 = sigma_r * rp
    dR_R_T = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.complex128)

    def bolt_geom(X, Y, th):
        y2 = X * X + Y * Y
        y = math.sqrt(y2)
        ca, sa = X / y, Y / y
        om_y2 = 1.0 - y2
        r = rp + s0 * y2 / om_y2
        dr_dy = 2.0 * s0 * y / (om_y2**2)
        u = math.cos(th)
        sin_t = math.sin(th)
        _, einv, _, om, _, _, _, _, Riem = geom.full_geom_at_point(r, u)
        R = np.array([[ca, sa, 0, 0], [-sa, ca, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.complex128)
        eX = (einv[1, :] / dr_dy) * ca + (geom.kappa * einv[0, :]) * (-Y)
        eY = (einv[1, :] / dr_dy) * sa + (geom.kappa * einv[0, :]) * (+X)
        et = einv[2, :] / (-sin_t)
        eal = geom.kappa * einv[0, :]
        E_X, E_Y, E_t, E_al = R @ eX, R @ eY, R @ et, R @ eal
        om_rot = np.einsum("cp,pij->cij", R, om)
        om_t = np.einsum("ai,cij,bj->cab", R, om_rot, R) - E_al[:, None, None] * dR_R_T[None, :, :]
        R_t = np.einsum("ai,bj,ck,dl,ijkl->abcd", R, R, R, R, Riem, optimize=True)
        sqrt_g4 = (r * r + geom.a_sq * u * u) / geom.Xi
        J_3d = sqrt_g4 * (2.0 * s0 / (om_y2**2)) * sin_t / geom.kappa
        return E_X, E_Y, E_t, om_t, R_t, J_3d, R

    _, _, _, om_t_1e5, _, _, _ = bolt_geom(1e-5 * math.cos(1.1), 1e-5 * math.sin(1.1), 0.7)
    r_1e5 = rp + s0 * 1e-10 / (1.0 - 1e-10)
    _, _, _, om_old_1e5 = geom.connection_at_point(r_1e5, math.cos(0.7))
    assert np.max(np.abs(om_old_1e5)) > 1e4 and np.max(np.abs(om_t_1e5)) < 5.0

    y1, y2, t1, t2, n_tau = 0.25, 0.75, 0.25, 1.25, 2
    xi_g, wi_g = np.polynomial.legendre.leggauss(16)
    y_pts = 0.5 * (y2 - y1) * xi_g + 0.5 * (y2 + y1)
    wy_pts = 0.5 * (y2 - y1) * wi_g
    t_pts = 0.5 * (t2 - t1) * xi_g + 0.5 * (t2 + t1)
    wt_pts = 0.5 * (t2 - t1) * wi_g
    al_pts = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    wal = 2.0 * math.pi / 16.0

    def bump(s, a, b):
        p = (s - a) * (b - s)
        dp = (b - s) - (s - a)
        return p**3, 3 * p**2 * dp, 6 * p * dp**2 - 6 * p**2

    rng = np.random.RandomState(99)
    cH = rng.randn(10) + 1j * rng.randn(10)
    cHt = rng.randn(10) + 1j * rng.randn(10)
    kH = rng.uniform(0.4, 1.5, size=(10, 2))
    kHt = rng.uniform(0.4, 1.5, size=(10, 2))

    def eval_c(yv, tv, coeff, ks):
        by, dby, d2by = bump(yv, y1, y2)
        bt, dbt, d2bt = bump(tv, t1, t2)
        om_y2 = 1.0 - yv * yv
        dr_dy = 2.0 * s0 * yv / (om_y2**2)
        d2r_dy2 = 2.0 * s0 * (1.0 + 3.0 * yv * yv) / (om_y2**3)
        du_dt, d2u_dt2 = -math.sin(tv), -math.cos(tv)
        H = np.zeros(10, dtype=np.complex128)
        Hy = np.zeros_like(H); Hth = np.zeros_like(H)
        Hr = np.zeros_like(H); Hu = np.zeros_like(H)
        Hrr = np.zeros_like(H); Huu = np.zeros_like(H)
        for I in range(10):
            ky, kt = ks[I]
            gy = by * (1 + ky * yv); dgy = dby * (1 + ky * yv) + by * ky; d2gy = d2by * (1 + ky * yv) + 2 * dby * ky
            gt = bt * (1 + kt * tv); dgt = dbt * (1 + kt * tv) + bt * kt; d2gt = d2bt * (1 + kt * tv) + 2 * dbt * kt
            H[I] = coeff[I] * gy * gt
            Hy[I] = coeff[I] * dgy * gt
            Hth[I] = coeff[I] * gy * dgt
            Hr[I] = Hy[I] / dr_dy
            Hrr[I] = (coeff[I] * d2gy * gt - Hr[I] * d2r_dy2) / (dr_dy**2)
            Hu[I] = Hth[I] / du_dt
            Huu[I] = (coeff[I] * gy * d2gt - Hu[I] * d2u_dt2) / (du_dt**2)
        return H, Hy, Hth, Hr, Hu, Hrr, Huu

    def to4(H10):
        M = np.zeros((4, 4), dtype=np.complex128)
        for I, (a, b) in enumerate(SYM_PAIRS):
            M[a, b] = M[b, a] = H10[I]
        return M

    strong_int, weak_int = 0.0j, 0.0j
    for iy, yv in enumerate(y_pts):
        om_y2 = 1.0 - yv * yv
        rv = rp + s0 * yv * yv / om_y2
        dr_dy = 2.0 * s0 * yv / (om_y2**2)
        for it, tv in enumerate(t_pts):
            uv = math.cos(tv)
            H, Hy, Hth, Hr, Hu, Hrr, Huu = eval_c(yv, tv, cH, kH)
            Ht, Hty, Htth, _, _, _, _ = eval_c(yv, tv, cHt, kHt)
            C_rr, C_uu, C_r, C_u, C_0, _ = geom.lichnerowicz_10x10_coeffs(rv, uv, n_tau=n_tau, m_phi=0)
            OH = C_rr @ Hrr + C_uu @ Huu + C_r @ Hr + C_u @ Hu + C_0 @ H
            sqrt_g4 = (rv * rv + geom.a_sq * uv * uv) / geom.Xi
            strong_int += wy_pts[iy] * wt_pts[it] * sqrt_g4 * dr_dy * math.sin(tv) * (2.0 * math.pi / geom.kappa) * np.sum(W10 * Ht * OH)
            Hm, Hym, Hthm = to4(H), to4(Hy), to4(Hth)
            Htm, Htym, Htthm = to4(Ht), to4(Hty), to4(Htth)
            for al in al_pts:
                ca, sa = math.cos(al), math.sin(al)
                E_X, E_Y, E_t, om_t, R_t, J_3d, R = bolt_geom(yv * ca, yv * sa, tv)
                dR = np.array([[-sa, ca, 0, 0], [-ca, -sa, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.complex128)
                ep = complex(math.cos(n_tau * al), math.sin(n_tau * al))
                em = ep.conjugate()
                Hb = ep * (R @ Hm @ R.T); Hb_y = ep * (R @ Hym @ R.T); Hb_th = ep * (R @ Hthm @ R.T)
                Hb_al = ep * (1j * n_tau * (R @ Hm @ R.T) + dR @ Hm @ R.T + R @ Hm @ dR.T)
                Hb_X = ca * Hb_y - (sa / yv) * Hb_al; Hb_Y = sa * Hb_y + (ca / yv) * Hb_al
                Tb = em * (R @ Htm @ R.T); Tb_y = em * (R @ Htym @ R.T); Tb_th = em * (R @ Htthm @ R.T)
                Tb_al = em * (-1j * n_tau * (R @ Htm @ R.T) + dR @ Htm @ R.T + R @ Htm @ dR.T)
                Tb_X = ca * Tb_y - (sa / yv) * Tb_al; Tb_Y = sa * Tb_y + (ca / yv) * Tb_al
                acc = -2.0 * np.einsum("acbd,ab,cd->", R_t, Tb, Hb)
                for c in range(4):
                    DH = E_X[c] * Hb_X + E_Y[c] * Hb_Y + E_t[c] * Hb_th + om_t[c] @ Hb + Hb @ om_t[c].T
                    DT = E_X[c] * Tb_X + E_Y[c] * Tb_Y + E_t[c] * Tb_th + om_t[c] @ Tb + Tb @ om_t[c].T
                    acc += np.sum(DT * DH)
                weak_int += (wy_pts[iy] * wt_pts[it] * wal * yv * J_3d) * acc

    rel_err = float(abs(weak_int - strong_int) / abs(strong_int))
    assert rel_err < 1e-12, f"3D Stokes mismatch too large: {rel_err}"
    print(f"  [PASS] 4D Kerr-AdS4 3D bolt-regular frame: |om_old(1e-5)|={np.max(np.abs(om_old_1e5)):.1e} -> |om_tilde|={np.max(np.abs(om_t_1e5)):.4f}; 3D Stokes err = {rel_err:.3e}")


def main():
    print("================================================================================")
    print(" EXP K5 (GATE G1): EXACT SYMPY AdS2 & 3D BOLT-REGULAR KERR-AdS4 STOKES AUDIT")
    print("================================================================================")
    verify_ads2_sympy()
    verify_3d_bolt_frame_stokes()
    print("ALL K5 GATE G1 SYMBOLIC & STOKES IDENTITIES VERIFIED!")


if __name__ == "__main__":
    main()
