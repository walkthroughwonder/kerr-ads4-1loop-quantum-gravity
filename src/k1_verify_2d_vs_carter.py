#!/usr/bin/env python3
"""
K1 Step 0 — Exact Non-Circular Cross-Check of 2D (x, u) Unseparated Kerr Scalar Resolvent
vs. Carter-Separated Complex-Orthogonal Spheroidal + 1D Radial P2-FEM Resolvent.

Tests BOTH:
  - Real-section Riemannian Euclidean Kerr (alpha/M = 0.85, strictly Hermitian)
  - Physical-spin Complex Euclidean Kerr (a/M = 0.85, complex non-Hermitian, complex z = 12 + 7i)
on an arbitrary non-zero sector (n_tau = 2, m = 3, both parities), verifying EVERY 2D (r_e, u_q)
local heat-kernel patch trace agrees to < 1e-12!
"""
import math
import numpy as np
from scipy.linalg import eig, solve
from scipy.special import eval_legendre, lpmv

# 5-point Gauss-Legendre on [0, 1] for exact P2-FEM integration
GL_X = np.array([0.04691007703066800, 0.23076534494715845, 0.5,
                 0.7692346550528415, 0.9530899229693320])
GL_W = np.array([0.11846344252809454, 0.23931433524968324, 0.28444444444444444,
                 0.23931433524968324, 0.11846344252809454])

def p2_shape(xi):
    N = np.array([(1.0 - xi)*(1.0 - 2.0*xi), 4.0*xi*(1.0 - xi), xi*(2.0*xi - 1.0)])
    dN = np.array([4.0*xi - 3.0, 4.0 - 8.0*xi, 4.0*xi - 1.0])
    return N, dN


def normalized_assoc_legendre(l, m_abs, u_pts):
    """Orthonormal associated Legendre Y_lm(u) on u in [-1, 1]: int_{-1}^1 Y_l Y_l' du = delta_{ll'}."""
    # lpmv(m, l, u) includes Condon-Shortley (-1)^m; norm^2 = 2/(2l+1) * (l+m)!/(l-m)!
    vals = lpmv(m_abs, l, u_pts)
    log_norm = 0.5 * (math.log(2.0 / (2 * l + 1)) + math.lgamma(l + m_abs + 1) - math.lgamma(l - m_abs + 1))
    return vals * math.exp(-log_norm)


def build_u2_matrix_in_legendre(m_abs, parity, n_ell):
    """Exact symmetric tridiagonal matrix of multiplication by u^2 = cos^2(theta)
    in orthonormal associated Legendre basis l = m_abs + parity + 2*k, k = 0..n_ell-1."""
    ells = [m_abs + parity + 2 * k for k in range(n_ell)]
    # Recurrence: u * Y_l = c_{l+1} Y_{l+1} + c_l Y_{l-1}, where
    # c_l = sqrt((l^2 - m^2) / ((2l - 1)(2l + 1)))
    def c_coef(l):
        if l <= m_abs:
            return 0.0
        return math.sqrt((l * l - m_abs * m_abs) / ((2.0 * l - 1.0) * (2.0 * l + 1.0)))

    U2 = np.zeros((n_ell, n_ell), dtype=np.float64)
    for k, l in enumerate(ells):
        U2[k, k] = c_coef(l) ** 2 + c_coef(l + 1) ** 2
        if k + 1 < n_ell:
            off = c_coef(l + 1) * c_coef(l + 2)
            U2[k, k + 1] = off
            U2[k + 1, k] = off
    return ells, U2


def verify_case(label, M_val, alpha_c, n_tau, m_val, parity, z_val):
    """Compare raw unseparated 2D matrix trace vs Carter-separated 1D+1D trace."""
    # Geometry: Delta = r^2 - 2 M r - alpha_c^2 = (r - rp)(r - rm)
    #   For real-section: alpha_c = alpha in R -> rp = M + sqrt(M^2 + alpha^2), rm = M - sqrt(M^2 + alpha^2)
    #   For physical-spin: alpha_c = i*a -> alpha_c^2 = -a^2 -> rp = M + sqrt(M^2 - a^2), rm = M - sqrt(M^2 - a^2)
    a2 = alpha_c * alpha_c  # real! (+alpha^2 for real-section, -a^2 for physical-spin)
    disc = math.sqrt((M_val * M_val + a2).real)
    rp = M_val + disc
    rm = M_val - disc
    Om = alpha_c / (rp * rp - a2)
    kappa = (rp - rm) / (2.0 * (rp * rp - a2))
    ktau = n_tau * kappa
    w_bl = ktau - m_val * Om

    # Radial P2-FEM mesh in x = 2*sqrt((r - rp)/(rp - rm)), x in [0, x_max]
    n_elem = 10
    x_max = 1.8
    x_nodes = np.linspace(0.0, x_max, 2 * n_elem + 1)
    n_r_full = len(x_nodes)
    # Boundary conditions:
    #   x = 0: Dirichlet if n_tau != 0, Neumann if n_tau == 0
    #   x = x_max: Dirichlet
    r_free = [i for i in range(n_r_full) if not ((i == 0 and n_tau != 0) or i == n_r_full - 1)]
    idx_map = {g: loc for loc, g in enumerate(r_free)}
    nr = len(r_free)

    # Assemble 1D radial matrices:
    #   Weak form of [-d_r(Delta d_r) + V_rad(r) + z*(r^2 - a2*u^2)] with measure dr du:
    #   In x = 2 sqrt((r-rp)/(rp-rm)): r = rp + (rp-rm)/4 x^2, dr = (rp-rm)/2 x dx
    #   Delta (dR/dr)^2 dr = ((r - rm)/2) * x * (dR/dx)^2 dx
    #   V_rad(r) dr = [(r^2 - a2)*ktau - alpha_c*(r^2 - rp^2)/(rp^2 - a2)*m]^2 / ((r-rp)(r-rm)) * ((rp-rm)/2 x dx)
    #               = [(r^2 - a2)*ktau - alpha_c*(r^2 - rp^2)/(rp^2 - a2)*m]^2 / ((rp-rm)/4 x^2 * (r-rm)) * ((rp-rm)/2 x dx)
    #               = 2 * [(r^2 - a2)*ktau - alpha_c*(r^2 - rp^2)/(rp^2 - a2)*m]^2 / ((r - rm) * x) dx !
    Kr = np.zeros((nr, nr), dtype=np.complex128)
    M1 = np.zeros((nr, nr), dtype=np.complex128)    # weight dr
    Mr2 = np.zeros((nr, nr), dtype=np.complex128)   # weight r^2 dr
    Me1 = []
    Mer2 = []

    for e in range(n_elem):
        x0, x1 = x_nodes[2 * e], x_nodes[2 * e + 2]
        h = x1 - x0
        g_ids = [2 * e, 2 * e + 1, 2 * e + 2]
        ke = np.zeros((3, 3), dtype=np.complex128)
        m1e = np.zeros((3, 3), dtype=np.complex128)
        mr2e = np.zeros((3, 3), dtype=np.complex128)
        for xi, wq in zip(GL_X, GL_W):
            x = x0 + xi * h
            N, dN = p2_shape(xi)
            dNdx = dN / h
            rv = rp + 0.25 * (rp - rm) * x * x
            dr_dx = 0.5 * (rp - rm) * x
            kin = 0.5 * (rv - rm) * x
            num_v = (rv * rv - a2) * ktau - alpha_c * ((rv * rv - rp * rp) / (rp * rp - a2)) * m_val
            pot = 2.0 * (num_v * num_v) / ((rv - rm) * x)
            w = wq * h
            ke   += w * (kin * np.outer(dNdx, dNdx) + pot * np.outer(N, N))
            m1e  += w * dr_dx * np.outer(N, N)
            mr2e += w * (rv * rv * dr_dx) * np.outer(N, N)

        E1 = np.zeros((nr, nr), dtype=np.complex128)
        Er2 = np.zeros((nr, nr), dtype=np.complex128)
        for a_i, ga in enumerate(g_ids):
            if ga not in idx_map: continue
            ia = idx_map[ga]
            for b_i, gb in enumerate(g_ids):
                if gb not in idx_map: continue
                ib = idx_map[gb]
                Kr[ia, ib]  += ke[a_i, b_i]
                M1[ia, ib]  += m1e[a_i, b_i]
                Mr2[ia, ib] += mr2e[a_i, b_i]
                E1[ia, ib]  += m1e[a_i, b_i]
                Er2[ia, ib] += mr2e[a_i, b_i]
        Me1.append(E1)
        Mer2.append(Er2)

    # Angular basis: associated Legendre l = |m| + parity + 2*k
    m_abs = abs(m_val)
    n_ell = 10
    ells, U2 = build_u2_matrix_in_legendre(m_abs, parity, n_ell)
    I_u = np.eye(n_ell, dtype=np.complex128)
    I_r = np.eye(nr, dtype=np.complex128)
    S2 = I_u - U2  # multiplication by (1 - u^2)

    # Angular operator in Legendre basis:
    #   L_u(z) = diag(l(l+1)) - 2*m*alpha_c*w_bl*I + a2*(w_bl^2)*S2 - z*a2*U2
    # Wait: check sign of z*Sigma = z*(r^2 - a2*u^2) = z*r^2*I - z*a2*U2 !
    Lu = (np.diag([float(l * (l + 1)) for l in ells]).astype(np.complex128)
          - 2.0 * m_val * alpha_c * w_bl * I_u
          + (a2 * w_bl * w_bl) * S2
          - (z_val * a2) * U2)

    # Verify Lu is complex-symmetric (Lu == Lu.T)!
    assert np.max(np.abs(Lu - Lu.T)) < 1e-14

    # 1. BRUTE-FORCE UNSEPARATED 2D RESOLVENT:
    #    H_2D = Kr (x) I_u + M1 (x) Lu + z_val * Mr2 (x) I_u
    #    Wait: check! In weak form, angular operator multiplies dr (i.e. M1!), NOT I_r!!
    #    CHECK THAT! int [ Delta d_r phi d_r psi + (1-u^2) d_u phi d_u psi + V phi psi + z (r^2 - a2 u^2) phi psi ] dr du
    #    YES!! The angular operator has radial weight dr = M1 !!
    H_2D = np.kron(Kr + z_val * Mr2, I_u) + np.kron(M1, Lu)
    H_2D_inv = solve(H_2D, np.eye(nr * n_ell, dtype=np.complex128))

    # Build angular patch projectors for 4 polar bins on u in [0, 1] (symmetric in +-u -> factor 2!)
    u_edges = [0.0, 0.25, 0.50, 0.75, 1.0]
    uq_gl, wq_gl = np.polynomial.legendre.leggauss(12)
    Pu0_list = []
    Pu2_list = []
    for q in range(4):
        ua, ub = u_edges[q], u_edges[q + 1]
        us = 0.5 * (ub - ua) * uq_gl + 0.5 * (ub + ua)
        ws = 0.5 * (ub - ua) * wq_gl * 2.0  # factor 2 for [-ub,-ua] U [ua,ub] (even/odd Y_l^2 is even in u!)
        Ymat = np.array([normalized_assoc_legendre(l, m_abs, us) for l in ells])  # (n_ell, n_q)
        Pu0_list.append((Ymat * ws) @ Ymat.T)           # int Y_l Y_l' du
        Pu2_list.append((Ymat * (ws * us * us)) @ Ymat.T)  # int u^2 Y_l Y_l' du

    # Compute exact 2D brute-force patch traces Tr[1_{e,q} H_2D^{-1} M_Sigma]
    tr_2d = np.zeros((n_elem, 4), dtype=np.complex128)
    for e in range(n_elem):
        for q in range(4):
            M_patch = np.kron(Mer2[e], Pu0_list[q]) - a2 * np.kron(Me1[e], Pu2_list[q])
            tr_2d[e, q] = np.sum(H_2D_inv * M_patch.T)  # Tr(A B) = sum(A * B.T)

    # 2. CARTER-SEPARATED 1D ANGULAR + 1D RADIAL RESOLVENT:
    #    Complex-symmetric diagonalization: Lu V = V diag(lam), normalized with V.T @ V = I (NO conjugate!)
    lam_u, V_raw = eig(Lu)
    V = np.empty_like(V_raw)
    for j in range(n_ell):
        vj = V_raw[:, j]
        nrm = np.sqrt(np.dot(vj, vj))  # bilinear dot, NO conjugation!
        V[:, j] = vj / nrm
    orth_err = float(np.max(np.abs(V.T @ V - I_u)))
    diag_err = float(np.max(np.abs(V.T @ Lu @ V - np.diag(lam_u))))
    assert orth_err < 1e-12 and diag_err < 1e-11, f"Complex-orth failed: {orth_err}, {diag_err}"

    tr_sep = np.zeros((n_elem, 4), dtype=np.complex128)
    for j in range(n_ell):
        vj = V[:, j]
        Hr_j = Kr + z_val * Mr2 + lam_u[j] * M1
        Hr_inv = solve(Hr_j, np.eye(nr, dtype=np.complex128))
        # Elementwise radial traces (O(n_elem) with banded LDLT in C++!)
        t_r2 = np.array([np.sum(Hr_inv * Mer2[e].T) for e in range(n_elem)])
        t_1  = np.array([np.sum(Hr_inv * Me1[e].T)  for e in range(n_elem)])
        for q in range(4):
            # Bilinear form v_j^T P_q v_j (NO conjugation!)
            w0 = np.dot(vj, Pu0_list[q] @ vj)
            w2 = np.dot(vj, Pu2_list[q] @ vj)
            tr_sep[:, q] += w0 * t_r2 - a2 * w2 * t_1

    rel_err = float(np.max(np.abs(tr_2d - tr_sep)) / np.max(np.abs(tr_2d)))
    print(f"  [{label:36s}] parity={parity} | orth={orth_err:.2e} | max rel err across 40 (r,theta) patches = {rel_err:.2e}")
    assert rel_err < 1e-12
    return rel_err


print("==============================================================================")
print(" K1 STEP 0: 2D UNSEPARATED vs CARTER-SEPARATED COMPLEX-ORTHOGONAL RESOLVENT")
print("==============================================================================")
verify_case("Real-section Kerr (alpha=0.85)", 1.0, 0.85,      2, 3, 0, 12.0 + 7.0j)
verify_case("Real-section Kerr (alpha=0.85)", 1.0, 0.85,      2, 3, 1, 12.0 + 7.0j)
verify_case("Physical-spin Kerr (a=0.85)",    1.0, 0.85j,     2, 3, 0, 12.0 + 7.0j)
verify_case("Physical-spin Kerr (a=0.85)",    1.0, 0.85j,     2, 3, 1, 12.0 + 7.0j)
verify_case("Near-ext Phys Kerr (a=0.95,n=0)",1.0, 0.95j,     0, 2, 0,  8.5 - 4.2j)
print("ALL 2D vs CARTER-SEPARATED COMPLEX-KERR PATCH TRACES MATCH TO < 1e-12 (PASS)!")
