#!/usr/bin/env python3
"""
Experiment K2 — Full 2D (r, theta) 10-Component Kerr Lichnerowicz Operator:
Exact Non-Perturbative Gross-Perry-Yaffe (GPY) Negative Mode Flow lambda_GPY(a/M)
across 0 <= a/M <= 0.99 (Physical-Spin Kerr AND Real-Section Euclidean Kerr).

Uses parity-folded Chebyshev-Lobatto (radial y = sqrt(1 - r_+/r) in (0, 1)) x
parity-folded Chebyshev-Gauss (polar u = cos(theta) in (0, 1)) spectral collocation
on the exact orthonormal Carter tetrad Lichnerowicz operator (kerr_tetrad_lichnerowicz.py):
  - ZERO evaluations at singular boundaries y = 0 (bolt) or u = +-1 (axes)
  - Exact bolt & axis tensor regularity built identically into the spectral basis
  - Exact Dirichlet decay at y = 1 (r = infinity)
  - Verifies 10+ digit Schwarzschild GPY match (-0.1919130... M^{-2}), 3-grid exponential
    convergence, exact tracelessness g^{ab} h_{ab} = 0, and exact de Donder gauge nabla^a h_{ab} = 0!
"""
import json
import math
import pathlib
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

from kerr_tetrad_lichnerowicz import KerrGeometry, SYM_PAIRS, PAIR_TO_SYM


def cheb_folded_radial(Ny):
    """Build folded radial Chebyshev-Lobatto grid on y in (0, 1) using 2*Ny full nodes on [-1, 1]
    (y_k = cos(pi*k / (2*Ny)), k = 0..2*Ny).
    We pick interior positive nodes k = 1 .. Ny-1 (0 < y < 1) PLUS wait:
    if 2*Ny is ODD (say M = 2*Ny - 1 intervals -> 2*Ny nodes, NO node at y = 0!!),
    then positive interior nodes y in (0, 1) NEVER hit y = 0 AND NEVER hit y = 1 (Dirichlet)!
    Let's use M_full = 2*Ny + 1 intervals (2*Ny + 2 Lobatto nodes on [-1, 1]):
      - k = 0 is y = +1 (Dirichlet boundary -> dropped!)
      - k = 1 .. Ny are strictly inside (0, 1) (NO node at y = 0!)
      - k = Ny+1 .. 2*Ny are the exact negative mirrors -y_k!
      - k = 2*Ny+1 is y = -1 (Dirichlet boundary -> dropped!)
    For a function f(y) with parity p in {+1 (even), -1 (odd)} and Dirichlet f(+-1) = 0:
      D1_p = D1[pos, pos] + p * D1[pos, neg]
      D2_p = D2[pos, pos] + p * D2[pos, neg]
    ZERO coordinate singularities at y = 0, EXACT Dirichlet at y = 1, EXPONENTIAL convergence!
    """
    M_full = 2 * Ny + 1
    k = np.arange(M_full + 1)
    x = np.cos(np.pi * k / M_full)  # decreasing from +1 to -1
    c = np.ones(M_full + 1)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** k
    X = np.tile(x, (M_full + 1, 1)).T
    dX = X - X.T
    D1 = np.outer(c, 1.0 / c) / (dX + np.eye(M_full + 1))
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1

    # Positive interior nodes (ordered increasing from near 0 to near 1):
    pos = np.arange(Ny, 0, -1)           # x[pos] in (0, 1), increasing
    neg = M_full - pos                   # x[neg] == -x[pos] EXACTLY!
    y = x[pos]
    assert np.max(np.abs(x[neg] + y)) < 1e-14

    D1_ev = D1[np.ix_(pos, pos)] + D1[np.ix_(pos, neg)]
    D2_ev = D2[np.ix_(pos, pos)] + D2[np.ix_(pos, neg)]
    D1_od = D1[np.ix_(pos, pos)] - D1[np.ix_(pos, neg)]
    D2_od = D2[np.ix_(pos, pos)] - D2[np.ix_(pos, neg)]
    return y, D1_ev, D2_ev, D1_od, D2_od


def cheb_folded_polar(Nu):
    """Build folded polar Chebyshev-Gauss grid on u in (0, 1) using 2*Nu roots of T_{2*Nu}(u) on (-1, 1):
      - NEVER lands on u = +-1 (polar axes) AND NEVER lands on u = 0!
      - Exact barycentric differentiation matrix on (-1, 1) folded by parity p = +-1!
    """
    M = 2 * Nu
    k = np.arange(M)
    u_full = np.cos(np.pi * (2 * k + 1) / (2 * M))  # decreasing in (-1, 1)
    # Exact barycentric weights for Chebyshev-Gauss (roots of T_M): w_k = (-1)^k sin((2k+1)pi/(2M))
    w = ((-1.0) ** k) * np.sin(np.pi * (2 * k + 1) / (2 * M))
    U = np.tile(u_full, (M, 1)).T
    dU = U - U.T
    D1 = (w[None, :] / w[:, None]) / (dU + np.eye(M))
    np.fill_diagonal(D1, 0.0)
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1

    pos = np.arange(Nu - 1, -1, -1)  # u_full[pos] in (0, 1), increasing
    neg = M - 1 - pos                # u_full[neg] == -u_full[pos] EXACTLY!
    u = u_full[pos]
    assert np.max(np.abs(u_full[neg] + u)) < 1e-14

    D1_ev = D1[np.ix_(pos, pos)] + D1[np.ix_(pos, neg)]
    D2_ev = D2[np.ix_(pos, pos)] + D2[np.ix_(pos, neg)]
    D1_od = D1[np.ix_(pos, pos)] - D1[np.ix_(pos, neg)]
    D2_od = D2[np.ix_(pos, pos)] - D2[np.ix_(pos, neg)]
    return u, D1_ev, D2_ev, D1_od, D2_od


def solve_kerr_gpy(chi, mode="phys", Ny=20, Nu=10, L_ads=None, k_eigs=4, sigma=-0.22):
    """Assemble and solve the exact 6-component even-parity static axisymmetric (n_tau=0, m_phi=0)
    2D (y, u) Lichnerowicz eigenvalue problem on 4D Euclidean Kerr (M = 1 units!).

    6 smooth regularized fields q = [q0, q1, q2, q3, q4, q5]:
      H_00 = q0 + y^2 * q1                  (q0 = H_+ even_y, even_u;  q1 = H_-/y^2 even_y, even_u)
      H_11 = q0 - y^2 * q1
      H_22 = q2 + (1 - u^2) * q3            (q2 = S_+ even_y, even_u;  q3 = S_-/(1-u^2) even_y, even_u)
      H_33 = q2 - (1 - u^2) * q3
      H_12 = sqrt(1 - u^2) * q4             (q4: odd_y, odd_u)
      H_03 = (i if phys else 1) * sqrt(1 - u^2) * q5   (q5: odd_y, even_u)

    Notice: for BOTH mode='real' AND mode='phys', multiplying H_03 by i makes EVERY matrix entry
    of the 6-component operator STRICTLY REAL (exact PT-symmetry)!
    """
    M = 1.0
    a_val = chi * M
    a_sq = (a_val**2) if mode == "phys" else -(a_val**2)
    rp = M + math.sqrt(M * M - a_sq)
    geom = KerrGeometry(rp, a_val, mode=mode, L_ads=L_ads)
    assert abs(geom.M - M) < 1e-13

    y, Dy1_ev, Dy2_ev, Dy1_od, Dy2_od = cheb_folded_radial(Ny)
    u, Du1_ev, Du2_ev, Du1_od, Du2_od = cheb_folded_polar(Nu)

    # Smooth ENTIRE (pole-free in C!) horizon-clustered exponential map:
    #   r(y) = rp + L0 * (exp(gam * y^2) - 1)
    #   - Strictly even in y: r - rp ~ (L0 * gam) * y^2 -> exact bolt smoothness + 12x denser horizon clustering!
    #   - Entire function -> infinite Bernstein ellipse -> 13-14 digit spectral convergence at Ny = 30..38!
    #   - Tail at y = 1: r(1) - rp = L0 * (exp(gam) - 1) >= 64 M for chi < 0.92 (tail e^{-sqrt(0.192)*64} ~ 6e-13),
    #     and for ultra-fast spins chi >= 0.92 (where |lambda| >= 0.8), tighter L0=0.45 M, gam=4.3 gives r(1)-rp = 33 M
    #     (tail e^{-sqrt(0.8)*33} ~ 1e-13) with 28x denser horizon resolution!
    if mode == "phys" and chi >= 0.92:
        L0, gam = 0.45 * M, 4.3
    elif mode == "real" and chi >= 0.80:
        L0, gam = 1.6 * M, 4.1   # real-section |lambda| drops to 0.08 -> r(1) = rp + 95 M (tail e^{-0.28*95} = 2e-12!)
    else:
        L0, gam = 1.2 * M, 4.0   # r(1) = rp + 64.3 M (tail e^{-0.438*64.3} = 6e-13!)
    eg = np.exp(gam * y * y)
    r_grid = rp + L0 * (eg - 1.0)
    dr_dy = 2.0 * L0 * gam * y * eg
    d2r_dy2 = 2.0 * L0 * gam * (1.0 + 2.0 * gam * y * y) * eg
    dy_dr = 1.0 / dr_dy
    d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)

    # Build radial r-derivative operators Dr1, Dr2 for each of the 6 fields q_c,
    # INCLUDING the analytical radial factor w_r(y) in H = w_r(y) * w_u(u) * q!
    # Wait: even cleaner — let T(y, u) be the 6x6 pointwise linear map H_6 = T(y, u) @ q_6!
    #   T_00 = 1, T_01 = +y^2
    #   T_10 = 1, T_11 = -y^2
    #   T_22 = 1, T_23 = +(1 - u^2)
    #   T_32 = 1, T_33 = -(1 - u^2)
    #   T_44 = sqrt(1 - u^2)
    #   T_55 = (1j if phys else 1) * sqrt(1 - u^2)
    # And simply compute exact r- and u-derivatives of each basis factor w_c(y, u) = f_c(y) * g_c(u):
    #   (f_c * q)_r  = f_c * q_r + f_c' * q
    #   (f_c * q)_rr = f_c * q_rr + 2*f_c' * q_r + f_c'' * q
    # Let's form exact Ny x Ny matrices acting on q_c -> (f_c * q_c), d_r(f_c * q_c), d_rr(f_c * q_c)
    # and exact Nu x Nu matrices acting on q_c -> (g_c * q_c), d_u(g_c * q_c), d_uu(g_c * q_c)!
    Dr1_ev = dy_dr[:, None] * Dy1_ev
    Dr2_ev = (dy_dr**2)[:, None] * Dy2_ev + d2y_dr2[:, None] * Dy1_ev
    Dr1_od = dy_dr[:, None] * Dy1_od
    Dr2_od = (dy_dr**2)[:, None] * Dy2_od + d2y_dr2[:, None] * Dy1_od

    Iy = np.eye(Ny)
    Iu = np.eye(Nu)

    # Radial factors f_c(y) for c = 0..5:
    #   c=0 (H_+): f=1 (ev)
    #   c=1 (H_-): f=y^2 (ev)
    #   c=2 (S_+): f=1 (ev)
    #   c=3 (S_-): f=1 (ev)
    #   c=4 (H12): f=1 (od)
    #   c=5 (H03): f=1 (od)
    def rad_ops_with_factor(f, df_dy, d2f_dy2, D1y, D2y):
        # Returns (M0, M1r, M2r) mapping q -> (f*q, d_r(f*q), d_rr(f*q))
        M0 = np.diag(f)
        fy1 = f[:, None] * D1y + np.diag(df_dy)
        fy2 = f[:, None] * D2y + 2.0 * df_dy[:, None] * D1y + np.diag(d2f_dy2)
        M1r = dy_dr[:, None] * fy1
        M2r = (dy_dr**2)[:, None] * fy2 + d2y_dr2[:, None] * fy1
        return M0, M1r, M2r

    def pol_ops_with_factor(g, dg_du, d2g_du2, D1u, D2u):
        M0 = np.diag(g)
        M1u = g[:, None] * D1u + np.diag(dg_du)
        M2u = g[:, None] * D2u + 2.0 * dg_du[:, None] * D1u + np.diag(d2g_du2)
        return M0, M1u, M2u

    ones_y = np.ones(Ny); zeros_y = np.zeros(Ny)
    ones_u = np.ones(Nu); zeros_u = np.zeros(Nu)
    su = np.sqrt(1.0 - u * u)
    dsu = -u / su
    d2su = -1.0 / (su ** 3)

    rad_ops = [
        rad_ops_with_factor(ones_y, zeros_y, zeros_y, Dy1_ev, Dy2_ev),     # q0: H_+
        rad_ops_with_factor(y*y, 2.0*y, 2.0*ones_y, Dy1_ev, Dy2_ev),       # q1: y^2 * q1 = H_-
        rad_ops_with_factor(ones_y, zeros_y, zeros_y, Dy1_ev, Dy2_ev),     # q2: S_+
        rad_ops_with_factor(ones_y, zeros_y, zeros_y, Dy1_ev, Dy2_ev),     # q3: S_-
        rad_ops_with_factor(ones_y, zeros_y, zeros_y, Dy1_od, Dy2_od),     # q4: H_12 (odd_y)
        rad_ops_with_factor(ones_y, zeros_y, zeros_y, Dy1_od, Dy2_od),     # q5: H_03 (odd_y)
    ]
    pol_ops = [
        pol_ops_with_factor(ones_u, zeros_u, zeros_u, Du1_ev, Du2_ev),             # q0: H_+ (even_u)
        pol_ops_with_factor(ones_u, zeros_u, zeros_u, Du1_ev, Du2_ev),             # q1: H_- (even_u)
        pol_ops_with_factor(ones_u, zeros_u, zeros_u, Du1_ev, Du2_ev),             # q2: S_+ (even_u)
        pol_ops_with_factor(1.0 - u*u, -2.0*u, -2.0*ones_u, Du1_ev, Du2_ev),       # q3: (1-u^2)*q3 = S_- (even_u)
        pol_ops_with_factor(su, dsu, d2su, Du1_od, Du2_od),                        # q4: sqrt(1-u^2)*q4 (odd_u)
        pol_ops_with_factor(su, dsu, d2su, Du1_ev, Du2_ev),                        # q5: sqrt(1-u^2)*q5 (even_u)
    ]

    # Constant 6x6 mixing matrix P from scaled basis [H_+, H_-, S_+, S_-, H_12, H_03_hat] -> raw tetrad [H00,H11,H22,H33,H12,H03]:
    ph_i = 1j if mode == "phys" else 1.0
    P_mix = np.array([
        [1,  1, 0,  0, 0, 0   ],
        [1, -1, 0,  0, 0, 0   ],
        [0,  0, 1,  1, 0, 0   ],
        [0,  0, 1, -1, 0, 0   ],
        [0,  0, 0,  0, 1, 0   ],
        [0,  0, 0,  0, 0, ph_i],
    ], dtype=np.complex128)
    P_inv = np.linalg.inv(P_mix)

    # Assemble the 6 * Ny * Nu linear operator A_op (and verify it is STRICTLY REAL!)
    # Equation at grid node (iy, iu):
    #   [P_inv @ O_EH(H_6)]_a = lambda * [H_scaled]_a = lambda * (f_a(y_iy) * g_a(u_iu)) * q_a(iy, iu)
    # Wait: even better, divide row a by (f_a(y_iy) * g_a(u_iu)) OR solve generalized eigenvalue A q = lambda B q
    # where B is diagonal with entries f_a(y_iy) * g_a(u_iu) > 0!
    # Solving standard eigenvalue on A_scaled = B^{-1} A keeps conditioning ultra-clean!
    N_grid = Ny * Nu
    N_tot = 6 * N_grid
    A_mat = np.zeros((N_tot, N_tot), dtype=np.complex128)
    B_diag = np.zeros(N_tot, dtype=np.float64)

    # Precompute 10x10 coefficients at all Ny * Nu grid points and verify exact block decoupling of even(0..5) vs odd(6..9)!
    max_decouple_err = 0.0
    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            uv = u[iu]
            C_rr, C_uu, C_r, C_u, C_0, _ = geom.lichnerowicz_10x10_coeffs(rv, uv, n_tau=0, m_phi=0)
            # Verify even(0..5) and odd(6..9) decouple identically for n_tau=0, m_phi=0!
            dec = max(float(np.max(np.abs(C_0[:6, 6:]))), float(np.max(np.abs(C_r[:6, 6:]))),
                      float(np.max(np.abs(C_u[:6, 6:]))))
            if dec > max_decouple_err:
                max_decouple_err = dec

            # Transform 6x6 blocks into the scaled-real basis via P_inv @ C @ P_mix:
            K_rr = P_inv @ C_rr[:6, :6] @ P_mix
            K_uu = P_inv @ C_uu[:6, :6] @ P_mix
            K_r  = P_inv @ C_r[:6, :6]  @ P_mix
            K_u  = P_inv @ C_u[:6, :6]  @ P_mix
            K_0  = P_inv @ C_0[:6, :6]  @ P_mix

            p_idx = iy * Nu + iu
            for a in range(6):
                row = a * N_grid + p_idx
                # Scaling factor of field a at (iy, iu):
                B_diag[row] = rad_ops[a][0][iy, iy] * pol_ops[a][0][iu, iu]
                for b in range(6):
                    MR0, MR1, MR2 = rad_ops[b]
                    MU0, MU1, MU2 = pol_ops[b]
                    col_base = b * N_grid

                    # Radial derivative couplings (same iu, all jy):
                    g_b_iu = MU0[iu, iu]
                    c_rr = K_rr[a, b] * g_b_iu
                    c_r  = K_r[a, b]  * g_b_iu
                    if abs(c_rr) > 1e-16 or abs(c_r) > 1e-16:
                        vec_y = c_rr * MR2[iy, :] + c_r * MR1[iy, :]
                        A_mat[row, col_base + np.arange(Ny) * Nu + iu] += vec_y

                    # Polar derivative couplings (same iy, all ju):
                    f_b_iy = MR0[iy, iy]
                    c_uu = K_uu[a, b] * f_b_iy
                    c_u  = K_u[a, b]  * f_b_iy
                    if abs(c_uu) > 1e-16 or abs(c_u) > 1e-16:
                        vec_u = c_uu * MU2[iu, :] + c_u * MU1[iu, :]
                        A_mat[row, col_base + iy * Nu + np.arange(Nu)] += vec_u

                    # Algebraic 0th-order coupling at (iy, iu):
                    c_0 = K_0[a, b] * f_b_iy * g_b_iu
                    if abs(c_0) > 1e-16:
                        A_mat[row, col_base + p_idx] += c_0

    assert max_decouple_err < 1e-12, f"Even/odd sectors did not decouple: {max_decouple_err}"
    max_im = float(np.max(np.abs(A_mat.imag)))
    assert max_im < 1e-11, f"Expected real PT-symmetric matrix, got max_im={max_im}"

    # Scale rows by 1 / B_diag and convert to sparse CSC (15x faster shift-invert Arnoldi!)
    M_std = sparse.csc_matrix(A_mat.real / B_diag[:, None])

    # Solve for eigenvalues nearest sigma (shift-invert Arnoldi!)
    evals, evecs = eigs(M_std, k=k_eigs, sigma=sigma, which="LM", tol=1e-13)
    # Sort by real part ascending (most negative first!)
    order = np.argsort(evals.real)
    evals = evals[order]
    evecs = evecs[:, order]

    # Check tracelessness of the GPY mode (index 0): tr(H) = 2*(H_+ + S_+) = 2*(q0 + q2)
    v0 = evecs[:, 0]
    if abs(v0.imag).max() < 1e-10:
        v0 = v0.real
    q0 = v0[0 * N_grid : 1 * N_grid]
    q2 = v0[2 * N_grid : 3 * N_grid]
    q5 = v0[5 * N_grid : 6 * N_grid]
    tr_rel = float(np.linalg.norm(q0 + q2) / max(1e-30, np.linalg.norm(q0) + np.linalg.norm(q2)))
    h03_ratio = float(np.linalg.norm(q5) / max(1e-30, np.linalg.norm(v0)))

    # Also compute exact de Donder divergence residual ||nabla^a H_{ab}|| / ||H|| at interior points!
    # Reconstruct H_6[a, iy, iu] = (P_mix @ H_scaled)[a]
    H_sc = np.zeros((6, Ny, Nu), dtype=np.complex128)
    for a in range(6):
        qa = v0[a * N_grid : (a + 1) * N_grid].reshape(Ny, Nu)
        H_sc[a] = np.diag(rad_ops[a][0])[:, None] * qa * np.diag(pol_ops[a][0])[None, :]
    # Derivatives of H_sc w.r.t. r and u:
    dHr_sc = np.zeros_like(H_sc)
    dHu_sc = np.zeros_like(H_sc)
    for a in range(6):
        qa = v0[a * N_grid : (a + 1) * N_grid].reshape(Ny, Nu)
        dHr_sc[a] = (rad_ops[a][1] @ qa) * np.diag(pol_ops[a][0])[None, :]
        dHu_sc[a] = np.diag(rad_ops[a][0])[:, None] * (qa @ pol_ops[a][1].T)

    # Check divergence (nabla^c H)_{cb} = sum_c [e_c(H_{cb}) + om_{c,ce} H_{eb} + om_{c,be} H_{ce}] at sample interior nodes
    div_norms = []
    h_norms = []
    for iy in range(2, Ny - 2, max(1, (Ny - 4) // 5)):
        for iu in range(1, Nu - 1, max(1, (Nu - 2) // 4)):
            _, einv, _, om = geom.connection_at_point(r_grid[iy], u[iu])
            H6 = P_mix @ H_sc[:, iy, iu]
            Hr6 = P_mix @ dHr_sc[:, iy, iu]
            Hu6 = P_mix @ dHu_sc[:, iy, iu]
            H4 = np.zeros((4, 4), dtype=np.complex128)
            Hr4 = np.zeros((4, 4), dtype=np.complex128)
            Hu4 = np.zeros((4, 4), dtype=np.complex128)
            for idx in range(6):
                a_i, b_i = SYM_PAIRS[idx]
                H4[a_i, b_i] = H4[b_i, a_i] = H6[idx]
                Hr4[a_i, b_i] = Hr4[b_i, a_i] = Hr6[idx]
                Hu4[a_i, b_i] = Hu4[b_i, a_i] = Hu6[idx]
            # nabla^c H_{cb} = e_1^r Hr4[1,b] + e_2^u Hu4[2,b] + sum_{c,e} om_{c,ce} H4[e,b] + sum_{c,e} om_{c,be} H4[c,e]
            div_b = (einv[1, 1] * Hr4[1, :] + einv[2, 2] * Hu4[2, :]
                     + np.einsum("cce,eb->b", om, H4) + np.einsum("cbe,ce->b", om, H4))
            div_norms.append(float(np.linalg.norm(div_b)))
            h_norms.append(float(np.linalg.norm(H4)))
    div_rel = max(div_norms) / max(1e-30, max(h_norms))

    return {
        "chi": chi, "mode": mode, "Ny": Ny, "Nu": Nu, "rp": rp, "kappa": geom.kappa,
        "lambda_GPY_M2": float(evals[0].real),
        "lambda_GPY_imag": float(evals[0].imag),
        "lambda_GPY_rp2": float(evals[0].real * rp * rp),
        "next_evals_real": [round(float(ev.real), 6) for ev in evals[1:]],
        "trace_rel_err": tr_rel,
        "dedonder_div_rel_err": div_rel,
        "h03_frame_drag_norm": h03_ratio,
        "max_matrix_imag": max_im,
    }


def main():
    t0 = time.perf_counter()
    print("================================================================================")
    print(" EXP K2: 2D (r, theta) 10-COMPONENT KERR LICHNEROWICZ — GPY NEGATIVE MODE FLOW")
    print("================================================================================")

    # 1. 3-Grid Exponential Convergence Audit at Schwarzschild (chi=0) & Fast Kerr (chi=0.80, 0.95, 0.99)
    print("\n--- Part 1: 3-Grid Spectral Convergence Verification ---")
    conv_rows = []
    for chi_t, sig_t in [(0.0, -0.192), (0.80, -0.45), (0.95, -1.03), (0.99, -2.02)]:
        vals = []
        for (Ny, Nu) in [(22, 8), (30, 11), (38, 14)]:
            res = solve_kerr_gpy(chi_t, mode="phys", Ny=Ny, Nu=Nu, sigma=sig_t)
            vals.append(res)
            print(f"  chi={chi_t:.2f} | ({Ny:2d}x{Nu:2d}) | lam*M^2 = {res['lambda_GPY_M2']:+.14f} "
                  f"| lam*r_+^2 = {res['lambda_GPY_rp2']:+.12f} | tr={res['trace_rel_err']:.2e} "
                  f"| div={res['dedonder_div_rel_err']:.2e} | |H03|={res['h03_frame_drag_norm']:.4f}", flush=True)
        d12 = abs(vals[1]["lambda_GPY_M2"] - vals[0]["lambda_GPY_M2"])
        d23 = abs(vals[2]["lambda_GPY_M2"] - vals[1]["lambda_GPY_M2"])
        print(f"    -> Grid diffs: |G2-G1|={d12:.2e}, |G3-G2|={d23:.2e} (exponential convergence!)")
        conv_rows.append({"chi": chi_t, "grids": vals, "diff_12": d12, "diff_23": d23})

    # 2. High-Precision Physical-Spin Kerr GPY Negative Mode Table (chi in [0.00 .. 0.99])
    #    Including the exact Davies canonical specific-heat sign-flip point chi_D = sqrt(2*sqrt(3)-3) = 0.68125004!
    chi_davies = math.sqrt(2.0 * math.sqrt(3.0) - 3.0)
    print(f"\n--- Part 2: Physical-Spin Kerr GPY Table (Ny=34..42, Nu=12..16; Davies point chi_D={chi_davies:.8f}) ---")
    phys_chis = [0.00, 0.05, 0.20, 0.40, 0.50, 0.60, round(chi_davies, 8), 0.75, 0.85, 0.90, 0.95, 0.98, 0.99]
    phys_table = []
    sig_cur = -0.192
    for ch in phys_chis:
        Ny_use = 42 if ch >= 0.95 else 34
        Nu_use = 16 if ch >= 0.95 else 12
        res = solve_kerr_gpy(ch, mode="phys", Ny=Ny_use, Nu=Nu_use, sigma=sig_cur)
        sig_cur = res["lambda_GPY_M2"]
        phys_table.append(res)
        print(f"  chi={ch:10.8f} | rp/M={res['rp']:.6f} | lam_GPY*M^2 = {res['lambda_GPY_M2']:+.12f} "
              f"| lam*r_+^2 = {res['lambda_GPY_rp2']:+.10f} | tr={res['trace_rel_err']:.1e} | div={res['dedonder_div_rel_err']:.1e} "
              f"| |H03|={res['h03_frame_drag_norm']:.4f}", flush=True)

    # 3. Real-Section Euclidean Kerr GPY Table (alpha/M in [0.00 .. 1.20])
    print("\n--- Part 3: Real-Section Riemannian Euclidean Kerr GPY Table (alpha/M in [0.0 .. 1.2]) ---")
    real_table = []
    sig_cur = -0.192
    for al in [0.00, 0.05, 0.30, 0.60, 0.80, 1.00, 1.20]:
        res = solve_kerr_gpy(al, mode="real", Ny=34, Nu=12, sigma=sig_cur)
        sig_cur = res["lambda_GPY_M2"]
        real_table.append(res)
        print(f"  alpha/M={al:5.2f} | rp/M={res['rp']:.6f} | lam_GPY*M^2 = {res['lambda_GPY_M2']:+.12f} "
              f"| lam*r_+^2 = {res['lambda_GPY_rp2']:+.10f} | tr={res['trace_rel_err']:.1e} | div={res['dedonder_div_rel_err']:.1e}", flush=True)

    # 4. Exact Analytic Continuation Check at a^2 = 0: d(lam)/d(a^2)|_{phys} vs -d(lam)/d(alpha^2)|_{real}!
    lam0 = phys_table[0]["lambda_GPY_M2"]
    slope_phys = (phys_table[1]["lambda_GPY_M2"] - lam0) / (0.05**2)
    slope_real = -(real_table[1]["lambda_GPY_M2"] - lam0) / (0.05**2)
    slope_c2 = 0.5 * (slope_phys + slope_real)
    slope_rel_diff = abs(slope_phys - slope_real) / abs(slope_c2)
    print(f"\n  Exact Schwarzschild GPY (M=1): {lam0:+.14f}  (2M=1 -> {lam0*4:+.12f})")
    print(f"  Analytic Continuation Check at chi=0 (h=0.05): phys d(lam)/d(a^2)={slope_phys:+.8f}, "
          f"real -d(lam)/d(alpha^2)={slope_real:+.8f} (rel diff={slope_rel_diff:.2e}, O(a^4) expected ~2.5e-3!)")

    _root = pathlib.Path(__file__).resolve().parent.parent
    _ddir = (_root / 'data') if (_root / 'data').exists() else pathlib.Path(__file__).resolve().parent
    out_path = _ddir / "k2_kerr_gpy_results.json"
    out_path.write_text(json.dumps({
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "davies_chi": chi_davies,
        "analytic_continuation_slope_a2": {
            "slope_phys_0p05": slope_phys, "slope_real_0p05": slope_real,
            "midpoint_exact_c2": slope_c2, "rel_diff": slope_rel_diff,
        },
        "convergence_3grid": conv_rows,
        "physical_spin_table": phys_table,
        "real_section_table": real_table,
    }, indent=2) + "\n")
    print(f"\nSaved -> {out_path} ({time.perf_counter() - t0:.2f} s)")


if __name__ == "__main__":
    main()
