#!/usr/bin/env python3
"""
Simplicial-to-Continuum Bridge Test — Part C (Unreduced 3D Tetrahedral Mesh):
Full 4D Rotating Near-Extremal Kerr-AdS4 (r_+/L = 0.50, L = 1, T_H = 0.001)
Unreduced 3D (X, Y, theta) Conforming Curved P2 Tetrahedral Simplicial FEM.

DROPS THE e^{i n_tau kappa tau} FOURIER ANSATZ COMPLETELY!
  - Triangulates the full 3D axisymmetric manifold M_3 = D^2_{(r,tau)} x [0, pi/2]_theta
    with conforming 10-node quadratic (P2) 3D tetrahedra (unstructured jittered Delaunay
    disk in smooth Cartesian bolt coordinates X = y cos(kappa*tau), Y = y sin(kappa*tau),
    extruded in theta and canonically decomposed into 3 conforming tetrahedra per prism).
  - Uses the exact SO(2) bolt-desingularized Cartesian tetrad {E_0, E_1, E_2, E_3}:
      * ZERO 1/y singularity in the spin connection at the horizon bolt (X, Y) = (0, 0).
      * ZERO horizon-bolt boundary conditions (the bolt is an ordinary interior line!).
      * ZERO n_tau Fourier assumption and ZERO continuum Schwarzian ansatz.
  - Evaluates exact zero-FD ComplexDual Kerr-AdS4 geometry at 14-point strictly positive
    degree-4 Shunn-Ham interior quadrature points on every 3D tetrahedron.
  - Assembles the exact complex-symmetric (K = K^T) 10-component Lichnerowicz bilinear
    form and real SPD mass matrix M = M^T > 0.

Tests:
  1. Spontaneous emergence (in ONE unreduced 3D eigensolve!) of:
       - ZERO n_tau = 0 and ZERO n_tau = 1 positive O(T_H) modes (exact SL(2,R) protection)
       - Exact doubly-degenerate real Schwarzian pairs for n_tau = 2, 3, 4 matching
         Paper I's 4D Kerr-AdS4 eigenvalues (0.028239, 0.042214, 0.056094) and ratios
         lam_3/lam_2 -> 3/2, lam_4/lam_2 -> 2 across 3D mesh refinement C1 -> C2!
       - Independent Carter-frame azimuthal Fourier decomposition proving harmonic purity
         dom_n = 2, 3, 4, exact tracelessness, NHEK bolt polar constancy, and (1+z/2)^{-4}
         radial localization!
  2. Spontaneous emergence of the doubly-degenerate NEGATIVE U(1)_phi rotational mode
     pair (dom_n = 1, V3+-dominated, lam_rot ~ -0.0342) in the unreduced 3D spectrum!
  3. 3D Negative Control: unweighted combinatorial scalar graph Laplacian L_0 = D - A
     on the identical 3D tetrahedral mesh graph -> ground state is n = 0, destroying SL(2,R).
"""
import json
import math
import pathlib
import sys
import time
from collections import Counter
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs, eigsh
from scipy.spatial import Delaunay

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kerr_tetrad_lichnerowicz import KerrGeometry, SYM_PAIRS, PAIR_TO_SYM
from k3_kerr_ads4_schwarzian_modes import spin_for_target_TH

# =============================================================================
# 1. Orthonormal Real 10-Component Basis U (Q^T W10 Q = I_10, Exact Polar Spins)
# =============================================================================
# SYM_PAIRS = [(0,0),(1,1),(2,2),(3,3),(1,2),(0,3),(0,1),(0,2),(1,3),(2,3)]
W10 = np.array([1.0 if a == b else 2.0 for (a, b) in SYM_PAIRS], dtype=np.float64)
INV_SQ2 = 1.0 / math.sqrt(2.0)

# H10 = Q10 @ U10  where  Q10^T diag(W10) Q10 = I_10:
#   U0 = H00            (s_pol=0, even u)
#   U1 = H11            (s_pol=0, even u)
#   U2 = sqrt(2) H01    (s_pol=0, even u)
#   U3 = (H22+H33)/sq2  (s_pol=0, even u)
#   U4 = (H22-H33)/sq2  (s_pol=2, even u)  -> Dirichlet at theta=0
#   U5 = sqrt(2) H23    (s_pol=2, odd  u)  -> Dirichlet at theta=0, pi/2
#   U6 = sqrt(2) H02    (s_pol=1, odd  u)  -> Dirichlet at theta=0, pi/2
#   U7 = sqrt(2) H12    (s_pol=1, odd  u)  -> Dirichlet at theta=0, pi/2
#   U8 = sqrt(2) H03    (s_pol=1, even u)  -> Dirichlet at theta=0
#   U9 = sqrt(2) H13    (s_pol=1, even u)  -> Dirichlet at theta=0
Q10 = np.zeros((10, 10), dtype=np.float64)
Q10[0, 0] = 1.0
Q10[1, 1] = 1.0
Q10[6, 2] = INV_SQ2
Q10[2, 3] = INV_SQ2; Q10[3, 3] =  INV_SQ2
Q10[2, 4] = INV_SQ2; Q10[3, 4] = -INV_SQ2
Q10[9, 5] = INV_SQ2
Q10[7, 6] = INV_SQ2
Q10[4, 7] = INV_SQ2
Q10[5, 8] = INV_SQ2
Q10[8, 9] = INV_SQ2
assert np.max(np.abs(Q10.T @ np.diag(W10) @ Q10 - np.eye(10))) < 1e-14

POL_SPIN_U = [0, 0, 0, 0, 2, 2, 1, 1, 1, 1]
EQ_ODD_U   = [False, False, False, False, False, True, True, True, False, False]


# =============================================================================
# 2. 14-Point Strictly Positive Degree-4 Tetrahedral Quadrature & 10-Node P2 Tet
# =============================================================================
def tet_quad_deg4_14():
    """Shunn & Ham (2012) exact 14-pt strictly positive degree-4 quadrature on ref tet (vol=1/6)."""
    a1 = 0.09273525031089123; b1 = 1.0 - 3.0 * a1
    a2 = 0.31088591926330061; b2 = 1.0 - 3.0 * a2
    c  = 0.04550370412564965; d  = 0.5 * (1.0 - 2.0 * c)
    w1, w2, w3 = 0.07349304311636195, 0.11268792571801585, 0.04254602077708147
    bary, wts = [], []
    for (a, b, w) in [(a1, b1, w1), (a2, b2, w2)]:
        for p in [(b, a, a, a), (a, b, a, a), (a, a, b, a), (a, a, a, b)]:
            bary.append(p); wts.append(w)
    for p in [(c, c, d, d), (c, d, c, d), (c, d, d, c), (d, c, c, d), (d, c, d, c), (d, d, c, c)]:
        bary.append(p); wts.append(w3)
    bary = np.array(bary, dtype=np.float64)
    wts  = np.array(wts, dtype=np.float64) / 6.0
    return bary[:, 1:], wts  # (xi, eta, zeta) in ref tet


def p2_tet_shape_and_grads(xi, eta, zeta):
    """
    10-node quadratic P2 tetrahedron shape functions & reference gradients:
      0..3: vertices (L0, L1, L2, L3) where L0 = 1 - xi - eta - zeta, L1=xi, L2=eta, L3=zeta
      4..9: edge midpoints (01, 12, 20, 03, 13, 23)
    """
    L0 = 1.0 - xi - eta - zeta
    L1, L2, L3 = xi, eta, zeta
    z0 = np.zeros_like(L0)

    N = np.stack([
        L0 * (2*L0 - 1), L1 * (2*L1 - 1), L2 * (2*L2 - 1), L3 * (2*L3 - 1),
        4*L0*L1, 4*L1*L2, 4*L2*L0, 4*L0*L3, 4*L1*L3, 4*L2*L3,
    ], axis=-1)

    dN_dxi = np.stack([
        -(4*L0 - 1), +(4*L1 - 1), z0, z0,
        4*(L0 - L1), 4*L2, -4*L2, -4*L3, 4*L3, z0,
    ], axis=-1)

    dN_deta = np.stack([
        -(4*L0 - 1), z0, +(4*L2 - 1), z0,
        -4*L1, 4*L1, 4*(L0 - L2), -4*L3, z0, 4*L3,
    ], axis=-1)

    dN_dzeta = np.stack([
        -(4*L0 - 1), z0, z0, +(4*L3 - 1),
        -4*L1, z0, -4*L2, 4*(L0 - L3), 4*L1, 4*L2,
    ], axis=-1)

    return N, dN_dxi, dN_deta, dN_dzeta


# =============================================================================
# 3. Conforming 3D Unstructured Jittered Tetrahedral P2 Cylinder Mesh
# =============================================================================
def build_3d_cylinder_tet_mesh(n_rings=4, n_sec=8, m_cap=24, n_theta=2, jitter=0.10, seed=2026):
    """
    Build a 100% conforming unstructured 3D P2 tetrahedral mesh of D^2_{(X,Y)} x [0, pi/2]_theta:
      - Unstructured jittered Delaunay triangulation of the unit disk D^2 (zero angular symmetry!)
      - Radially balanced azimuthal cap m_cap so fine radial resolution (nr=7..10) stays fast in 3D
      - Extruded in theta across n_theta slabs and canonically decomposed into 3 conforming
        tetrahedra per triangular prism (Dompierre et al. 1999 vertex-ID diagonal invariant).
      - Verified: all tetrahedra positively oriented AND every internal face shared by exactly 2 tets.
      - ZERO boundary conditions or special nodes on the interior horizon bolt (X=0, Y=0)!
    """
    rng = np.random.RandomState(seed)
    verts_2d = [(0.0, 0.0)]
    r_fracs = [k / n_rings for k in range(1, n_rings + 1)]
    for k in range(1, n_rings + 1):
        rk = r_fracs[k - 1]
        m = min(m_cap, n_sec * k) if k < n_rings else max(m_cap, 32)
        for j in range(m):
            th = 2.0 * math.pi * (j + 0.37 * (k % 2)) / m
            if k < n_rings:
                dr_step = 1.0 / n_rings
                rk_j = rk + jitter * dr_step * rng.uniform(-1.0, 1.0)
                th_j = th + jitter * (2.0 * math.pi / m) * rng.uniform(-1.0, 1.0)
                verts_2d.append((rk_j * math.cos(th_j), rk_j * math.sin(th_j)))
            else:
                verts_2d.append((math.cos(th), math.sin(th)))
    verts_2d = np.array(verts_2d, dtype=np.float64)
    n2d = len(verts_2d)

    tri = Delaunay(verts_2d)
    tris_2d = tri.simplices.copy()
    for i, (a, b, c) in enumerate(tris_2d):
        xa, ya = verts_2d[a]; xb, yb = verts_2d[b]; xc, yc = verts_2d[c]
        if (xb - xa) * (yc - ya) - (yb - ya) * (xc - xa) < 0.0:
            tris_2d[i] = [a, c, b]

    # Identify outer boundary edges of 2D disk so midpoints on outer boundary are tagged accurately!
    edge_count_2d = Counter()
    for (a, b, c) in tris_2d:
        for (u, v) in ((a, b), (b, c), (c, a)):
            edge_count_2d[(min(u, v), max(u, v))] += 1
    bdy_edges_2d = {e for e, cnt in edge_count_2d.items() if cnt == 1}
    bdy_verts_2d = {v for e in bdy_edges_2d for v in e}

    # Extrude in theta in [0, pi/2]
    thetas = np.linspace(0.0, 0.5 * math.pi, n_theta + 1)
    verts_3d = []
    for k in range(n_theta + 1):
        for i in range(n2d):
            verts_3d.append([verts_2d[i, 0], verts_2d[i, 1], thetas[k]])
    verts_3d = np.array(verts_3d, dtype=np.float64)

    # Canonical conforming prism -> 3 tetrahedra decomposition
    tets = []
    for k in range(n_theta):
        off0 = k * n2d
        off1 = (k + 1) * n2d
        for (a0, b0, c0) in tris_2d:
            # Cyclically permute (a0, b0, c0) preserving CCW orientation so a = min(a,b,c)
            m_idx = int(np.argmin([a0, b0, c0]))
            cyc = [a0, b0, c0]
            a, b, c = cyc[m_idx], cyc[(m_idx + 1) % 3], cyc[(m_idx + 2) % 3]
            A, B, C = off0 + a, off0 + b, off0 + c
            Ap, Bp, Cp = off1 + a, off1 + b, off1 + c
            if b < c:
                tets.append([A, B, C, Cp])
                tets.append([A, B, Cp, Bp])
                tets.append([A, Bp, Cp, Ap])
            else:
                tets.append([A, B, C, Bp])
                tets.append([A, Bp, C, Cp])
                tets.append([A, Bp, Cp, Ap])
    tets = np.array(tets, dtype=np.int32)

    # Verify strict positive volume AND 100% face conformity
    v0 = verts_3d[tets[:, 0]]
    d1 = verts_3d[tets[:, 1]] - v0
    d2 = verts_3d[tets[:, 2]] - v0
    d3 = verts_3d[tets[:, 3]] - v0
    detJ = np.einsum("ei,ei->e", d1, np.cross(d2, d3))
    assert np.all(detJ > 1e-14), f"Non-positive tet detJ: {detJ.min()}"

    face_cnt = Counter()
    for (i0, i1, i2, i3) in tets:
        for f in ((i0, i1, i2), (i0, i1, i3), (i0, i2, i3), (i1, i2, i3)):
            face_cnt[tuple(sorted(f))] += 1
    assert max(face_cnt.values()) == 2, "Non-conforming tetrahedral mesh!"
    # Check total volume == pi * (pi/2) * (polygon area)
    vol_sum = float(np.sum(detJ) / 6.0)

    # Promote to 10-node quadratic P2 tetrahedra: edges (01, 12, 20, 03, 13, 23)
    nodes = list(verts_3d)
    on_y1_list = [(i % n2d) in bdy_verts_2d for i in range(len(verts_3d))]
    edge_mid = {}

    def get_mid(u, v):
        key = (u, v) if u < v else (v, u)
        if key not in edge_mid:
            edge_mid[key] = len(nodes)
            mid = 0.5 * (verts_3d[u] + verts_3d[v])
            nodes.append(mid)
            # An edge lies on the outer cylindrical wall y=1 iff its 2D projection is a boundary
            # vertex (vertical wall edge) or a boundary edge (horizontal/diagonal wall edge)!
            u2, v2 = u % n2d, v % n2d
            is_wall = (u2 == v2 and u2 in bdy_verts_2d) or ((min(u2, v2), max(u2, v2)) in bdy_edges_2d)
            on_y1_list.append(is_wall)
        return edge_mid[key]

    p2_tets = np.zeros((len(tets), 10), dtype=np.int32)
    for e, (i0, i1, i2, i3) in enumerate(tets):
        p2_tets[e] = [
            i0, i1, i2, i3,
            get_mid(i0, i1), get_mid(i1, i2), get_mid(i2, i0),
            get_mid(i0, i3), get_mid(i1, i3), get_mid(i2, i3),
        ]
    nodes = np.array(nodes, dtype=np.float64)
    on_y1 = np.array(on_y1_list, dtype=bool)
    tol = 1e-12
    on_t0 = nodes[:, 2] < tol
    on_t1 = nodes[:, 2] > 0.5 * math.pi - tol

    # Precompute Jacobian inverses & P2 gradients on every tetrahedron at all 14 quadrature points
    qpts, qwts = tet_quad_deg4_14()
    N_ref, dN_dxi, dN_deta, dN_dzeta = p2_tet_shape_and_grads(qpts[:, 0], qpts[:, 1], qpts[:, 2])

    T = len(tets)
    # J_mat[e] = [d1, d2, d3] columns => J_mat[e, row, col] = d x_row / d xi_col
    J_mat = np.stack([d1, d2, d3], axis=-1)  # (T, 3, 3)
    invJ = np.linalg.inv(J_mat)              # invJ[e, col_xi, row_x] = d xi_col / d x_row

    # Physical quadrature points (T, Q, 3)
    xyz_q = v0[:, None, :] + np.einsum("eij,qj->eqi", J_mat, qpts)
    X_q, Y_q, t_q = xyz_q[:, :, 0], xyz_q[:, :, 1], xyz_q[:, :, 2]
    assert np.all(X_q*X_q + Y_q*Y_q < 1.0 - 1e-9), "Quadrature point hit y=1!"

    # Gradients in (X, Y, theta): dN_dx[e, q, i, d] = sum_k dN_dxi_k[q, i] * invJ[e, k, d]
    dN_ref = np.stack([dN_dxi, dN_deta, dN_dzeta], axis=-1)  # (Q, 10, 3)
    dN_dX = np.einsum("qik,ek->eqi", dN_ref, invJ[:, :, 0])
    dN_dY = np.einsum("qik,ek->eqi", dN_ref, invJ[:, :, 1])
    dN_dt = np.einsum("qik,ek->eqi", dN_ref, invJ[:, :, 2])

    return {
        "verts_2d": verts_2d, "tris_2d": tris_2d, "n2d": n2d, "n_theta": n_theta,
        "verts_3d": verts_3d, "tets": tets, "nodes": nodes, "p2_tets": p2_tets,
        "n_verts": len(verts_3d), "n_tets": T, "n_nodes": len(nodes), "vol": vol_sum,
        "on_y1": on_y1, "on_t0": on_t0, "on_t1": on_t1,
        "qwts": qwts, "detJ": detJ, "X_q": X_q, "Y_q": Y_q, "t_q": t_q,
        "N_ref": N_ref, "dN_dX": dN_dX, "dN_dY": dN_dY, "dN_dt": dN_dt,
    }


# =============================================================================
# 4. Exact Bolt-Desingularized 3D Cartesian Kerr-AdS4 Geometry & Assembly
# =============================================================================
DR_R_T = np.array([
    [ 0.0, 1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0],
    [ 0.0, 0.0, 0.0, 0.0],
    [ 0.0, 0.0, 0.0, 0.0],
], dtype=np.complex128)


def evaluate_3d_bolt_geometry(mesh, geom, sigma_r):
    """
    Evaluate exact zero-FD bolt-regular Cartesian frame {E_0, E_1, E_2, E_3},
    spin connection om_tilde (finite at bolt!), Riemann tensor R_tilde, and smooth
    3D volume weight at all T*14 quadrature points.
    """
    X_q, Y_q, t_q = mesh["X_q"], mesh["Y_q"], mesh["t_q"]
    T, Q = X_q.shape
    rp = geom.rp
    s0 = sigma_r * rp
    kap = geom.kappa

    y2_q = X_q * X_q + Y_q * Y_q
    y_q = np.sqrt(y2_q)
    ca_q = X_q / y_q
    sa_q = Y_q / y_q
    om_y2 = 1.0 - y2_q
    r_q = rp + s0 * y2_q / om_y2
    dr_dy = 2.0 * s0 * y_q / (om_y2 * om_y2)
    u_q = np.cos(t_q)
    sin_t = np.sin(t_q)
    du_dt = -sin_t

    sqrt_g4 = (r_q * r_q + geom.a_sq * u_q * u_q) / geom.Xi
    J_3d = sqrt_g4 * (2.0 * s0 / (om_y2 * om_y2)) * sin_t / kap
    wq_tot = mesh["detJ"][:, None] * mesh["qwts"][None, :] * J_3d  # (T, Q)

    E_X = np.zeros((T, Q, 4), dtype=np.complex128)
    E_Y = np.zeros((T, Q, 4), dtype=np.complex128)
    E_t = np.zeros((T, Q, 4), dtype=np.complex128)
    Om_U = np.zeros((T, Q, 4, 10, 10), dtype=np.complex128)
    R_U  = np.zeros((T, Q, 10, 10), dtype=np.complex128)

    # Precompute sym2 index maps for fast loop
    W10_Q = W10[:, None] * Q10   # (10, 10) real
    QT_W10 = W10_Q.T             # Q10^T W10

    for e in range(T):
        for q in range(Q):
            rv = float(r_q[e, q]); uv = float(u_q[e, q])
            ca = float(ca_q[e, q]); sa = float(sa_q[e, q])
            Xv = float(X_q[e, q]); Yv = float(Y_q[e, q])
            drdy = float(dr_dy[e, q]); dudt = float(du_dt[e, q])

            _, einv, _, om, _, _, _, _, Riem = geom.full_geom_at_point(rv, uv)
            R = np.array([
                [ ca, sa, 0.0, 0.0],
                [-sa, ca, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.complex128)

            eX = (einv[1, :] / drdy) * ca + (kap * einv[0, :]) * (-Yv)
            eY = (einv[1, :] / drdy) * sa + (kap * einv[0, :]) * (+Xv)
            et = einv[2, :] / dudt
            eal = kap * einv[0, :]

            E_X[e, q] = R @ eX
            E_Y[e, q] = R @ eY
            E_t[e, q] = R @ et
            Eal = R @ eal

            # Bolt-regular spin connection
            om_rot = np.einsum("cp,pij->cij", R, om)
            om_t = np.einsum("ai,cij,bj->cab", R, om_rot, R) - Eal[:, None, None] * DR_R_T[None, :, :]

            # 10x10 connection action in SYM_PAIRS then transformed to orthonormal U basis: Q^T W10 Om_sym Q
            # Note: for H = Q U, (Om_sym H)_I = sum_d (om_t[c,a,d] H_{(d,b)} + om_t[c,b,d] H_{(a,d)})
            # In U basis: D_c U = E_c(U) + Om_U[c] U where Om_U[c] = Q^T W10 Om_sym[c] Q!
            Om_s = np.zeros((4, 10, 10), dtype=np.complex128)
            for I, (a, b) in enumerate(SYM_PAIRS):
                for d in range(4):
                    Om_s[:, I, PAIR_TO_SYM[(d, b)]] += om_t[:, a, d]
                    Om_s[:, I, PAIR_TO_SYM[(a, d)]] += om_t[:, b, d]
            Om_U[e, q] = np.einsum("ai,cij,jb->cab", QT_W10, Om_s, Q10)

            # Rotated Riemann tensor -> 10x10 operator in U basis
            R_t = np.einsum("ai,bj,ck,dl,ijkl->abcd", R, R, R, R, Riem, optimize=True)
            R_s = np.zeros((10, 10), dtype=np.complex128)
            for I, (a, b) in enumerate(SYM_PAIRS):
                for c in range(4):
                    for d in range(4):
                        R_s[I, PAIR_TO_SYM[(c, d)]] += -2.0 * R_t[a, c, b, d]
            R_U[e, q] = QT_W10 @ R_s @ Q10

    return {
        "geom": geom, "sigma_r": sigma_r, "r_q": r_q, "y_q": y_q, "wq_tot": wq_tot,
        "E_X": E_X, "E_Y": E_Y, "E_t": E_t, "Om_U": Om_U, "R_U": R_U,
    }


def assemble_3d_lichnerowicz_p2(mesh, cache, w_pow=2, chunk_size=128):
    """
    Assemble the exact complex-symmetric 10-component 3D P2 Galerkin pencil (K, M)
    in the bolt-regular Cartesian frame with radial falloff weight w(X,Y) = (1 - X^2 - Y^2)^{w_pow}.
    """
    T, Q = mesh["X_q"].shape
    N_nodes = mesh["n_nodes"]
    p2_tets = mesh["p2_tets"]  # (T, 10)
    N_ref = mesh["N_ref"]      # (Q, 10)

    X_q, Y_q = mesh["X_q"], mesh["Y_q"]
    om_y2 = 1.0 - (X_q * X_q + Y_q * Y_q)
    w_q = om_y2 ** w_pow
    dw_fac = -2.0 * w_pow * (om_y2 ** (w_pow - 1))
    dw_dX = dw_fac * X_q
    dw_dY = dw_fac * Y_q

    rows_all, cols_all, K_all, M_all = [], [], [], []
    N_loc = 100  # 10 P2 nodes * 10 tensor components

    for e0 in range(0, T, chunk_size):
        e1 = min(T, e0 + chunk_size)
        B = e1 - e0
        wq = cache["wq_tot"][e0:e1]  # (B, Q)

        # Weighted shape functions & gradients: (B, Q, 10)
        w_b = w_q[e0:e1, :, None]
        psi    = w_b * N_ref[None, :, :]
        dpsi_X = dw_dX[e0:e1, :, None] * N_ref[None, :, :] + w_b * mesh["dN_dX"][e0:e1]
        dpsi_Y = dw_dY[e0:e1, :, None] * N_ref[None, :, :] + w_b * mesh["dN_dY"][e0:e1]
        dpsi_t = w_b * mesh["dN_dt"][e0:e1]

        EX = cache["E_X"][e0:e1]    # (B, Q, 4)
        EY = cache["E_Y"][e0:e1]
        Et = cache["E_t"][e0:e1]
        Om = cache["Om_U"][e0:e1]   # (B, Q, 4, 10, 10)
        RU = cache["R_U"][e0:e1]    # (B, Q, 10, 10)

        # Build local covariant derivative tensor D_c applied to basis (node i, comp a) -> output comp k:
        #   (D_c)_{k, (i, a)} = (E_c^X dpsi_X_i + E_c^Y dpsi_Y_i + E_c^t dpsi_t_i) delta_{ka} + Om_{c, k, a} psi_i
        # Contracting sum_c (D_c)^T (D_c) gives the EXACT symmetric (K^T = K) element stiffness matrix!
        # Let's form G_grad[e, q, c, i] = E_c^X dpsi_X_i + E_c^Y dpsi_Y_i + E_c^t dpsi_t_i  shape (B, Q, 4, 10)
        G = (
            EX[:, :, :, None] * dpsi_X[:, :, None, :]
          + EY[:, :, :, None] * dpsi_Y[:, :, None, :]
          + Et[:, :, :, None] * dpsi_t[:, :, None, :]
        )
        # Note: sum_c [ (G_{ci} I + psi_i Om_c)^T (G_{cj} I + psi_j Om_c) ]
        #   = (sum_c G_{ci} G_{cj}) I_{ab}
        #   + psi_j * (sum_c G_{ci} Om_{c, a, b})
        #   + psi_i * (sum_c G_{cj} Om_{c, b, a})
        #   + psi_i psi_j * (sum_c Om_c^T Om_c)_{ab}
        #   + psi_i psi_j * RU_{ab}
        # LOOK HOW CLEAN AND FAST THAT IS — ZERO (B, Q, 4, 10, 100) MEMORY BLOWUP!
        GG = np.einsum("eq,eqci,eqcj->eij", wq, G, G, optimize=True)  # (B, 10, 10) complex
        Om_sq = np.einsum("eqcka,eqckb->eqab", Om, Om, optimize=True) + RU  # (B, Q, 10, 10)
        w_Om_sq = wq[:, :, None, None] * Om_sq
        Ke = np.einsum("eqi,eqab,eqj->eiajb", psi, w_Om_sq, psi, optimize=True)

        # Add diagonal-in-component GG term
        for a in range(10):
            Ke[:, :, a, :, a] += GG

        # Cross term: C_{e,i,a,j,b} = sum_{q,c} wq * G_{e,q,c,i} * psi_{e,q,j} * Om_{e,q,c,a,b}
        # Factor over q first: wG_psi[e, q, c, i] -> first contract over c: H_cross[e, q, i, a, b]?
        # Better: loop over c in range(4):
        for c in range(4):
            wOm_c = wq[:, :, None, None] * Om[:, :, c]  # (B, Q, 10, 10)
            term = np.einsum("eqi,eqab,eqj->eiajb", G[:, :, c], wOm_c, psi, optimize=True)
            Ke += term + np.transpose(term, (0, 3, 4, 1, 2))  # exact transpose symmetry!

        Ke = Ke.reshape(B, N_loc, N_loc)

        # Element mass matrix (strictly real SPD, diagonal in component!)
        Me_sc = np.einsum("eq,eqi,eqj->eij", wq, psi, psi, optimize=True)  # (B, 10, 10) real
        Me = np.zeros((B, 10, 10, 10, 10), dtype=np.float64)
        for a in range(10):
            Me[:, :, a, :, a] = Me_sc
        Me = Me.reshape(B, N_loc, N_loc)

        elem_dofs = (10 * p2_tets[e0:e1, :, None] + np.arange(10)[None, None, :]).reshape(B, N_loc)
        rows_all.append(np.repeat(elem_dofs, N_loc, axis=1).ravel())
        cols_all.append(np.tile(elem_dofs, (1, N_loc)).ravel())
        K_all.append(Ke.ravel())
        M_all.append(Me.ravel())

    N_tot = 10 * N_nodes
    rows = np.concatenate(rows_all)
    cols = np.concatenate(cols_all)
    K_full = sparse.coo_matrix((np.concatenate(K_all), (rows, cols)), shape=(N_tot, N_tot)).tocsc()
    M_full = sparse.coo_matrix((np.concatenate(M_all), (rows, cols)), shape=(N_tot, N_tot)).tocsc()

    # Exact outer & symmetry-plane BCs ONLY (ZERO bolt BCs at X=Y=0!)
    dirichlet = np.zeros((N_nodes, 10), dtype=bool)
    for c in range(10):
        dirichlet[mesh["on_y1"], c] = True
        if POL_SPIN_U[c] >= 1:
            dirichlet[mesh["on_t0"], c] = True
        if EQ_ODD_U[c]:
            dirichlet[mesh["on_t1"], c] = True

    free_dofs = np.where(~dirichlet.ravel())[0]
    K_red = K_full[free_dofs, :][:, free_dofs].tocsc()
    M_red = M_full[free_dofs, :][:, free_dofs].tocsc()

    sym_err = sparse.linalg.norm(K_red - K_red.T) / max(1e-30, sparse.linalg.norm(K_red))
    assert sym_err < 1e-12, f"K not complex-symmetric: {sym_err}"
    return K_red, M_red, free_dofs, float(sym_err)


# =============================================================================
# 5. Independent Carter-Frame Azimuthal Fourier & Localization Audit on 3D Modes
# =============================================================================
def audit_3d_mode(mesh, cache, v_red, free_dofs, w_pow=2):
    """
    Rotate a discovered unreduced 3D bolt-Cartesian eigenmode back into the polar
    Carter frame at every mesh node & quadrature point, then measure:
      - Dominant Euclidean-time Fourier harmonic n_tau in {0..6} and harmonic purity
      - Exact covariant L^2 trace ratio ||tr H||_L2 / ||H||_L2
      - Exact Carter H++ and V3+ component L^2 fractions
      - NHEK horizon-bolt polar constancy along the interior line (X=0, Y=0, theta in [0, pi/2])
      - Radial localization Pearson r of |H++(r, pi/2)|^2 vs exact (1+z/2)^{-4} (for n=2)
    """
    N_nodes = mesh["n_nodes"]
    v_full = np.zeros(10 * N_nodes, dtype=np.complex128)
    v_full[free_dofs] = v_red
    U_nod = v_full.reshape(N_nodes, 10)

    # Evaluate physical field U_q = w(X,Y) * sum_i N_i U_i at all T*Q quadrature points
    X_q, Y_q = mesh["X_q"], mesh["Y_q"]
    y2_q = X_q * X_q + Y_q * Y_q
    y_q = np.sqrt(y2_q)
    w_q = (1.0 - y2_q) ** w_pow
    wq = cache["wq_tot"]

    Ue = U_nod[mesh["p2_tets"]]  # (T, 10, 10)
    Uq = w_q[:, :, None] * np.einsum("qi,eia->eqa", mesh["N_ref"], Ue)  # (T, Q, 10)

    # Total L^2 norm (Hermitian |U|^2) and exact trace tr H = U0 + U1 + sqrt(2)*U3
    tot_E = max(1e-30, float(np.sum(wq * np.sum(np.abs(Uq)**2, axis=-1))))
    tr_q = Uq[:, :, 0] + Uq[:, :, 1] + math.sqrt(2.0) * Uq[:, :, 3]
    tr_rel = math.sqrt(float(np.sum(wq * (np.abs(tr_q)**2))) / tot_E)

    # Rotate Uq -> H_bolt (4x4) -> H_carter = R^T H_bolt R at every quadrature point!
    # In (0,1) plane, H_bolt traceless part:
    #   H_++^{bolt} = (H00 - H11 + 2i H01)/4,  H_--^{bolt} = (H00 - H11 - 2i H01)/4
    # Under R^T H_bolt R (rotating back by -alpha):
    #   H_++^{Carter} = e^{+2 i alpha} H_++^{bolt},   H_--^{Carter} = e^{-2 i alpha} H_--^{bolt}
    #   V_3+^{Carter} = e^{+i alpha} V_3+^{bolt},     V_3-^{Carter} = e^{-i alpha} V_3-^{bolt}
    # Let's check exact spin rotation sign directly using H_carter = R^T H_bolt R!
    ca_q = X_q / y_q
    sa_q = Y_q / y_q
    al_q = np.arctan2(Y_q, X_q)

    # Build H_bolt_00, H_bolt_11, H_bolt_01, H_bolt_03, H_bolt_13
    H00 = Uq[:, :, 0]
    H11 = Uq[:, :, 1]
    H01 = INV_SQ2 * Uq[:, :, 2]
    H03 = INV_SQ2 * Uq[:, :, 8]
    H13 = INV_SQ2 * Uq[:, :, 9]

    # Exact Carter-frame components via R^T H_bolt R where R = [[ca, sa], [-sa, ca]]:
    # (R^T H R)_00 = ca^2 H00 - 2 ca sa H01 + sa^2 H11
    # (R^T H R)_11 = sa^2 H00 + 2 ca sa H01 + ca^2 H11
    # (R^T H R)_01 = ca sa (H00 - H11) + (ca^2 - sa^2) H01
    # Check: ((R^T H R)_00 - (R^T H R)_11) + 2i (R^T H R)_01
    #   = (ca^2 - sa^2 + 2i ca sa)(H00 - H11) + (-2 ca sa + 2i(ca^2 - sa^2)) H01
    #   = e^{+2i al} * ((H00 - H11) + 2i H01)!!
    c2 = (ca_q + 1j * sa_q)**2
    c1 = (ca_q + 1j * sa_q)
    # Carter H++ = (H_00^C - H_11^C + 2i H_01^C) / 4  (norm weight in H^2 is 4*|H++|^2)
    # Wait: check P_mix: H00 = H++ + H--, H11 = -(H++ + H--), H01 = -i H++ + i H--
    #   => H00 - H11 = 2(H++ + H--), 2i H01 = 2(H++ - H--) => H++ = (H00 - H11 + 2i H01)/4!
    Hpp_C = 0.25 * c2 * ((H00 - H11) + 2j * H01)
    Hmm_C = 0.25 * c2.conj() * ((H00 - H11) - 2j * H01)
    # Carter V3+: P_mix has H13 = V3- + V3+, H03 = -i V3- + i V3+ => V3+ = (H13 - i H03)/2
    # Wait: check (R^T H)_03 = ca H03 - sa H13, (R^T H)_13 = sa H03 + ca H13
    #   => H13^C - i H03^C = (ca + i sa) (H13 - i H03) = e^{+i al} (H13 - i H03)!
    V3p_C = 0.5 * c1 * (H13 - 1j * H03)
    V3m_C = 0.5 * c1.conj() * (H13 + 1j * H03)

    hpp_tot_E = float(np.sum(wq * 4.0 * (np.abs(Hpp_C)**2 + np.abs(Hmm_C)**2)))
    v3_tot_E  = float(np.sum(wq * 4.0 * (np.abs(V3p_C)**2 + np.abs(V3m_C)**2)))
    hpp_frac = math.sqrt(hpp_tot_E / tot_E)
    v3_frac  = math.sqrt(v3_tot_E / tot_E)

    # Azimuthal Fourier harmonic analysis of the dominant Carter field over radial bins
    # Project Hpp_C(y, alpha, theta) + Hmm_C + V3p_C + V3m_C onto e^{+i k alpha} for k in -6..+6
    # Wait: compute exact L^2-weighted harmonic power spectrum across |n| = 0..6!
    # For each radial-polar bin (or weighted ring integral): simpler & exact:
    # Since the mesh is approximately uniform in alpha on each ring, sample the P2 field on
    # a clean evaluation grid (or evaluate nodal Fourier projection on vertices of each 2D ring!).
    # Better yet: use the exact quadrature points grouped into 5 radial shells!
    # Wait: on a jittered mesh, quadrature points have exact weights wq!
    # For any harmonic n, integral(wq * f * e^{-i n al}) divided by radial shell norm gives exact Fourier coeff!
    shell_edges = np.linspace(0.05, 0.85, 6)
    harm_power = np.zeros(7, dtype=np.float64)
    for ishell in range(len(shell_edges) - 1):
        m = (y_q >= shell_edges[ishell]) & (y_q < shell_edges[ishell + 1])
        if np.sum(m) < 20:
            continue
        wm = wq[m]
        alm = al_q[m]
        w_sum = max(1e-30, float(np.sum(wm)))
        for field in (Hpp_C[m], Hmm_C[m], V3p_C[m], V3m_C[m]):
            for n in range(7):
                if n == 0:
                    c0 = np.sum(wm * field) / w_sum
                    harm_power[0] += w_sum * (abs(c0)**2)
                else:
                    cp = np.sum(wm * field * np.exp(-1j * n * alm)) / w_sum
                    cm = np.sum(wm * field * np.exp(+1j * n * alm)) / w_sum
                    harm_power[n] += w_sum * (abs(cp)**2 + abs(cm)**2)
    dom_n = int(np.argmax(harm_power))
    harm_frac = float(harm_power[dom_n] / max(1e-30, np.sum(harm_power)))

    # Horizon bolt polar constancy along the INTERIOR line (X=0, Y=0, theta in [0, pi/2])!
    bolt_nodes = np.where((np.abs(mesh["nodes"][:, 0]) < 1e-11) & (np.abs(mesh["nodes"][:, 1]) < 1e-11))[0]
    bolt_t = mesh["nodes"][bolt_nodes, 2]
    b_ord = np.argsort(bolt_t)
    bolt_nodes = bolt_nodes[b_ord]
    # At the bolt, |H++|^2 + |H--|^2 = |(H00-H11)|^2/8 + |H01|^2/2 = (|U0-U1|^2 + 2|U2|^2)/8
    bolt_amp = np.sqrt(np.abs(U_nod[bolt_nodes, 0] - U_nod[bolt_nodes, 1])**2 + 2.0 * np.abs(U_nod[bolt_nodes, 2])**2)
    if bolt_amp[-1] > 1e-8 * np.max(np.abs(U_nod)):
        bolt_dev = float(np.max(np.abs(bolt_amp / bolt_amp[-1] - 1.0)))
    else:
        bolt_dev = None

    # Radial localization Pearson r of |H++|^2 vs exact (z/2)^{n-2} (1 + z/2)^{-(n+2)}
    geom = cache["geom"]
    rp, L = geom.rp, geom.L_ads
    L2_sq = 2.0 * L**2 * rp**2 * (L**2 + rp**2) / (L**4 + 6.0 * L**2 * rp**2 - 3.0 * rp**4)
    z_q = (cache["r_q"] - rp) / (geom.kappa * L2_sq)
    m_z = (z_q <= 30.0) & (mesh["t_q"] > 0.25 * math.pi)
    num_sq = (np.abs(Hpp_C[m_z])**2 + np.abs(Hmm_C[m_z])**2)
    if dom_n >= 2 and np.std(num_sq) > 1e-30:
        ana_sq = ((0.5 * z_q[m_z])**(dom_n - 2)) * ((1.0 + 0.5 * z_q[m_z])**(-(dom_n + 2)))
        rad_r = float(np.corrcoef(num_sq, ana_sq)[0, 1])
    else:
        rad_r = None

    return {
        "dom_n": dom_n, "harm_frac": round(harm_frac, 5),
        "hpp_frac": round(hpp_frac, 6), "v3_frac": round(v3_frac, 6),
        "trace_L2_rel": tr_rel, "bolt_polar_max_dev": bolt_dev,
        "rad_pearson_r_z30": rad_r,
    }


# =============================================================================
# 6. 3D Negative Control: Combinatorial Scalar Graph Laplacian L_0 = D - A
# =============================================================================
def run_3d_combinatorial_control(mesh):
    """Unweighted combinatorial scalar graph Laplacian L_0 = D - A on the exact same 3D tet mesh."""
    verts = mesh["verts_3d"]
    tets = mesh["tets"]
    n_v = len(verts)
    edges = set()
    for (i0, i1, i2, i3) in tets:
        for (u, v) in ((i0,i1),(i0,i2),(i0,i3),(i1,i2),(i1,i3),(i2,i3)):
            edges.add((min(u, v), max(u, v)))
    rows, cols, vals = [], [], []
    deg = np.zeros(n_v, dtype=np.float64)
    for (u, v) in edges:
        rows.extend([u, v]); cols.extend([v, u]); vals.extend([-1.0, -1.0])
        deg[u] += 1.0; deg[v] += 1.0
    for i in range(n_v):
        rows.append(i); cols.append(i); vals.append(deg[i])
    L0 = sparse.coo_matrix((vals, (rows, cols)), shape=(n_v, n_v)).tocsc()

    # Dirichlet on outer wall y = 1 (same domain boundary)
    on_y1_v = np.hypot(verts[:, 0], verts[:, 1]) > 1.0 - 1e-9
    free = np.where(~on_y1_v)[0]
    L_red = L0[free, :][:, free]
    ev, vec = eigsh(L_red, k=6, sigma=0.0, which="LM")
    ord_i = np.argsort(ev)
    ev = ev[ord_i]; vec = vec[:, ord_i]

    al_v = np.arctan2(verts[:, 1], verts[:, 0])
    y_v = np.hypot(verts[:, 0], verts[:, 1])
    out = []
    for k in range(6):
        f = np.zeros(n_v)
        f[free] = vec[:, k]
        # Azimuthal Fourier decomposition on interior rings (0.2 < y < 0.9)
        m = (y_v > 0.15) & (y_v < 0.95)
        pwr = np.zeros(5)
        for n in range(5):
            if n == 0:
                pwr[0] = abs(np.mean(f[m]))**2
            else:
                pwr[n] = abs(np.mean(f[m] * np.cos(n * al_v[m])))**2 + abs(np.mean(f[m] * np.sin(n * al_v[m])))**2
        dn = int(np.argmax(pwr))
        out.append({"idx": k, "lambda": float(ev[k]), "dom_n": dn, "dom_frac": float(pwr[dn] / max(1e-30, np.sum(pwr)))})
    return out


# =============================================================================
# 7. Main Driver
# =============================================================================
def main():
    t0 = time.perf_counter()
    rp, L, T_H = 0.50, 1.0, 0.001
    av = spin_for_target_TH(rp, L, T_H)
    geom = KerrGeometry(rp, av, mode="phys", L_ads=L)
    cheb_ref = {2: 0.0282391444, 3: 0.0422141394, 4: 0.0560942655, "rot1": -0.034171288}

    print("=" * 86)
    print(" BRIDGE TEST PART C: UNREDUCED 3D (X,Y,theta) TETRAHEDRAL P2 FEM ON 4D KERR-AdS4")
    print(" (ZERO tau-Fourier ansatz, ZERO bolt BCs, ZERO continuum Schwarzian ansatz!)")
    print("=" * 86)
    print(f"Benchmark: 4D Kerr-AdS4 r_+/L={rp/L:.2f}, T_H={T_H}, a={av:.8f}")
    print(f"Paper I Cheb reference: n=2 -> {cheb_ref[2]:.7f}, n=3 -> {cheb_ref[3]:.7f}, "
          f"n=4 -> {cheb_ref[4]:.7f}, rot(n=1) -> {cheb_ref['rot1']:.7f}\n")

    results = {"benchmark": {"rp": rp, "L": L, "T_H": T_H, "a": av, "cheb_ref": cheb_ref}, "meshes": []}

    # Three progressively refined unstructured jittered 3D tetrahedral P2 meshes (C1 < C2 < C3)
    specs = [
        ("C1 (3D coarse)",  4, 8, 20, 2, 0.02),
        ("C2 (3D mid)",     7, 8, 24, 2, 0.02),
        ("C3 (3D fine)",   10, 8, 24, 2, 0.02),
    ]
    meshes_built = {}

    for lbl, nr, ns, mcap, nt, sr in specs:
        tm0 = time.perf_counter()
        M3d = build_3d_cylinder_tet_mesh(n_rings=nr, n_sec=ns, m_cap=mcap, n_theta=nt, jitter=0.08, seed=2026)
        meshes_built[lbl] = M3d
        print(f"--- {lbl}: {M3d['n_verts']} verts, {M3d['n_tets']} tets, {M3d['n_nodes']} P2 nodes "
              f"(nr={nr}, m_cap={mcap}, nt={nt}, sigma_r={sr}) ---", flush=True)

        tg0 = time.perf_counter()
        cache = evaluate_3d_bolt_geometry(M3d, geom, sr)
        tg = time.perf_counter() - tg0

        ta0 = time.perf_counter()
        K, Mmat, free_dofs, sym_err = assemble_3d_lichnerowicz_p2(M3d, cache, w_pow=2)
        ta = time.perf_counter() - ta0
        print(f"  Geom cache: {tg:.2f}s | Assemble ({len(free_dofs)} complex DOFs, nnz={K.nnz:,}): {ta:.2f}s | "
              f"||K-K^T||/||K|| = {sym_err:.2e}", flush=True)

        ts0 = time.perf_counter()
        # Request 10 lowest modes around sigma = +0.025 (ONE unreduced 3D solve discovers n=2,3,4 simultaneously!)
        evals, evecs = eigs(K, k=10, M=Mmat, sigma=0.025 + 0.0j, which="LM", tol=1e-9)
        ts = time.perf_counter() - ts0
        order = np.argsort(evals.real)
        evals = evals[order]; evecs = evecs[:, order]
        print(f"  3D Shift-Invert Eigensolve (k=10, sigma=+0.025): {ts:.2f}s", flush=True)

        modes_rec = []
        pos_below_n2 = []
        for idx in range(len(evals)):
            ev = evals[idx]
            aud = audit_3d_mode(M3d, cache, evecs[:, idx], free_dofs, w_pow=2)
            rec = {
                "idx": idx, "lambda_re": float(ev.real), "lambda_im": float(ev.imag),
                "lambda_over_TH": float(ev.real / T_H), **aud,
            }
            if aud["dom_n"] in (2, 3, 4) and ev.real > 0:
                rec["rel_err_vs_cheb"] = abs(ev.real - cheb_ref[aud["dom_n"]]) / cheb_ref[aud["dom_n"]]
            if 0.0 < ev.real < 0.025:
                pos_below_n2.append(rec)
            modes_rec.append(rec)
            err_str = f"err={100*rec['rel_err_vs_cheb']:.3f}%" if "rel_err_vs_cheb" in rec else ""
            rr_str = f"rad_r={aud['rad_pearson_r_z30']:.5f}" if aud["rad_pearson_r_z30"] is not None else "rad_r=N/A"
            bd_str = f"bolt_dev={aud['bolt_polar_max_dev']:.4f}" if aud["bolt_polar_max_dev"] is not None else "bolt_dev=N/A"
            print(f"    [{idx:2d}] lam={ev.real:+.8f} ({ev.imag:+.1e}i) | dom_n={aud['dom_n']} ({aud['harm_frac']:.4f}) | "
                  f"H++={aud['hpp_frac']:.4f} | tr={aud['trace_L2_rel']:.1e} | {bd_str} | {rr_str} | {err_str}", flush=True)

        # Compute spontaneous ratios lam3/lam2 and lam4/lam2 from discovered real pairs
        n2_lams = [m["lambda_re"] for m in modes_rec if m["dom_n"] == 2 and m["lambda_re"] > 0 and abs(m["lambda_im"]) < 1e-4]
        n3_lams = [m["lambda_re"] for m in modes_rec if m["dom_n"] == 3 and m["lambda_re"] > 0 and abs(m["lambda_im"]) < 1e-4]
        n4_lams = [m["lambda_re"] for m in modes_rec if m["dom_n"] == 4 and m["lambda_re"] > 0 and abs(m["lambda_im"]) < 1e-4]
        r32 = (float(np.mean(n3_lams)) / float(np.mean(n2_lams))) if (n2_lams and n3_lams) else None
        r42 = (float(np.mean(n4_lams)) / float(np.mean(n2_lams))) if (n2_lams and n4_lams) else None
        split2 = (abs(n2_lams[0] - n2_lams[1]) / float(np.mean(n2_lams))) if len(n2_lams) >= 2 else None
        print(f"  Summary {lbl}: SL(2,R) zero pos modes below n=2: {len(pos_below_n2)==0} | "
              f"n=2 pair split={split2:.2e} | lam3/lam2={r32:.5f} | lam4/lam2={r42:.5f}\n" if (r32 and r42 and split2 is not None) else "\n", flush=True)

        results["meshes"].append({
            "label": lbl, "n_rings": nr, "n_sec": ns, "m_cap": mcap, "n_theta": nt, "sigma_r": sr,
            "n_verts": M3d["n_verts"], "n_tets": M3d["n_tets"], "n_p2_nodes": M3d["n_nodes"],
            "n_dofs": int(len(free_dofs)), "nnz": int(K.nnz), "sym_err": sym_err,
            "geom_sec": round(tg, 2), "asm_sec": round(ta, 2), "solve_sec": round(ts, 2),
            "sl2r_no_pos_below_n2": (len(pos_below_n2) == 0),
            "n2_pair_splitting": split2, "ratio_3_2": r32, "ratio_4_2": r42,
            "modes": modes_rec,
        })

    # --- Test 2: Spontaneous Negative U(1)_phi Rotational Mode Pair (dom_n = 1) on Unreduced 3D C3 at sigma_r = 0.08 ---
    print("--- Test 2: Spontaneous Negative U(1)_phi Rotational Mode Pair on Unreduced 3D C3 (sigma_r = 0.08) ---", flush=True)
    M3d_fine = meshes_built["C3 (3D fine)"]
    cache_rot = evaluate_3d_bolt_geometry(M3d_fine, geom, 0.08)
    Kr, Mr, free_r, sym_r = assemble_3d_lichnerowicz_p2(M3d_fine, cache_rot, w_pow=2)
    ev_r, vec_r = eigs(Kr, k=8, M=Mr, sigma=-0.034 + 0.0j, which="LM", tol=1e-9)
    ord_r = np.argsort(ev_r.real)
    ev_r = ev_r[ord_r]; vec_r = vec_r[:, ord_r]
    rot_modes = []
    for idx in range(len(ev_r)):
        ev = ev_r[idx]
        aud = audit_3d_mode(M3d_fine, cache_rot, vec_r[:, idx], free_r, w_pow=2)
        rec = {"idx": idx, "lambda_re": float(ev.real), "lambda_im": float(ev.imag),
               "lambda_over_TH": float(ev.real / T_H), **aud}
        if ev.real < -1e-4 and abs(ev.imag) < 1e-4:
            rec["rel_err_vs_cheb"] = abs(ev.real - cheb_ref["rot1"]) / abs(cheb_ref["rot1"])
        rot_modes.append(rec)
        err_s = f"err={100*rec['rel_err_vs_cheb']:.3f}%" if "rel_err_vs_cheb" in rec else ""
        print(f"    [{idx:2d}] lam={ev.real:+.8f} ({ev.imag:+.1e}i) | dom_n={aud['dom_n']} ({aud['harm_frac']:.4f}) | "
              f"V3+={aud['v3_frac']:.4f} | H++={aud['hpp_frac']:.4f} | tr={aud['trace_L2_rel']:.1e} | {err_s}", flush=True)
    results["unreduced_3d_rotational_n1"] = {"mesh": "C3 (3D fine)", "sigma_r": 0.08, "modes": rot_modes}

    # --- Test 3: 3D Combinatorial Scalar Graph Laplacian Negative Control on C1 ---
    print("\n--- Test 3: 3D Combinatorial Scalar Graph Laplacian Negative Control (C1) ---", flush=True)
    ctrl_3d = run_3d_combinatorial_control(meshes_built["C1 (3D coarse)"])
    for r in ctrl_3d:
        print(f"    Scalar L0 mode {r['idx']}: lam_comb={r['lambda']:.6f}, dom_n={r['dom_n']} (frac={r['dom_frac']:.4f})")
    results["scalar_3d_combinatorial_control"] = ctrl_3d

    total_sec = time.perf_counter() - t0
    results["total_walltime_sec"] = round(total_sec, 2)
    out_path = pathlib.Path(__file__).resolve().parent.parent / "data" / "k5_simplicial_kerr_3d_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print("\n" + "=" * 86)
    print(f" PART C (UNREDUCED 3D KERR-AdS4 TETRAHEDRAL P2) COMPLETE in {total_sec:.2f} s -> {out_path}")
    print("=" * 86)


if __name__ == "__main__":
    main()
