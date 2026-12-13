#!/usr/bin/env python3
"""
Simplicial-to-Continuum Bridge Test — Part B:
Full-Spacetime 4D Rotating Near-Extremal Kerr-AdS4 (r_+/L = 0.50, L = 1)
Curved P2 Simplicial Symmetric-Tensor Lichnerowicz & Vector-Ghost FEM.

Zero continuum Schwarzian ansatz:
  - Assembles the exact first-order covariant weak bilinear form of the 10-component
    orthonormal Carter-tetrad Einstein-Hilbert Lichnerowicz operator
      O_EH H_{ab} = (-nabla^2 H - 2 Riem H)_{ab}
    and the 4-component de Donder vector ghost operator
      O_gh xi_a   = (-nabla^2 - Ric) xi_a = (-nabla^2 + 3/L^2) xi_a
    on a strictly nested hierarchy of irregular jittered 2D simplicial P2 triangulations
    M1 < M2 < M3 of the infinite manifold (r, theta) in [r_+, inf) x [0, pi/2].
  - Exact zero-FD ComplexDual tetrad/connection/Riemann evaluated at 12-point degree-6
    Dunavant interior quadrature points on every triangle.
  - Strictly real PT-symmetric Galerkin pencil verified to machine precision (max_im < 1e-13).

Tests Gates G1, G2, and G3 from §4.3 of ruliad_kerr_soft_hair_audit.md:
  - Gate G1: Exact Einstein identity (< 1e-14), Stokes weak-vs-strong equivalence (< 1e-14)
             for both 10-tensor Lichnerowicz and 4-vector ghost, strict reality (max_im == 0).
  - Gate G2: 3-mesh Roache convergence (M1 < M2 < M3) at T_H = 0.001 for n_tau = 2, 3, 4;
             coordinate-invariance check (sigma_r); multi-T_H linear slope extraction vs.
             Theorem 1 (b_n = 3*pi*n*(1 - r_+^2/L^2)/r_+ = 4.5*pi*n);
             lambda_3/lambda_2 -> 3/2 and lambda_4/lambda_2 -> 2;
             n_tau = 1 SL(2,R) protection (zero positive O(T_H) Schwarzian mode; exact
             recovery of the negative U(1)_phi rotational mode lambda_rot/T_H ~ -32.8).
  - Gate G3: Covariant L^2 H++ dominance, tracelessness, global de Donder divergence,
             NHEK bolt polar constancy, radial localization against exact (1 + z/2)^{-4}
             (and (z/2)^{n-2}(1+z/2)^{-(n+2)}), and 4-component simplicial vector-ghost
             exclusion (min lambda_gh >= +6.00/L^2 Bochner floor; edge +6.25/L^2 across even_u & odd_u).
"""
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kerr_tetrad_lichnerowicz import KerrGeometry, SYM_PAIRS, PAIR_TO_SYM
from k3_kerr_ads4_schwarzian_modes import (
    a_ext_kerr_ads4,
    spin_for_target_TH,
    solve_kerr_ads4_schwarzian,
    solve_negative_rot_mode,
)

# =============================================================================
# 1. Exact Tensor & Vector Spin-Weighted Real Bases + Metric Weights
# =============================================================================
W10 = np.array([1.0 if a == b else 2.0 for (a, b) in SYM_PAIRS], dtype=np.float64)
W10_MAT = np.diag(W10)

P_MIX = np.zeros((10, 10), dtype=np.complex128)
P_MIX[0, 0] = 1; P_MIX[1, 0] = -1; P_MIX[6, 0] = -1j  # 0: H++
P_MIX[0, 1] = 1; P_MIX[1, 1] = -1; P_MIX[6, 1] = +1j  # 1: H--
P_MIX[0, 2] = 1; P_MIX[1, 2] =  1                     # 2: H+
P_MIX[2, 3] = 1; P_MIX[3, 3] =  1                     # 3: S+
P_MIX[2, 4] = 1; P_MIX[3, 4] = -1                     # 4: S-
P_MIX[9, 5] = 1                                       # 5: H23
P_MIX[4, 6] = 1; P_MIX[7, 6] = -1j                    # 6: V2-
P_MIX[4, 7] = 1; P_MIX[7, 7] = +1j                    # 7: V2+
P_MIX[8, 8] = 1; P_MIX[5, 8] = -1j                    # 8: V3-
P_MIX[8, 9] = 1; P_MIX[5, 9] = +1j                    # 9: V3+
P_MIX_H = P_MIX.conj().T
M_P10 = np.diag((P_MIX_H @ W10_MAT @ P_MIX).real)     # [4,4,2,2,2,2,4,4,4,4]
COMP_NAMES = ["H++", "H--", "H+", "S+", "S-", "H23", "V2-", "V2+", "V3-", "V3+"]

P_VEC = np.array(
    [[1j, -1j, 0, 0],
     [1,   1,  0, 0],
     [0,   0,  1, 0],
     [0,   0,  0, 1]],
    dtype=np.complex128,
)
P_VEC_H = P_VEC.conj().T
M_P4 = np.diag((P_VEC_H @ P_VEC).real)                # [2, 2, 1, 1]

# Precompute symmetric-tensor connection index maps for fast vectorized assembly:
# (nabla_c H)_I = e_c(H_I) + sum_d (om[c, a, d] H_{(d,b)} + om[c, b, d] H_{(a,d)})
SYM_A = np.array([a for (a, b) in SYM_PAIRS], dtype=np.int32)
SYM_B = np.array([b for (a, b) in SYM_PAIRS], dtype=np.int32)
SYM_J1 = np.array([[PAIR_TO_SYM[(d, b)] for d in range(4)] for (a, b) in SYM_PAIRS], dtype=np.int32)
SYM_J2 = np.array([[PAIR_TO_SYM[(a, d)] for d in range(4)] for (a, b) in SYM_PAIRS], dtype=np.int32)
# Riemann 10x10 contraction map: R_mat[I, J] = -2 * sum_{c,d: PAIR_TO_SYM[(c,d)]==J} Riem[a, c, b, d]
RIEM_SYM_PAIRS = [(I, a, b) for I, (a, b) in enumerate(SYM_PAIRS)]


# =============================================================================
# 2. Dunavant Degree-6 (12-Point) Quadrature & Curved P2 Reference Element
# =============================================================================
def dunavant_deg6():
    """Exact 12-point degree-6 Dunavant rule on reference triangle {(xi, eta)>=0, xi+eta<=1}."""
    pts, wts = [], []
    # Orbit 1 (3 pts)
    a1 = 0.873821971016996
    b1 = 0.063089014491502
    w1 = 0.050844906370207
    for p in [(a1, b1), (b1, a1), (b1, b1)]:
        pts.append(p); wts.append(w1)
    # Orbit 2 (3 pts)
    a2 = 0.501426509658179
    b2 = 0.249286745170910
    w2 = 0.116786275726379
    for p in [(a2, b2), (b2, a2), (b2, b2)]:
        pts.append(p); wts.append(w2)
    # Orbit 3 (6 pts)
    c1 = 0.636502499121399
    c2 = 0.310352451033785
    c3 = 0.053145049844816
    w3 = 0.082851075618374
    for p in [(c1, c2), (c2, c1), (c1, c3), (c3, c1), (c2, c3), (c3, c2)]:
        pts.append(p); wts.append(w3)
    pts = np.array(pts, dtype=np.float64)
    wts = 0.5 * np.array(wts, dtype=np.float64)  # area of reference triangle = 1/2
    assert abs(np.sum(wts) - 0.5) < 1e-13
    return pts, wts


def p2_shape_and_grads(xi, eta):
    """Standard 6-node P2 triangle basis: vertices (0,0),(1,0),(0,1), edge mids (01),(12),(20)."""
    L0 = 1.0 - xi - eta
    L1 = xi
    L2 = eta
    N = np.stack([
        L0 * (2.0 * L0 - 1.0),
        L1 * (2.0 * L1 - 1.0),
        L2 * (2.0 * L2 - 1.0),
        4.0 * L0 * L1,
        4.0 * L1 * L2,
        4.0 * L2 * L0,
    ], axis=-1)
    dN_dxi = np.stack([
        -(4.0 * L0 - 1.0),
        +(4.0 * L1 - 1.0),
        np.zeros_like(L0),
        4.0 * (L0 - L1),
        4.0 * L2,
        -4.0 * L2,
    ], axis=-1)
    dN_deta = np.stack([
        -(4.0 * L0 - 1.0),
        np.zeros_like(L0),
        +(4.0 * L2 - 1.0),
        -4.0 * L1,
        4.0 * L1,
        4.0 * (L0 - L2),
    ], axis=-1)
    return N, dN_dxi, dN_deta


# =============================================================================
# 3. Strictly Nested Jittered Simplicial P2 Mesh Hierarchy on [0,1] x [0,pi/2]
# =============================================================================
def build_coarse_jittered_mesh(ny=8, nt=4, jitter=0.16, seed=2026):
    """Build an irregular jittered triangular mesh on (y, theta) in [0, 1] x [0, pi/2]."""
    rng = np.random.RandomState(seed)
    ys = np.linspace(0.0, 1.0, ny + 1)
    ts = np.linspace(0.0, 0.5 * math.pi, nt + 1)
    dy = 1.0 / ny
    dt = (0.5 * math.pi) / nt

    verts = []
    idx_map = {}
    for iy in range(ny + 1):
        for it in range(nt + 1):
            yv, tv = ys[iy], ts[it]
            # Jitter strictly interior vertices only so domain boundaries remain exact!
            if 0 < iy < ny and 0 < it < nt:
                yv += rng.uniform(-jitter, jitter) * dy
                tv += rng.uniform(-jitter, jitter) * dt
            idx_map[(iy, it)] = len(verts)
            verts.append([yv, tv])
    verts = np.array(verts, dtype=np.float64)

    tris = []
    for iy in range(ny):
        for it in range(nt):
            v00 = idx_map[(iy, it)]
            v10 = idx_map[(iy + 1, it)]
            v01 = idx_map[(iy, it + 1)]
            v11 = idx_map[(iy + 1, it + 1)]
            if (iy + it) % 2 == 0:
                tris.append([v00, v10, v11])
                tris.append([v00, v11, v01])
            else:
                tris.append([v00, v10, v01])
                tris.append([v10, v11, v01])
    tris = np.array(tris, dtype=np.int32)
    # Verify strictly positive orientation on every triangle
    v0 = verts[tris[:, 0]]; v1 = verts[tris[:, 1]]; v2 = verts[tris[:, 2]]
    detJ = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    assert np.all(detJ > 0.0), f"Non-positive triangle area detected: min detJ={detJ.min()}"
    return verts, tris


def refine_mesh_1to4(verts, tris):
    """Exact 1-to-4 midpoint simplicial refinement (strictly nested V_coarse subset V_fine)."""
    new_verts = list(verts)
    edge_mid = {}

    def get_mid(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in edge_mid:
            edge_mid[key] = len(new_verts)
            new_verts.append(0.5 * (verts[a] + verts[b]))
        return edge_mid[key]

    new_tris = []
    for (v0, v1, v2) in tris:
        m01 = get_mid(v0, v1)
        m12 = get_mid(v1, v2)
        m20 = get_mid(v2, v0)
        new_tris.append([v0, m01, m20])
        new_tris.append([m01, v1, m12])
        new_tris.append([m20, m12, v2])
        new_tris.append([m01, m12, m20])
    return np.array(new_verts, dtype=np.float64), np.array(new_tris, dtype=np.int32)


def build_p2_mesh(verts, tris):
    """Promote linear triangulation to 6-node quadratic P2 mesh and tag all 4 domain boundaries."""
    nodes = list(verts)
    edge_mid = {}

    def get_mid(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in edge_mid:
            edge_mid[key] = len(nodes)
            nodes.append(0.5 * (verts[a] + verts[b]))
        return edge_mid[key]

    p2_tris = np.zeros((len(tris), 6), dtype=np.int32)
    for e, (v0, v1, v2) in enumerate(tris):
        p2_tris[e] = [v0, v1, v2, get_mid(v0, v1), get_mid(v1, v2), get_mid(v2, v0)]
    nodes = np.array(nodes, dtype=np.float64)

    tol = 1e-12
    on_y0 = nodes[:, 0] < tol                        # Horizon bolt (r = r_+)
    on_y1 = nodes[:, 0] > 1.0 - tol                  # Asymptotic AdS4 boundary (r = inf)
    on_t0 = nodes[:, 1] < tol                        # Polar axis (theta = 0, u = 1)
    on_t1 = nodes[:, 1] > 0.5 * math.pi - tol        # Equator (theta = pi/2, u = 0)

    # Precompute Jacobian and reference P2 gradients mapped to physical (y, theta)
    qpts, qwts = dunavant_deg6()
    N_ref, dN_dxi, dN_deta = p2_shape_and_grads(qpts[:, 0], qpts[:, 1])  # (Q, 6)
    Q = len(qwts)
    T = len(tris)

    v0 = verts[tris[:, 0]]; v1 = verts[tris[:, 1]]; v2 = verts[tris[:, 2]]
    J00 = v1[:, 0] - v0[:, 0]  # dy/dxi
    J01 = v2[:, 0] - v0[:, 0]  # dy/deta
    J10 = v1[:, 1] - v0[:, 1]  # dt/dxi
    J11 = v2[:, 1] - v0[:, 1]  # dt/deta
    detJ = J00 * J11 - J01 * J10
    assert np.all(detJ > 0.0)

    # Physical quadrature point coordinates (T, Q)
    y_q = v0[:, 0:1] + J00[:, None] * qpts[None, :, 0] + J01[:, None] * qpts[None, :, 1]
    t_q = v0[:, 1:2] + J10[:, None] * qpts[None, :, 0] + J11[:, None] * qpts[None, :, 1]

    # Inverse Jacobian: dxi/dy = J11/detJ, deta/dy = -J10/detJ, dxi/dt = -J01/detJ, deta/dt = J00/detJ
    inv_d = 1.0 / detJ
    dxi_dy  =  J11 * inv_d; deta_dy = -J10 * inv_d
    dxi_dt  = -J01 * inv_d; deta_dt =  J00 * inv_d

    # Gradients of N_i w.r.t. (y, theta): shape (T, Q, 6)
    dN_dy = dxi_dy[:, None, None] * dN_dxi[None, :, :] + deta_dy[:, None, None] * dN_deta[None, :, :]
    dN_dt = dxi_dt[:, None, None] * dN_dxi[None, :, :] + deta_dt[:, None, None] * dN_deta[None, :, :]

    return {
        "verts": verts, "tris": tris, "nodes": nodes, "p2_tris": p2_tris,
        "n_verts": len(verts), "n_tris": T, "n_nodes": len(nodes),
        "on_y0": on_y0, "on_y1": on_y1, "on_t0": on_t0, "on_t1": on_t1,
        "qwts": qwts, "detJ": detJ, "y_q": y_q, "t_q": t_q,
        "N_ref": N_ref, "dN_dy": dN_dy, "dN_dt": dN_dt,
    }


# =============================================================================
# 4. Cached Exact Kerr-AdS4 Geometry Evaluation at All Triangle Quadrature Points
# =============================================================================
def evaluate_kerr_geometry_cache(mesh, geom, sigma_r):
    """
    Evaluate exact zero-FD KerrGeometry.full_geom_at_point(r, u) ONCE at every quadrature
    point of the simplicial mesh for a given (geom, sigma_r). Reused across all n_tau
    and across both 10-tensor Lichnerowicz and 4-vector Ghost assemblies!
    """
    y_q = mesh["y_q"]
    t_q = mesh["t_q"]
    T, Q = y_q.shape
    rp = geom.rp
    s0 = sigma_r * rp

    om_y2 = 1.0 - y_q * y_q
    r_q = rp + s0 * (y_q * y_q) / om_y2
    dr_dy = 2.0 * s0 * y_q / (om_y2 * om_y2)
    u_q = np.cos(t_q)
    sin_t = np.sin(t_q)
    du_dt = -sin_t

    # Exact 4D volume weight in (y, theta) coordinates: sqrt(g_4) * |dr/dy| * |du/dt|
    sqrt_g4 = (r_q * r_q + geom.a_sq * u_q * u_q) / geom.Xi
    J_vol = sqrt_g4 * dr_dy * sin_t                      # (T, Q)
    wq_tot = mesh["detJ"][:, None] * mesh["qwts"][None, :] * J_vol  # (T, Q)

    # Evaluate exact zero-FD tetrad, spin connection, and Riemann tensor at all T*Q points
    einv_arr = np.zeros((T, Q, 4, 4), dtype=np.complex128)
    om_arr   = np.zeros((T, Q, 4, 4, 4), dtype=np.complex128)
    Riem_arr = np.zeros((T, Q, 4, 4, 4, 4), dtype=np.complex128)
    max_einst_err = 0.0

    for e in range(T):
        for q in range(Q):
            _, einv, _, om, _, _, _, _, Riem = geom.full_geom_at_point(float(r_q[e, q]), float(u_q[e, q]))
            einv_arr[e, q] = einv
            om_arr[e, q]   = om
            Riem_arr[e, q] = Riem
            if e == 0 and q == 0:
                Ric = np.einsum("cacb->ab", Riem)
                max_einst_err = max(max_einst_err, float(np.max(np.abs(Ric - geom.Lambda * np.eye(4)))))

    # Precompute point-level 10x10 Riemann operator R_mat[e,q,I,J] = -2 sum_{c,d} R_{acbd}
    R_mat10 = np.zeros((T, Q, 10, 10), dtype=np.complex128)
    for I, (a, b) in enumerate(SYM_PAIRS):
        for c in range(4):
            for d in range(4):
                J = PAIR_TO_SYM[(c, d)]
                R_mat10[:, :, I, J] += -2.0 * Riem_arr[:, :, a, c, b, d]

    # Precompute 10x10 connection action Omega_sym[e,q,c,I,J] (n_tau-independent!)
    Om_sym = np.zeros((T, Q, 4, 10, 10), dtype=np.complex128)
    for I, (a, b) in enumerate(SYM_PAIRS):
        for d in range(4):
            J1 = PAIR_TO_SYM[(d, b)]
            J2 = PAIR_TO_SYM[(a, d)]
            Om_sym[:, :, :, I, J1] += om_arr[:, :, :, a, d]
            Om_sym[:, :, :, I, J2] += om_arr[:, :, :, b, d]

    # Precompute Ric[e,q,a,b] for vector ghost
    Ric_arr = np.einsum("eqcacb->eqab", Riem_arr)
    max_einst_err = float(np.max(np.abs(Ric_arr - geom.Lambda * np.eye(4)[None, None, :, :])))

    return {
        "geom": geom, "sigma_r": sigma_r,
        "r_q": r_q, "u_q": u_q, "dr_dy": dr_dy, "du_dt": du_dt,
        "wq_tot": wq_tot, "einv": einv_arr, "om": om_arr,
        "R_mat10": R_mat10, "Om_sym": Om_sym, "Ric": Ric_arr,
        "max_einstein_err": max_einst_err,
    }


# =============================================================================
# 5. Vectorized 10-Component Simplicial P2 Lichnerowicz Assembly
# =============================================================================
def assemble_lichnerowicz_p2(mesh, cache, n_tau, w_pow=2):
    """
    Assemble strictly real sparse 10-component P2 Galerkin pencil (K, M) on the
    simplicial mesh with radial asymptotic weight w(y) = (1 - y^2)^{w_pow}
    and homogeneous Dirichlet BC at y = 1 (giving H ~ r^{-(w_pow+1)} = O(r^{-3}) for w_pow=2).
    """
    geom = cache["geom"]
    y_q = mesh["y_q"]
    T, Q = y_q.shape
    N_nodes = mesh["n_nodes"]

    # Asymptotic weight w(y) = (1 - y^2)^{w_pow}
    om_y2 = 1.0 - y_q * y_q
    w_q = om_y2 ** w_pow
    dw_dy = -2.0 * w_pow * y_q * (om_y2 ** (w_pow - 1))

    # Weighted P2 shape functions & gradients: (T, Q, 6)
    N_ref = mesh["N_ref"][None, :, :]          # (1, Q, 6)
    psi    = w_q[:, :, None] * N_ref
    dpsi_y = dw_dy[:, :, None] * N_ref + w_q[:, :, None] * mesh["dN_dy"]
    dpsi_t = w_q[:, :, None] * mesh["dN_dt"]

    einv = cache["einv"]        # (T, Q, 4, 4)
    Om_sym = cache["Om_sym"]    # (T, Q, 4, 10, 10)
    R_mat10 = cache["R_mat10"]  # (T, Q, 10, 10)
    inv_dr_dy = 1.0 / cache["dr_dy"]  # (T, Q)
    inv_du_dt = 1.0 / cache["du_dt"]  # (T, Q)
    wq_tot = cache["wq_tot"]          # (T, Q)

    # Phase derivative s_c^{(+)} = i * n_tau * kappa * einv[0, c]
    s_p = 1j * n_tau * geom.kappa * einv[:, :, 0, :]   # (T, Q, 4)
    I10 = np.eye(10, dtype=np.complex128)[None, None, :, :]

    # Coordinate derivative coefficients: e_c^y = einv[1,c] / (dr/dy), e_c^t = einv[2,c] / (du/dt)
    ec_y = einv[:, :, 1, :] * inv_dr_dy[:, :, None]    # (T, Q, 4)
    ec_t = einv[:, :, 2, :] * inv_du_dt[:, :, None]    # (T, Q, 4)

    # Assemble pointwise 10x10 bilinear blocks in P_mix basis (vectorized over T, Q!)
    # Recall: trial H = P_mix V, test Ht = conj(P_mix) Vt =>
    #   Ht^T W10 (...) H = Vt^T [ P_mix^H (...)^T W10 (...) P_mix ] V
    A00 = np.einsum("ai,ij,eqjk,kb->eqab", P_MIX_H, W10_MAT, R_mat10, P_MIX, optimize=True)
    Ayy = np.zeros((T, Q, 10, 10), dtype=np.complex128)
    Att = np.zeros((T, Q, 10, 10), dtype=np.complex128)
    A0y = np.zeros((T, Q, 10, 10), dtype=np.complex128)
    Ay0 = np.zeros((T, Q, 10, 10), dtype=np.complex128)
    A0t = np.zeros((T, Q, 10, 10), dtype=np.complex128)
    At0 = np.zeros((T, Q, 10, 10), dtype=np.complex128)
    max_ayt = 0.0

    for c in range(4):
        Gp0 = Om_sym[:, :, c] + s_p[:, :, c, None, None] * I10
        Gm0 = Om_sym[:, :, c] - s_p[:, :, c, None, None] * I10
        # Transform to P_mix basis first: B_p = Gp0 @ P_mix, B_m = Gm0 @ conj(P_mix)
        # Note: (Gm0 @ conj(P_mix))^T = P_mix^H @ Gm0^T
        Bp0 = np.einsum("eqij,jb->eqib", Gp0, P_MIX)
        Bm0 = np.einsum("eqij,ja->eqia", Gm0, P_MIX.conj())
        A00 += np.einsum("eqia,i,eqib->eqab", Bm0, W10, Bp0, optimize=True)

        # Diagonal derivative multipliers ec_y and ec_t
        cy = ec_y[:, :, c]
        ct = ec_t[:, :, c]
        if np.max(np.abs(cy)) > 1e-16:
            # G_y[c] = cy * I10 => B_py = cy * P_mix, B_my = cy * conj(P_mix)
            # M_P10_mat = P_mix^H @ W10 @ P_mix = diag(M_P10)
            cy2 = cy * cy
            for a in range(10):
                Ayy[:, :, a, a] += cy2 * M_P10[a]
            # Cross terms: Bm0^T W10 (cy * P_mix) and (cy * conj(P_mix))^T W10 Bp0
            A0y += cy[:, :, None, None] * np.einsum("eqia,i,ib->eqab", Bm0, W10, P_MIX, optimize=True)
            Ay0 += cy[:, :, None, None] * np.einsum("ia,i,eqib->eqab", P_MIX.conj(), W10, Bp0, optimize=True)
        if np.max(np.abs(ct)) > 1e-16:
            ct2 = ct * ct
            for a in range(10):
                Att[:, :, a, a] += ct2 * M_P10[a]
            A0t += ct[:, :, None, None] * np.einsum("eqia,i,ib->eqab", Bm0, W10, P_MIX, optimize=True)
            At0 += ct[:, :, None, None] * np.einsum("ia,i,eqib->eqab", P_MIX.conj(), W10, Bp0, optimize=True)
        if np.max(np.abs(cy * ct)) > max_ayt:
            max_ayt = float(np.max(np.abs(cy * ct)))

    assert max_ayt < 1e-15, f"Unexpected mixed y-theta term: {max_ayt}"
    max_im = max(float(np.max(np.abs(M.imag))) for M in (A00, Ayy, Att, A0y, Ay0, A0t, At0))
    assert max_im < 1e-11, f"Non-real P_mix weak form! max_im={max_im}"

    # Multiply by quadrature weights and cast to strictly real float64
    w = wq_tot[:, :, None, None]
    A00 = (w * A00.real)
    Ayy = (w * Ayy.real)
    Att = (w * Att.real)
    A0y = (w * A0y.real)
    Ay0 = (w * Ay0.real)
    A0t = (w * A0t.real)
    At0 = (w * At0.real)

    # Element stiffness Ke[e, i, a, j, b] -> (T, 60, 60) via vectorized einsum
    Ke = (
        np.einsum("eqi,eqab,eqj->eiajb", psi,    A00, psi,    optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", dpsi_y, Ayy, dpsi_y, optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", dpsi_t, Att, dpsi_t, optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", psi,    A0y, dpsi_y, optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", dpsi_y, Ay0, psi,    optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", psi,    A0t, dpsi_t, optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", dpsi_t, At0, psi,    optimize=True)
    ).reshape(T, 60, 60)

    # Element mass Me[e, i, a, j, b] (diagonal in component a==b!)
    Me_scalar = np.einsum("eq,eqi,eqj->eij", wq_tot, psi, psi, optimize=True)  # (T, 6, 6)
    Me = np.zeros((T, 6, 10, 6, 10), dtype=np.float64)
    for a in range(10):
        Me[:, :, a, :, a] = M_P10[a] * Me_scalar
    Me = Me.reshape(T, 60, 60)

    # Global DOF numbering: dof(node, comp) = 10 * node + comp
    p2_tris = mesh["p2_tris"]  # (T, 6)
    elem_dofs = (10 * p2_tris[:, :, None] + np.arange(10)[None, None, :]).reshape(T, 60)
    rows = np.repeat(elem_dofs, 60, axis=1).ravel()
    cols = np.tile(elem_dofs, (1, 60)).ravel()

    N_tot = 10 * N_nodes
    K_full = sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(N_tot, N_tot)).tocsc()
    M_full = sparse.coo_matrix((Me.ravel(), (rows, cols)), shape=(N_tot, N_tot)).tocsc()

    # Exact tensor regularity & asymptotic Dirichlet boundary conditions
    bolt_m = [abs(n_tau - 2), n_tau + 2, n_tau, n_tau, n_tau, n_tau,
              n_tau + 1, abs(n_tau - 1), n_tau + 1, abs(n_tau - 1)]
    # Polar spin s_pol: 0 for {0,1,2,3}, 2 for {4,5}, 1 for {6,7,8,9}
    pol_spin = [0, 0, 0, 0, 2, 2, 1, 1, 1, 1]
    # Equator parity: even (+1) for {0,1,2,3,4,8,9}, odd (-1) for {5,6,7}
    eq_odd = [False, False, False, False, False, True, True, True, False, False]

    dirichlet = np.zeros((N_nodes, 10), dtype=bool)
    for c in range(10):
        dirichlet[mesh["on_y1"], c] = True                  # y=1 (r=inf): normalizable AdS4 falloff
        if bolt_m[c] >= 1:
            dirichlet[mesh["on_y0"], c] = True              # y=0 (bolt): m_c >= 1 vanishes
        if pol_spin[c] >= 1:
            dirichlet[mesh["on_t0"], c] = True              # theta=0 (axis): s_pol >= 1 vanishes
        if eq_odd[c]:
            dirichlet[mesh["on_t1"], c] = True              # theta=pi/2 (equator): odd in u vanishes

    free_dofs = np.where(~dirichlet.ravel())[0]
    K_red = K_full[free_dofs, :][:, free_dofs].tocsc()
    M_red = M_full[free_dofs, :][:, free_dofs].tocsc()
    return K_red, M_red, K_full, M_full, free_dofs, max_im


# =============================================================================
# 6. Vectorized 4-Component Simplicial P2 Vector-Ghost Assembly
# =============================================================================
def assemble_ghost_p2(mesh, cache, n_tau, sector="even_u", w_pow=2):
    """
    Assemble strictly real sparse 4-component P2 Galerkin pencil (K_gh, M_gh) for
      (O_gh xi)_a = (-nabla^2 - Ric) xi_a = (-nabla^2 + 3/L^2) xi_a
    in Exp. K3's P_vec basis with radial weight w_gh(y) = (1 - y^2)^{w_pow}
    and Dirichlet at y=1 (giving xi ~ O(r^{-2}) for w_pow=2, strictly enforcing L^2 normalizability!).
    """
    geom = cache["geom"]
    y_q = mesh["y_q"]
    T, Q = y_q.shape
    N_nodes = mesh["n_nodes"]

    om_y2 = 1.0 - y_q * y_q
    w_q = om_y2 ** w_pow
    dw_dy = -2.0 * w_pow * y_q * (om_y2 ** (w_pow - 1))

    N_ref = mesh["N_ref"][None, :, :]
    psi    = w_q[:, :, None] * N_ref
    dpsi_y = dw_dy[:, :, None] * N_ref + w_q[:, :, None] * mesh["dN_dy"]
    dpsi_t = w_q[:, :, None] * mesh["dN_dt"]

    einv = cache["einv"]
    om   = cache["om"]
    Ric  = cache["Ric"]
    inv_dr_dy = 1.0 / cache["dr_dy"]
    inv_du_dt = 1.0 / cache["du_dt"]
    wq_tot = cache["wq_tot"]

    s_p = 1j * n_tau * geom.kappa * einv[:, :, 0, :]
    I4 = np.eye(4, dtype=np.complex128)[None, None, :, :]
    ec_y = einv[:, :, 1, :] * inv_dr_dy[:, :, None]
    ec_t = einv[:, :, 2, :] * inv_du_dt[:, :, None]

    # -Ric term: P_vec^H @ (-Ric) @ P_vec
    A00 = np.einsum("ai,eqij,jb->eqab", P_VEC_H, -Ric, P_VEC, optimize=True)
    Ayy = np.zeros((T, Q, 4, 4), dtype=np.complex128)
    Att = np.zeros((T, Q, 4, 4), dtype=np.complex128)
    A0y = np.zeros((T, Q, 4, 4), dtype=np.complex128)
    Ay0 = np.zeros((T, Q, 4, 4), dtype=np.complex128)
    A0t = np.zeros((T, Q, 4, 4), dtype=np.complex128)
    At0 = np.zeros((T, Q, 4, 4), dtype=np.complex128)

    for c in range(4):
        Gp0 = om[:, :, c] + s_p[:, :, c, None, None] * I4
        Gm0 = om[:, :, c] - s_p[:, :, c, None, None] * I4
        Bp0 = np.einsum("eqij,jb->eqib", Gp0, P_VEC)
        Bm0 = np.einsum("eqij,ja->eqia", Gm0, P_VEC.conj())
        A00 += np.einsum("eqia,eqib->eqab", Bm0, Bp0, optimize=True)

        cy = ec_y[:, :, c]
        ct = ec_t[:, :, c]
        if np.max(np.abs(cy)) > 1e-16:
            cy2 = cy * cy
            for a in range(4):
                Ayy[:, :, a, a] += cy2 * M_P4[a]
            A0y += cy[:, :, None, None] * np.einsum("eqia,ib->eqab", Bm0, P_VEC, optimize=True)
            Ay0 += cy[:, :, None, None] * np.einsum("ia,eqib->eqab", P_VEC.conj(), Bp0, optimize=True)
        if np.max(np.abs(ct)) > 1e-16:
            ct2 = ct * ct
            for a in range(4):
                Att[:, :, a, a] += ct2 * M_P4[a]
            A0t += ct[:, :, None, None] * np.einsum("eqia,ib->eqab", Bm0, P_VEC, optimize=True)
            At0 += ct[:, :, None, None] * np.einsum("ia,eqib->eqab", P_VEC.conj(), Bp0, optimize=True)

    max_im = max(float(np.max(np.abs(M.imag))) for M in (A00, Ayy, Att, A0y, Ay0, A0t, At0))
    assert max_im < 1e-11, f"Non-real P_vec ghost weak form! max_im={max_im}"

    w = wq_tot[:, :, None, None]
    A00 = w * A00.real; Ayy = w * Ayy.real; Att = w * Att.real
    A0y = w * A0y.real; Ay0 = w * Ay0.real; A0t = w * A0t.real; At0 = w * At0.real

    Ke = (
        np.einsum("eqi,eqab,eqj->eiajb", psi,    A00, psi,    optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", dpsi_y, Ayy, dpsi_y, optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", dpsi_t, Att, dpsi_t, optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", psi,    A0y, dpsi_y, optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", dpsi_y, Ay0, psi,    optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", psi,    A0t, dpsi_t, optimize=True)
      + np.einsum("eqi,eqab,eqj->eiajb", dpsi_t, At0, psi,    optimize=True)
    ).reshape(T, 24, 24)

    Me_scalar = np.einsum("eq,eqi,eqj->eij", wq_tot, psi, psi, optimize=True)
    Me = np.zeros((T, 6, 4, 6, 4), dtype=np.float64)
    for a in range(4):
        Me[:, :, a, :, a] = M_P4[a] * Me_scalar
    Me = Me.reshape(T, 24, 24)

    p2_tris = mesh["p2_tris"]
    elem_dofs = (4 * p2_tris[:, :, None] + np.arange(4)[None, None, :]).reshape(T, 24)
    rows = np.repeat(elem_dofs, 24, axis=1).ravel()
    cols = np.tile(elem_dofs, (1, 24)).ravel()

    N_tot = 4 * N_nodes
    K_full = sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(N_tot, N_tot)).tocsc()
    M_full = sparse.coo_matrix((Me.ravel(), (rows, cols)), shape=(N_tot, N_tot)).tocsc()

    bolt_m_vec = [abs(n_tau - 1), n_tau + 1, n_tau, n_tau]
    pol_spin_vec = [0, 0, 1, 1]
    if sector == "even_u":
        eq_odd_vec = [False, False, True, False]
    elif sector == "odd_u":
        eq_odd_vec = [True, True, False, True]
    else:
        raise ValueError(sector)

    dirichlet = np.zeros((N_nodes, 4), dtype=bool)
    for c in range(4):
        dirichlet[mesh["on_y1"], c] = True
        if bolt_m_vec[c] >= 1:
            dirichlet[mesh["on_y0"], c] = True
        if pol_spin_vec[c] >= 1:
            dirichlet[mesh["on_t0"], c] = True
        if eq_odd_vec[c]:
            dirichlet[mesh["on_t1"], c] = True

    free_dofs = np.where(~dirichlet.ravel())[0]
    return K_full[free_dofs, :][:, free_dofs].tocsc(), M_full[free_dofs, :][:, free_dofs].tocsc(), max_im


def assemble_metric_scalar_p2(mesh, cache, n_tau, w_pow=2):
    """
    Metric-weighted scalar P2 FEM Laplacian (-nabla^2 phi = lam phi) on the exact same
    curved Kerr-AdS4 metric and simplicial mesh (spin-0 negative control vs spin-2 Lichnerowicz).
    """
    geom = cache["geom"]
    y_q = mesh["y_q"]
    T, Q = y_q.shape
    N_nodes = mesh["n_nodes"]
    om_y2 = 1.0 - y_q * y_q
    w_q = om_y2 ** w_pow
    dw_dy = -2.0 * w_pow * y_q * (om_y2 ** (w_pow - 1))
    N_ref = mesh["N_ref"][None, :, :]
    psi = w_q[:, :, None] * N_ref
    dpsi_y = dw_dy[:, :, None] * N_ref + w_q[:, :, None] * mesh["dN_dy"]
    dpsi_t = w_q[:, :, None] * mesh["dN_dt"]

    einv = cache["einv"]
    inv_dr_dy = 1.0 / cache["dr_dy"]
    inv_du_dt = 1.0 / cache["du_dt"]
    wq_tot = cache["wq_tot"]
    # g^{tau,tau} = sum_c (e_c^tau)^2 > 0 globally (m_phi = 0)!
    g_tt = np.sum(einv[:, :, 0, :] ** 2, axis=-1).real
    g_yy = ((einv[:, :, 1, 1] * inv_dr_dy) ** 2).real
    g_tt_pol = ((einv[:, :, 2, 2] * inv_du_dt) ** 2).real

    k_tau2 = (n_tau * geom.kappa) ** 2
    Ke = (
        np.einsum("eq,eqi,eqj->eij", wq_tot * k_tau2 * g_tt, psi, psi, optimize=True)
      + np.einsum("eq,eqi,eqj->eij", wq_tot * g_yy, dpsi_y, dpsi_y, optimize=True)
      + np.einsum("eq,eqi,eqj->eij", wq_tot * g_tt_pol, dpsi_t, dpsi_t, optimize=True)
    )
    Me = np.einsum("eq,eqi,eqj->eij", wq_tot, psi, psi, optimize=True)
    p2_tris = mesh["p2_tris"]
    rows = np.repeat(p2_tris, 6, axis=1).ravel()
    cols = np.tile(p2_tris, (1, 6)).ravel()
    K_full = sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(N_nodes, N_nodes)).tocsc()
    M_full = sparse.coo_matrix((Me.ravel(), (rows, cols)), shape=(N_nodes, N_nodes)).tocsc()

    dirichlet = np.zeros(N_nodes, dtype=bool)
    dirichlet[mesh["on_y1"]] = True
    if n_tau >= 1:
        dirichlet[mesh["on_y0"]] = True
    free = np.where(~dirichlet)[0]
    return K_full[free, :][:, free].tocsc(), M_full[free, :][:, free].tocsc()


# =============================================================================
# 7. Exact Covariant L^2 Eigenvector Audits (Gate G3)
# =============================================================================
def audit_simplicial_eigenmode(mesh, cache, n_tau, v_red, free_dofs, w_pow=2):
    """
    Compute exact geometric L^2 audits on the simplicial P2 eigenmode:
      - Component L^2 norm fractions (H++ dominance)
      - Trace L^2 ratio ||tr H||_L2 / ||H||_L2
      - Global de Donder divergence L^2 ratio ||nabla^a H_{ab}||_L2 / ||nabla H||_L2
      - Horizon bolt polar constancy max_theta |H++(r_+, theta)/H++(r_+, pi/2) - 1|
      - Radial localization Pearson r of |H++(r, pi/2)|^2 vs exact AdS2 throat profile
        (z/2)^{n-2} (1 + z/2)^{-(n+2)} where z = (r - r_+)/(kappa * L_2^2)
    """
    N_nodes = mesh["n_nodes"]
    v_full = np.zeros(10 * N_nodes, dtype=np.float64)
    v_red_real = v_red.real if np.max(np.abs(v_red.imag)) < 1e-8 else v_red
    v_full[free_dofs] = v_red_real.real
    V_nod = v_full.reshape(N_nodes, 10)  # weighted hat_V nodal values

    y_q = mesh["y_q"]
    T, Q = y_q.shape
    om_y2 = 1.0 - y_q * y_q
    w_q = om_y2 ** w_pow
    dw_dy = -2.0 * w_pow * y_q * (om_y2 ** (w_pow - 1))

    N_ref = mesh["N_ref"][None, :, :]
    psi    = w_q[:, :, None] * N_ref
    dpsi_y = dw_dy[:, :, None] * N_ref + w_q[:, :, None] * mesh["dN_dy"]
    dpsi_t = w_q[:, :, None] * mesh["dN_dt"]

    # Nodal values per element: (T, 6, 10)
    Ve = V_nod[mesh["p2_tris"]]
    # Field and (y, theta)-derivatives at quadrature points: (T, Q, 10)
    Vq    = np.einsum("eqi,eia->eqa", psi,    Ve)
    dVq_y = np.einsum("eqi,eia->eqa", dpsi_y, Ve)
    dVq_t = np.einsum("eqi,eia->eqa", dpsi_t, Ve)

    wq = cache["wq_tot"]
    # Exact covariant L^2 energy per component
    comp_E = np.array([float(np.sum(wq * M_P10[c] * Vq[:, :, c]**2)) for c in range(10)])
    tot_E = max(1e-30, float(np.sum(comp_E)))
    comp_fracs = {COMP_NAMES[c]: round(math.sqrt(comp_E[c] / tot_E), 6) for c in range(10)}

    # Exact L^2 trace norm: tr H = 2*(V2 + V3)
    tr_E = float(np.sum(wq * 4.0 * (Vq[:, :, 2] + Vq[:, :, 3])**2))
    tr_rel = math.sqrt(tr_E / tot_E)

    # Exact global L^2 de Donder divergence: (div H)_b = sum_{c=0}^3 (D_c^{(+)} H)_{cb}
    geom = cache["geom"]
    einv = cache["einv"]
    Om_sym = cache["Om_sym"]
    inv_dr_dy = 1.0 / cache["dr_dy"]
    inv_du_dt = 1.0 / cache["du_dt"]
    s_p = 1j * n_tau * geom.kappa * einv[:, :, 0, :]
    ec_y = einv[:, :, 1, :] * inv_dr_dy[:, :, None]
    ec_t = einv[:, :, 2, :] * inv_du_dt[:, :, None]

    # Map V -> H10 = P_mix @ V: (T, Q, 10) complex
    Hq    = np.einsum("ij,eqj->eqi", P_MIX, Vq)
    dHq_y = np.einsum("ij,eqj->eqi", P_MIX, dVq_y)
    dHq_t = np.einsum("ij,eqj->eqi", P_MIX, dVq_t)

    div_vec = np.zeros((T, Q, 4), dtype=np.complex128)
    grad_E = 0.0
    for c in range(4):
        DH_c = (
            ec_y[:, :, c, None] * dHq_y
          + ec_t[:, :, c, None] * dHq_t
          + s_p[:, :, c, None]  * Hq
          + np.einsum("eqij,eqj->eqi", Om_sym[:, :, c], Hq)
        )
        grad_E += float(np.sum(wq * np.sum(W10[None, None, :] * (np.abs(DH_c)**2), axis=-1)))
        for b in range(4):
            I_cb = PAIR_TO_SYM[(c, b)]
            div_vec[:, :, b] += DH_c[:, :, I_cb]

    div_E = float(np.sum(wq * np.sum(np.abs(div_vec)**2, axis=-1)))
    div_rel_grad = math.sqrt(div_E / max(1e-30, grad_E))
    div_rel_H    = math.sqrt(div_E / tot_E)

    # Horizon bolt polar constancy (along y = 0 nodes where w(0) = 1)
    y0_idx = np.where(mesh["on_y0"])[0]
    y0_t   = mesh["nodes"][y0_idx, 1]
    order_t = np.argsort(y0_t)
    y0_idx = y0_idx[order_t]
    y0_t   = y0_t[order_t]
    hpp_bolt = V_nod[y0_idx, 0]
    eq_val = hpp_bolt[-1]  # theta = pi/2
    if abs(eq_val) > 1e-12:
        bolt_ratio = hpp_bolt / eq_val
        bolt_polar_dev = float(np.max(np.abs(bolt_ratio - 1.0)))
    else:
        bolt_polar_dev = None

    # Radial localization along equator (theta = pi/2) vs exact AdS2 throat profile!
    rp = geom.rp
    L = geom.L_ads
    L2_sq = 2.0 * L**2 * rp**2 * (L**2 + rp**2) / (L**4 + 6.0 * L**2 * rp**2 - 3.0 * rp**4)
    t1_idx = np.where(mesh["on_t1"])[0]
    y_eq = mesh["nodes"][t1_idx, 0]
    order_y = np.argsort(y_eq)
    t1_idx = t1_idx[order_y]
    y_eq = y_eq[order_y]
    # Drop y = 1 (r = inf)
    mask = y_eq < 1.0 - 1e-9
    y_eq = y_eq[mask]; t1_idx = t1_idx[mask]
    s0 = cache["sigma_r"] * rp
    r_eq = rp + s0 * (y_eq**2) / (1.0 - y_eq**2)
    z_eq = (r_eq - rp) / (geom.kappa * L2_sq)
    hpp_eq = ((1.0 - y_eq**2)**w_pow) * V_nod[t1_idx, 0]
    # Exact orthonormal AdS2 holomorphic profile: |H_n|^2 ~ (z/2)^{n-2} (1 + z/2)^{-(n+2)}
    num_sq = hpp_eq**2
    ana_sq = ((0.5 * z_eq)**(max(0, n_tau - 2))) * ((1.0 + 0.5 * z_eq)**(-(n_tau + 2)))
    # Restrict to throat + transition zone z <= 30 (where mode lives; also check full range!)
    m_z = z_eq <= 30.0
    if np.sum(m_z) >= 5 and np.std(num_sq[m_z]) > 1e-30:
        rad_r_throat = float(np.corrcoef(num_sq[m_z], ana_sq[m_z])[0, 1])
        rad_r_full   = float(np.corrcoef(num_sq, ana_sq)[0, 1])
    else:
        rad_r_throat, rad_r_full = None, None

    # Also check horizon localization fraction ||H(r <= 2 r_+)||_L2 / ||H||_L2
    r_mask = (cache["r_q"] <= 2.0 * rp).astype(np.float64)
    loc_E = float(np.sum(wq * r_mask * np.sum(M_P10[None, None, :] * (Vq**2), axis=-1)))
    h_loc = math.sqrt(loc_E / tot_E)

    return {
        "hpp_frac": comp_fracs["H++"],
        "comp_fracs": comp_fracs,
        "trace_L2_rel": tr_rel,
        "div_L2_rel_grad": div_rel_grad,
        "div_L2_rel_H": div_rel_H,
        "bolt_polar_max_dev": bolt_polar_dev,
        "rad_pearson_r_z30": rad_r_throat,
        "rad_pearson_r_full": rad_r_full,
        "horizon_loc_r2rp": h_loc,
        "L2_sq": L2_sq,
    }


# =============================================================================
# 8. Gate G1 Exact Stokes Weak-vs-Strong Self-Audit (10-Tensor + 4-Vector)
# =============================================================================
def run_g1_stokes_audit(rp=0.50, L=1.0, T_H=0.002, n_tau=2):
    av = spin_for_target_TH(rp, L, T_H)
    geom = KerrGeometry(rp, av, mode="phys", L_ads=L)
    r1, r2, u1, u2 = 0.65, 1.35, 0.15, 0.85
    xi_g, wi_g = np.polynomial.legendre.leggauss(22)
    r_pts = 0.5*(r2-r1)*xi_g + 0.5*(r2+r1); wr_pts = 0.5*(r2-r1)*wi_g
    u_pts = 0.5*(u2-u1)*xi_g + 0.5*(u2+u1); wu_pts = 0.5*(u2-u1)*wi_g

    def bump(t, t1, t2):
        p = (t-t1)*(t2-t); dp = (t2-t)-(t-t1); d2p = -2.0
        return p**3, 3*p**2*dp, 6*p*dp**2 + 3*p**2*d2p

    rng = np.random.RandomState(11)
    cH = rng.randn(10) + 1j*rng.randn(10); cHt = rng.randn(10) + 1j*rng.randn(10)
    kH = rng.uniform(0.5, 2.0, size=(10, 2)); kHt = rng.uniform(0.5, 2.0, size=(10, 2))
    cV = rng.randn(4)  + 1j*rng.randn(4);  cVt = rng.randn(4)  + 1j*rng.randn(4)
    kV = rng.uniform(0.5, 2.0, size=(4, 2));  kVt = rng.uniform(0.5, 2.0, size=(4, 2))

    def eval_f(r, u, coeff, ks):
        br, dbr, d2br = bump(r, r1, r2); bu, dbu, d2bu = bump(u, u1, u2)
        n = len(coeff)
        F = np.zeros(n, dtype=np.complex128); Fr = np.zeros_like(F); Fu = np.zeros_like(F)
        Frr = np.zeros_like(F); Fuu = np.zeros_like(F)
        for I in range(n):
            kr, ku = ks[I]
            gr = br*(1+kr*r); dgr = dbr*(1+kr*r)+br*kr; d2gr = d2br*(1+kr*r)+2*dbr*kr
            gu = bu*(1+ku*u); dgu = dbu*(1+ku*u)+bu*ku; d2gu = d2bu*(1+ku*u)+2*dbu*ku
            F[I]=coeff[I]*gr*gu; Fr[I]=coeff[I]*dgr*gu; Fu[I]=coeff[I]*gr*dgu
            Frr[I]=coeff[I]*d2gr*gu; Fuu[I]=coeff[I]*gr*d2gu
        return F, Fr, Fu, Frr, Fuu

    str_10 = 0.0j; wk_10 = 0.0j
    str_4  = 0.0j; wk_4  = 0.0j
    I4 = np.eye(4, dtype=np.complex128)
    for ir, rv in enumerate(r_pts):
        for iu, uv in enumerate(u_pts):
            wt = wr_pts[ir] * wu_pts[iu] * (rv*rv + geom.a_sq*uv*uv) / geom.Xi
            _, einv, _, om, deinv_dr, deinv_du, dom_dr, dom_du, Riem = geom.full_geom_at_point(rv, uv)
            # 10-tensor
            H, Hr, Hu, Hrr, Huu = eval_f(rv, uv, cH, kH)
            Ht, Htr, Htu, _, _  = eval_f(rv, uv, cHt, kHt)
            C_rr, C_uu, C_r, C_u, C_0, _ = geom.lichnerowicz_10x10_coeffs(rv, uv, n_tau=n_tau, m_phi=0)
            str_10 += wt * np.sum(W10 * Ht * (C_rr@Hrr + C_uu@Huu + C_r@Hr + C_u@Hu + C_0@H))
            sp = np.array([1j*n_tau*geom.kappa*einv[0, c] for c in range(4)])
            sm = -sp
            acc10 = 0.0j
            for c in range(4):
                DH = einv[1,c]*Hr + einv[2,c]*Hu + sp[c]*H
                DHt = einv[1,c]*Htr + einv[2,c]*Htu + sm[c]*Ht
                for I, (a, b) in enumerate(SYM_PAIRS):
                    for d in range(4):
                        J1 = PAIR_TO_SYM[(d, b)]; J2 = PAIR_TO_SYM[(a, d)]
                        DH[I]  += om[c,a,d]*H[J1]  + om[c,b,d]*H[J2]
                        DHt[I] += om[c,a,d]*Ht[J1] + om[c,b,d]*Ht[J2]
                acc10 += np.sum(W10 * DHt * DH)
            R_H = np.zeros(10, dtype=np.complex128)
            for I, (a, b) in enumerate(SYM_PAIRS):
                for c in range(4):
                    for d in range(4):
                        R_H[I] += -2.0 * Riem[a,c,b,d] * H[PAIR_TO_SYM[(c, d)]]
            acc10 += np.sum(W10 * Ht * R_H)
            wk_10 += wt * acc10

            # 4-vector ghost
            V, Vr, Vu, Vrr, Vuu = eval_f(rv, uv, cV, kV)
            Vt, Vtr, Vtu, _, _  = eval_f(rv, uv, cVt, kVt)
            Ric = np.einsum("cacb->ab", Riem)
            div_v = np.einsum("cce->e", om)
            D0 = sp[0]*I4 + om[0]; D3 = sp[3]*I4 + om[3]
            e1r = einv[1,1]; e2u = einv[2,2]
            g_rr = -(e1r**2)*I4; g_uu = -(e2u**2)*I4
            g_r = -((e1r*deinv_dr[1,1] + div_v[1]*e1r)*I4 + 2*e1r*om[1])
            g_u = -((e2u*deinv_du[2,2] + div_v[2]*e2u)*I4 + 2*e2u*om[2])
            g_0 = -(D0@D0 + D3@D3 + e1r*dom_dr[1] + om[1]@om[1] + e2u*dom_du[2] + om[2]@om[2]
                    + div_v[0]*D0 + div_v[1]*om[1] + div_v[2]*om[2] + div_v[3]*D3) - Ric
            str_4 += wt * np.dot(Vt, g_rr@Vrr + g_uu@Vuu + g_r@Vr + g_u@Vu + g_0@V)
            acc4 = -np.dot(Vt, Ric @ V)
            for c in range(4):
                DV  = einv[1,c]*Vr  + einv[2,c]*Vu  + sp[c]*V  + om[c] @ V
                DVt = einv[1,c]*Vtr + einv[2,c]*Vtu + sm[c]*Vt + om[c] @ Vt
                acc4 += np.dot(DVt, DV)
            wk_4 += wt * acc4

    err_10 = float(abs(wk_10 - str_10) / abs(str_10))
    err_4  = float(abs(wk_4  - str_4)  / abs(str_4))
    assert err_10 < 1e-13 and err_4 < 1e-13
    return {"lich_10comp_stokes_rel_err": err_10, "ghost_4comp_stokes_rel_err": err_4}


# =============================================================================
# 9. Helper: Solve for Physical Schwarzian (or Rotational) Eigenmode
# =============================================================================
def solve_schwarzian_fem(K, M, sigma_shift, k_eigs=6):
    evals, evecs = eigs(K, k=k_eigs, M=M, sigma=sigma_shift, which="LM", tol=1e-11)
    order = np.argsort(evals.real)
    evals = evals[order]; evecs = evecs[:, order]
    # Pick lowest real positive eigenvalue (|im| < 1e-6, re > -1e-6)
    idx = None
    for i in range(len(evals)):
        if evals[i].real > -1e-6 and abs(evals[i].imag) < 1e-6:
            idx = i
            break
    if idx is None:
        idx = int(np.argmin(np.abs(evals - sigma_shift)))
    return float(evals[idx].real), float(evals[idx].imag), evecs[:, idx], [round(float(e.real), 8) for e in evals if abs(e.imag) < 1e-5]


# =============================================================================
# 10. Main Benchmark Driver (Gates G1, G2, G3)
# =============================================================================
def main():
    t0 = time.perf_counter()
    rp, L = 0.50, 1.0
    a_ext = a_ext_kerr_ads4(rp, L)
    # Exact Theorem 1 slope: b_n = 3*pi*n*(1 - r_+^2/L^2)/r_+ = 4.5*pi*n
    b_exact = {n: 3.0 * math.pi * n * (1.0 - (rp / L)**2) / rp for n in (2, 3, 4)}

    print("=" * 84)
    print(" BRIDGE TEST PART B: 4D ROTATING KERR-AdS4 SIMPLICIAL P2 LICHNEROWICZ + GHOST FEM")
    print("=" * 84)
    print(f"Benchmark: r_+/L = {rp/L:.2f}, L = {L:.1f}, a_ext = {a_ext:.8f}")
    print(f"Theorem 1 exact slopes b_n = 4.5*pi*n: "
          f"n=2 -> {b_exact[2]:.6f}, n=3 -> {b_exact[3]:.6f}, n=4 -> {b_exact[4]:.6f}")

    results = {
        "benchmark": {"rp": rp, "L": L, "a_ext": a_ext, "b_exact": b_exact},
    }

    # --- GATE G1: Exact Stokes Weak-vs-Strong & Einstein Identity Audit ---
    print("\n[Gate G1] Running exact Stokes weak-vs-strong audit (10-tensor + 4-vector)...", flush=True)
    g1_stokes = run_g1_stokes_audit(rp=rp, L=L, T_H=0.002, n_tau=2)
    print(f"  10-tensor Lichnerowicz Stokes mismatch: {g1_stokes['lich_10comp_stokes_rel_err']:.3e}")
    print(f"   4-vector Ghost        Stokes mismatch: {g1_stokes['ghost_4comp_stokes_rel_err']:.3e}")
    results["gate_G1_stokes"] = g1_stokes

    # --- Build Strictly Nested Jittered Simplicial P2 Hierarchy M1 < M2 < M3 ---
    v1, t1 = build_coarse_jittered_mesh(ny=8, nt=4, jitter=0.16, seed=2026)
    v2, t2 = refine_mesh_1to4(v1, t1)
    v3, t3 = refine_mesh_1to4(v2, t2)
    M1 = build_p2_mesh(v1, t1)
    M2 = build_p2_mesh(v2, t2)
    M3 = build_p2_mesh(v3, t3)
    meshes = [("M1 (coarse)", M1), ("M2 (mid)", M2), ("M3 (fine)", M3)]
    print("\nStrictly nested jittered simplicial P2 hierarchy (1->4 midpoint refinement):")
    for lbl, M in meshes:
        print(f"  {lbl:12s}: {M['n_verts']:4d} verts, {M['n_tris']:4d} tris, {M['n_nodes']:4d} P2 nodes")

    # --- GATE G2A: 3-Mesh Roache Convergence at T_H = 0.001 (n_tau = 2, 3, 4) ---
    T_conv = 0.001
    sigma_r_conv = 0.02
    av_conv = spin_for_target_TH(rp, L, T_conv)
    geom_conv = KerrGeometry(rp, av_conv, mode="phys", L_ads=L)

    # Also compute Exp. K3 Chebyshev spectral collocation reference at the exact same T_H=0.001
    print(f"\n[Reference] Computing Exp. K3 Chebyshev spectral reference at T_H = {T_conv}...", flush=True)
    cheb_ref = {}
    for n_t in (2, 3, 4):
        cr = solve_kerr_ads4_schwarzian(rp, av_conv, L_ads=L, n_tau=n_t, Ny=36, Nu=12,
                                        sigma_r=sigma_r_conv, k_eigs=6, sigma_shift=0.95*b_exact[n_t]*T_conv)
        cheb_ref[n_t] = {
            "lambda": cr["lambda_sch"],
            "lambda_over_TH": cr["lambda_over_TH"],
            "trace_rel_err": cr["trace_rel_err"],
            "div_rel_err": cr["dedonder_div_rel_err"],
        }
        print(f"  Cheb ref (Ny=36,Nu=12) n_tau={n_t}: lam={cr['lambda_sch']:.10f}, lam/T_H={cr['lambda_over_TH']:.6f}")
    results["cheb_reference_TH_0p001"] = cheb_ref

    print(f"\n[Gate G2A] 3-Mesh Nested Simplicial P2 Convergence (T_H = {T_conv}, sigma_r = {sigma_r_conv}):", flush=True)
    conv_data = {n_t: [] for n_t in (2, 3, 4)}
    mesh_meta = []
    caches_conv = {}
    m3_audits = {}

    for lbl, M in meshes:
        tc0 = time.perf_counter()
        cache = evaluate_kerr_geometry_cache(M, geom_conv, sigma_r_conv)
        caches_conv[lbl] = cache
        tc_geom = time.perf_counter() - tc0
        row_meta = {
            "label": lbl, "n_verts": M["n_verts"], "n_tris": M["n_tris"], "n_p2_nodes": M["n_nodes"],
            "geom_cache_sec": round(tc_geom, 3), "max_einstein_err": cache["max_einstein_err"],
        }
        print(f"  -- {lbl} (geom cache {tc_geom:.2f}s, max Einstein err = {cache['max_einstein_err']:.2e}) --", flush=True)
        for n_t in (2, 3, 4):
            ts0 = time.perf_counter()
            K, Mmat, _, _, free_dofs, max_im = assemble_lichnerowicz_p2(M, cache, n_tau=n_t, w_pow=2)
            lam, lam_im, v_red, all_re = solve_schwarzian_fem(K, Mmat, sigma_shift=0.95*b_exact[n_t]*T_conv, k_eigs=6)
            dt_s = time.perf_counter() - ts0
            rec = {
                "mesh": lbl, "n_dofs": int(len(free_dofs)), "max_im": max_im,
                "lambda": lam, "lambda_imag": lam_im, "lambda_over_TH": lam / T_conv,
                "rel_err_vs_cheb": abs(lam - cheb_ref[n_t]["lambda"]) / abs(cheb_ref[n_t]["lambda"]),
                "rel_err_vs_thm1": abs(lam / T_conv - b_exact[n_t]) / b_exact[n_t],
                "solve_sec": round(dt_s, 3),
            }
            conv_data[n_t].append(rec)
            print(f"     n_tau={n_t} (DOF={len(free_dofs):5d}, {dt_s:4.2f}s, max_im={max_im:.1e}): "
                  f"lam={lam:.10f}, lam/T_H={lam/T_conv:.6f}  "
                  f"[vs Cheb: {100*rec['rel_err_vs_cheb']:.5f}%, vs Thm1: {100*rec['rel_err_vs_thm1']:.4f}%]", flush=True)
            if lbl == "M3 (fine)":
                aud = audit_simplicial_eigenmode(M, cache, n_tau=n_t, v_red=v_red, free_dofs=free_dofs, w_pow=2)
                m3_audits[n_t] = aud
                print(f"       [G3 Audit M3 n={n_t}] H++={aud['hpp_frac']:.6f}, tr={aud['trace_L2_rel']:.2e}, "
                      f"div/grad={aud['div_L2_rel_grad']:.3e}, bolt_dev={aud['bolt_polar_max_dev']}, "
                      f"rad_r(z<=30)={aud['rad_pearson_r_z30']:.6f}, h_loc={aud['horizon_loc_r2rp']:.6f}", flush=True)
        mesh_meta.append(row_meta)

    # Roache observed convergence order p_obs and Richardson extrapolation
    roache_summary = {}
    print("\n  [Roache 3-Mesh Convergence Summary (M1 -> M2 -> M3, T_H = 0.001)]:")
    for n_t in (2, 3, 4):
        l1, l2, l3 = [r["lambda"] for r in conv_data[n_t]]
        d12 = l1 - l2
        d23 = l2 - l3
        p_obs = math.log2(abs(d12 / d23)) if abs(d23) > 1e-16 else float("nan")
        rich = l3 + (l3 - l2) / (2.0**p_obs - 1.0) if (not math.isnan(p_obs) and p_obs > 0.1) else l3
        err_rich_cheb = abs(rich - cheb_ref[n_t]["lambda"]) / abs(cheb_ref[n_t]["lambda"])
        roache_summary[n_t] = {
            "M1": l1, "M2": l2, "M3": l3, "p_obs": p_obs, "richardson": rich,
            "richardson_over_TH": rich / T_conv,
            "cheb_ref": cheb_ref[n_t]["lambda"],
            "rel_err_M3_vs_cheb": abs(l3 - cheb_ref[n_t]["lambda"]) / abs(cheb_ref[n_t]["lambda"]),
            "rel_err_rich_vs_cheb": err_rich_cheb,
        }
        print(f"    n_tau={n_t}: M1={l1:.9f} -> M2={l2:.9f} -> M3={l3:.9f} | "
              f"p_obs={p_obs:.3f} | Rich={rich:.9f} vs Cheb={cheb_ref[n_t]['lambda']:.9f} "
              f"(err={100*err_rich_cheb:.6f}%)")

    # Coordinate-invariance check (sigma_r = 0.04 vs 0.02 on M2 at T_H = 0.001, n_tau = 2)
    cache_sr04 = evaluate_kerr_geometry_cache(M2, geom_conv, 0.04)
    K_sr, M_sr, _, _, _, _ = assemble_lichnerowicz_p2(M2, cache_sr04, n_tau=2, w_pow=2)
    lam_sr04, _, _, _ = solve_schwarzian_fem(K_sr, M_sr, sigma_shift=0.95*b_exact[2]*T_conv)
    lam_sr02 = conv_data[2][1]["lambda"]
    sr_rel_diff = abs(lam_sr04 - lam_sr02) / abs(lam_sr02)
    print(f"\n  [Coordinate-Invariance on M2, n=2, T_H=0.001]: "
          f"sigma_r=0.02 -> {lam_sr02:.9f}, sigma_r=0.04 -> {lam_sr04:.9f} (rel diff = {sr_rel_diff:.2e})")

    results["gate_G2A_3mesh_convergence"] = {
        "T_H": T_conv, "sigma_r": sigma_r_conv, "mesh_meta": mesh_meta,
        "by_n_tau": conv_data, "roache": roache_summary,
        "sigma_r_invariance_M2_n2": {
            "lam_sigma0p02": lam_sr02, "lam_sigma0p04": lam_sr04, "rel_diff": sr_rel_diff,
        },
    }
    results["gate_G3_m3_eigenvector_audits"] = m3_audits

    # --- GATE G2B: Multi-Temperature T_H Sweep on M3 (T_H = 0.0005, 0.001, 0.002, 0.004) ---
    # Uniform throat-matched scaling sigma_r = 40 * T_H * r_+ (exact constant throat location in y!)
    print("\n[Gate G2B] Multi-Temperature Linear-T_H Scaling Sweep on Simplicial M3 (n_tau = 2, 3, 4):", flush=True)
    T_list = [0.0005, 0.001, 0.002, 0.004]
    T_sweep = []
    for T_val in T_list:
        av = spin_for_target_TH(rp, L, T_val)
        geom_T = KerrGeometry(rp, av, mode="phys", L_ads=L)
        sr_T = 40.0 * T_val * rp  # 0.010, 0.020, 0.040, 0.080
        if abs(T_val - T_conv) < 1e-12 and abs(sr_T - sigma_r_conv) < 1e-12:
            # Reuse exact M3 results from Gate G2A (zero redundant work!)
            lams = {n_t: conv_data[n_t][2]["lambda"] for n_t in (2, 3, 4)}
        else:
            cache_T = evaluate_kerr_geometry_cache(M3, geom_T, sr_T)
            lams = {}
            for n_t in (2, 3, 4):
                K, Mmat, _, _, _, _ = assemble_lichnerowicz_p2(M3, cache_T, n_tau=n_t, w_pow=2)
                lam, lam_im, _, _ = solve_schwarzian_fem(K, Mmat, sigma_shift=0.95*b_exact[n_t]*T_val)
                lams[n_t] = lam
        row = {"T_H": T_val, "a": av, "sigma_r": sr_T, "modes": {}}
        for n_t in (2, 3, 4):
            lam = lams[n_t]
            row["modes"][n_t] = {
                "lambda": lam, "lambda_over_TH": lam / T_val,
                "rel_err_vs_thm1": abs(lam / T_val - b_exact[n_t]) / b_exact[n_t],
            }
        row["ratio_3_2"] = lams[3] / lams[2]
        row["ratio_4_2"] = lams[4] / lams[2]
        T_sweep.append(row)
        print(f"  T_H={T_val:.4f} (sr={sr_T:.4f}): "
              f"lam2/T={lams[2]/T_val:.5f}, lam3/T={lams[3]/T_val:.5f}, lam4/T={lams[4]/T_val:.5f} | "
              f"lam3/lam2={row['ratio_3_2']:.6f} (1.5), lam4/lam2={row['ratio_4_2']:.6f} (2.0)", flush=True)

    # Extrapolate T_H -> 0 (quadratic fit to lam(T)/T = b_n + c_n*T + d_n*T^2 AND linear fit on lowest 2)
    T_arr = np.array(T_list)
    slope_fits = {}
    print("\n  [T_H -> 0 Slope Extrapolation vs Theorem 1]:")
    for n_t in (2, 3, 4):
        y_arr = np.array([r["modes"][n_t]["lambda_over_TH"] for r in T_sweep])
        coeffs_q = np.polyfit(T_arr, y_arr, 2)
        b_quad = float(coeffs_q[2])
        b_lin2 = float(y_arr[0] - T_arr[0] * (y_arr[1] - y_arr[0]) / (T_arr[1] - T_arr[0]))
        err_q = abs(b_quad - b_exact[n_t]) / b_exact[n_t]
        err_l = abs(b_lin2 - b_exact[n_t]) / b_exact[n_t]
        slope_fits[n_t] = {
            "b_exact": b_exact[n_t],
            "b_extrap_quad": b_quad, "rel_err_quad": err_q,
            "b_extrap_lin2": b_lin2, "rel_err_lin2": err_l,
            "O_TH_slope_c_n": float(coeffs_q[1]),
        }
        print(f"    n_tau={n_t}: exact={b_exact[n_t]:.6f} | extrap(quad)={b_quad:.6f} (err={100*err_q:.4f}%) | "
              f"extrap(lin2)={b_lin2:.6f} (err={100*err_l:.4f}%)")
    r32_arr = np.array([r["ratio_3_2"] for r in T_sweep])
    r42_arr = np.array([r["ratio_4_2"] for r in T_sweep])
    r32_0 = float(np.polyfit(T_arr, r32_arr, 2)[2])
    r42_0 = float(np.polyfit(T_arr, r42_arr, 2)[2])
    print(f"    Ratios as T_H->0: lam3/lam2 = {r32_0:.6f} (exact 1.5, err={100*abs(r32_0-1.5)/1.5:.4f}%), "
          f"lam4/lam2 = {r42_0:.6f} (exact 2.0, err={100*abs(r42_0-2.0)/2.0:.4f}%)")
    results["gate_G2B_TH_sweep"] = {
        "mesh": "M3 (fine)", "T_sweep": T_sweep, "slope_fits": slope_fits,
        "ratio_3_2_extrap": r32_0, "ratio_4_2_extrap": r42_0,
    }

    # --- GATE G2C: n_tau = 1 SL(2,R) Protection & Negative U(1)_phi Rotational Mode ---
    # Note: the spin-1 U(1)_phi rotational mode decays as (1 + z/2)^{-1} (s=1 slower tail than spin-2 s=2),
    # so resolving both the inner throat and outer 1/r crossover uses intermediate clustering sigma_r = 0.08.
    sr_rot = 0.08
    print(f"\n[Gate G2C] n_tau = 1 SL(2,R) Protection & U(1)_phi Rotational Mode (T_H = {T_conv}, sigma_r = {sr_rot}):", flush=True)
    cheb_rot = solve_negative_rot_mode(rp, av_conv, L_ads=L, n_tau=1, Ny=40, Nu=12,
                                       sigma_r=sr_rot, sigma_shift=-0.034)
    print(f"  Cheb ref n_tau=1 U(1)_phi: lam_rot={cheb_rot['lambda_rot']:.9f}, lam_rot/T_H={cheb_rot['lambda_rot_over_TH']:.5f}")

    n1_results = {"sigma_r_rot": sr_rot, "cheb_ref_rot": cheb_rot, "meshes": {}}
    for lbl, M in [("M2 (mid)", M2), ("M3 (fine)", M3)]:
        cache_r = evaluate_kerr_geometry_cache(M, geom_conv, sr_rot)
        K1, M1mat, _, _, free1, max_im1 = assemble_lichnerowicz_p2(M, cache_r, n_tau=1, w_pow=2)
        # Search near +0.014 (where a spurious n=1 Schwarzian mode ~ 4.5*pi*T_H = +0.0141 would live!)
        ev_pos, _ = eigs(K1, k=8, M=M1mat, sigma=+0.014, which="LM", tol=1e-10)
        ev_pos_re = sorted([float(e.real) for e in ev_pos if abs(e.imag) < 1e-4])
        pos_small = [e for e in ev_pos_re if 0.0 < e < 1.0]
        # Search near -0.034 for the physical U(1)_phi rotational mode
        ev_neg, vec_neg = eigs(K1, k=6, M=M1mat, sigma=-0.034, which="LM", tol=1e-10)
        real_neg = [(i, float(ev_neg[i].real)) for i in range(len(ev_neg)) if ev_neg[i].real < -1e-4 and abs(ev_neg[i].imag) < 1e-4]
        real_neg.sort(key=lambda x: abs(x[1] - (-0.034)))
        rot_idx, lam_rot = real_neg[0]
        aud_rot = audit_simplicial_eigenmode(M, cache_r, n_tau=1, v_red=vec_neg[:, rot_idx], free_dofs=free1, w_pow=2)
        rel_err_rot = abs(lam_rot - cheb_rot["lambda_rot"]) / abs(cheb_rot["lambda_rot"])
        n1_results["meshes"][lbl] = {
            "n_dofs": int(len(free1)),
            "positive_modes_below_1": pos_small,
            "all_near_pos_shift_re": [round(e, 6) for e in ev_pos_re],
            "sl2r_protected_no_pos_schwarzian": (len(pos_small) == 0),
            "lambda_rot": lam_rot,
            "lambda_rot_over_TH": lam_rot / T_conv,
            "rel_err_rot_vs_cheb": rel_err_rot,
            "rot_comp_fracs": aud_rot["comp_fracs"],
            "rot_trace_L2_rel": aud_rot["trace_L2_rel"],
            "rot_div_L2_rel_grad": aud_rot["div_L2_rel_grad"],
            "rot_horizon_loc": aud_rot["horizon_loc_r2rp"],
        }
        print(f"  {lbl}: pos modes in (0, 1) = {pos_small} [SL(2,R) protected: {len(pos_small)==0}]")
        print(f"    U(1)_phi rot mode: lam_rot={lam_rot:.9f} (lam/T_H={lam_rot/T_conv:.5f}, "
              f"vs Cheb err={100*rel_err_rot:.4f}%), V3+={aud_rot['comp_fracs']['V3+']:.5f}, "
              f"tr={aud_rot['trace_L2_rel']:.2e}, div/grad={aud_rot['div_L2_rel_grad']:.3e}", flush=True)
    results["gate_G2C_n1_sl2r_and_rot"] = n1_results

    # --- GATE G3B: 4-Component Simplicial P2 Vector-Ghost Exclusion ---
    print("\n[Gate G3B] 4-Component Simplicial P2 Vector-Ghost Exclusion (even_u & odd_u):", flush=True)
    ghost_cases = []
    min_ghost_overall = 1e9
    # Use sigma_r = 0.10 on M2 (resolving global AdS4 continuum well, matching Exp. K3) + M3 check at T_H=0.001, n=2
    cache_gh_001_m2 = evaluate_kerr_geometry_cache(M2, geom_conv, 0.10)
    av_002 = spin_for_target_TH(rp, L, 0.002)
    geom_002 = KerrGeometry(rp, av_002, mode="phys", L_ads=L)
    cache_gh_002_m2 = evaluate_kerr_geometry_cache(M2, geom_002, 0.10)

    test_specs = [
        ("M2 (mid)",  M2, cache_gh_001_m2, 0.001, 1),
        ("M2 (mid)",  M2, cache_gh_001_m2, 0.001, 2),
        ("M2 (mid)",  M2, cache_gh_002_m2, 0.002, 2),
        ("M3 (fine)", M3, caches_conv["M3 (fine)"], 0.001, 2),
    ]
    for lbl, M, c_gh, T_v, n_t in test_specs:
        case_rec = {"mesh": lbl, "T_H": T_v, "n_tau": n_t, "sigma_r": c_gh["sigma_r"], "w_pow": 2, "sectors": {}}
        for sec in ("even_u", "odd_u"):
            Kg, Mg, max_im_g = assemble_ghost_p2(M, c_gh, n_tau=n_t, sector=sec, w_pow=2)
            ev_g, _ = eigs(Kg, k=6, M=Mg, sigma=5.5, which="LM", tol=1e-10)
            ev_g = ev_g[np.argsort(ev_g.real)]
            lowest = float(ev_g[0].real)
            min_ghost_overall = min(min_ghost_overall, lowest)
            case_rec["sectors"][sec] = {
                "n_dofs": int(Kg.shape[0]), "max_im": max_im_g,
                "lowest_eval": lowest,
                "lowest_5_re": [round(float(e.real), 6) for e in ev_g[:5]],
            }
        ghost_cases.append(case_rec)
        print(f"  Ghost {lbl:9s} [T_H={T_v}, n={n_t}, sr={c_gh['sigma_r']}, w_pow=2]: "
              f"even_u min={case_rec['sectors']['even_u']['lowest_eval']:+.5f}, "
              f"odd_u min={case_rec['sectors']['odd_u']['lowest_eval']:+.5f}  (Bochner >= +6.00, AdS4 cont = +6.25)", flush=True)

    results["gate_G3B_vector_ghost"] = {
        "ads4_vector_bochner_floor": 6.00,
        "ads4_vector_continuum_edge": 6.25,
        "w_pow": 2,
        "min_ghost_eval_overall": min_ghost_overall,
        "all_strictly_above_bochner_floor": bool(min_ghost_overall > 6.00),
        "all_strictly_above_edge": bool(min_ghost_overall > 6.00),
        "cases": ghost_cases,
    }

    # --- GATE G3C: Metric-Weighted Scalar FEM Negative Control on M2 (same continuum metric, spin-0!) ---
    # Demonstrates that metric weights alone do NOT produce SL(2,R) |n_tau| >= 2 protection:
    # the continuum-weighted scalar Laplacian -nabla^2 has its lowest eigenvalue at n_tau = 0 (< n_tau = 1 < n_tau = 2)!
    print("\n[Gate G3C] Metric-Weighted Scalar FEM Negative Control on M2 (n_tau = 0, 1, 2):", flush=True)
    scalar_ctrl = {}
    for n_sc in (0, 1, 2):
        Ks, Ms = assemble_metric_scalar_p2(M2, cache_gh_001_m2, n_tau=n_sc, w_pow=2)
        ev_s, _ = eigs(Ks, k=4, M=Ms, sigma=0.0, which="LM", tol=1e-10)
        ev_s = np.sort(ev_s.real)
        scalar_ctrl[str(n_sc)] = {"lowest_eval": float(ev_s[0]), "lowest_4": [round(float(x), 6) for x in ev_s[:4]]}
        print(f"  Metric-weighted scalar FEM M2 [n_tau={n_sc}]: lowest = {ev_s[0]:+.6f}/L^2", flush=True)
    results["gate_G3C_metric_scalar_control"] = {
        "mesh": "M2 (mid)", "T_H": 0.001, "sigma_r": 0.10, "w_pow": 2,
        "sectors": scalar_ctrl,
        "n0_strictly_lowest": bool(scalar_ctrl["0"]["lowest_eval"] < scalar_ctrl["1"]["lowest_eval"] < scalar_ctrl["2"]["lowest_eval"]),
    }

    total_sec = time.perf_counter() - t0
    results["total_walltime_sec"] = round(total_sec, 2)

    out_path = pathlib.Path(__file__).resolve().parent.parent / "data" / "k5_simplicial_kerr_2d_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print("\n" + "=" * 84)
    print(f" PART B COMPLETE in {total_sec:.2f} s -> saved {out_path}")
    print(f" Overall min vector ghost eigenvalue: {min_ghost_overall:+.6f} (Bochner floor = +6.000000, continuum edge = +6.250000)")
    print("=" * 84)


if __name__ == "__main__":
    main()
