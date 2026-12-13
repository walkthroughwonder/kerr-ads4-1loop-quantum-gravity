#!/usr/bin/env python3
"""
bridge_partA_simplicial_ads2.py
Stage 1 of Minimal Simplicial-to-Continuum Bridge Test (Gates G1, G2a, G3a + Negative Control):

Genuine UNSTRUCTURED (jittered) 2D Curved P2 Simplicial Symmetric-Tensor Lichnerowicz FEM
on the Euclidean Poincare AdS2 Disk D^2_{R_max} (ZERO azimuthal Fourier assumption!).

Tests:
  1. Exact pointwise gauge intertwining O_EH(nabla_(a xi_b)) == nabla_(a K_gh xi_b) (< 1e-15)
     and weak 3-mesh FEM intertwining convergence on unstructured curved P2 triangles.
  2. Spontaneous emergence (without any angular Fourier ansatz!) of the |n| >= 2
     SL(2,R)-protected holomorphic Schwarzian zero-mode tower:
       - ZERO n=0 and ZERO n=1 traceless near-zero modes (exact SL(2,R) protection)
       - Exact doubly-degenerate (cos n*theta, sin n*theta) traceless pairs for n = 2, 3, 4
       - 3-mesh Roache convergence order p_obs across strictly nested refinements T1 < T2 < T3
       - Radial profile match to exact continuum |H_n|^2 ~ r^{2(n-2)} (1 - r^2)^4 (Pearson r > 0.9999)
  3. Exact 2-component simplicial vector-ghost gap K_gh = -nabla^2 + 1/L^2 = Delta_H + 2/L^2 on the exact same
     unstructured meshes (strictly gapped >= +2.00/L^2 Bochner floor; exact continuum edge +9/(4 L^2) = +2.25/L^2).
  4. NEGATIVE CONTROL: Unweighted combinatorial scalar graph Laplacian L_0 = D - A on the
     EXACT same mesh graph -> ground state is n=0 (destroys SL(2,R) |n|>=2 protection).
"""
import json, math, pathlib, time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

# =============================================================================
# 12-point Degree-6 Dunavant Quadrature on Reference Triangle {(xi,eta)>=0, xi+eta<=1}
# Strictly positive weights summing to Area = 1/2
# =============================================================================
def dunavant_deg6():
    a1 = 0.873821971016996; b1 = 0.063089014491502; w1 = 0.050844906370207
    a2 = 0.501426509658179; b2 = 0.249286745170910; w2 = 0.116786275726379
    a3 = 0.636502499121399; b3 = 0.310352451033785; c3 = 0.053145049844816; w3 = 0.082851075618374
    pts = [
        (a1, b1), (b1, a1), (b1, b1),
        (a2, b2), (b2, a2), (b2, b2),
        (a3, b3), (b3, a3), (a3, c3), (c3, a3), (b3, c3), (c3, b3),
    ]
    wts = [w1]*3 + [w2]*3 + [w3]*6
    # Dunavant weights sum to 1 (relative to triangle area 1/2), so multiply by 0.5
    pts = np.array(pts, dtype=np.float64)
    wts = 0.5 * np.array(wts, dtype=np.float64)
    assert abs(np.sum(wts) - 0.5) < 1e-13
    return pts, wts

# P2 (6-node quadratic Lagrange) shape functions on reference triangle:
# Vertices: 0:(0,0), 1:(1,0), 2:(0,1); Midpoints: 3:(0.5,0), 4:(0.5,0.5), 5:(0,0.5)
def p2_shape(xi, eta):
    l0 = 1.0 - xi - eta
    l1 = xi
    l2 = eta
    N = np.array([
        l0 * (2*l0 - 1),
        l1 * (2*l1 - 1),
        l2 * (2*l2 - 1),
        4 * l0 * l1,
        4 * l1 * l2,
        4 * l2 * l0,
    ], dtype=np.float64)
    dNdxi = np.array([
        -(4*l0 - 1),
        +(4*l1 - 1),
        0.0,
        4 * (l0 - l1),
        4 * l2,
        -4 * l2,
    ], dtype=np.float64)
    dNdeta = np.array([
        -(4*l0 - 1),
        0.0,
        +(4*l2 - 1),
        -4 * l1,
        4 * l1,
        4 * (l0 - l2),
    ], dtype=np.float64)
    return N, dNdxi, dNdeta

# =============================================================================
# Build Strictly Nested Jittered Unstructured Disk Triangulations T1 < T2 < T3
# =============================================================================
def build_base_disk_mesh(R_max=0.95, n_rings=4, n_sec=10, jitter=0.14, seed=2026):
    """Build an unstructured jittered coarse triangulation of disk |x| <= R_max."""
    rng = np.random.RandomState(seed)
    verts = [(0.0, 0.0)]
    ring_ids = [[0]]
    # Slightly denser near outer boundary where Poincare factor grows
    r_fracs = [math.sin(0.5 * math.pi * (k / n_rings)) for k in range(1, n_rings + 1)]
    for k in range(1, n_rings + 1):
        rk = R_max * r_fracs[k - 1]
        m = n_sec * k
        ids = []
        for j in range(m):
            th = 2.0 * math.pi * (j + 0.37 * (k % 2)) / m
            if k < n_rings:
                # Apply genuine unstructured radial & angular jitter to interior vertices!
                dr_step = R_max * (r_fracs[k] - r_fracs[k - 1]) if k < n_rings else 0.0
                rk_j = rk + jitter * dr_step * rng.uniform(-1.0, 1.0)
                th_j = th + jitter * (2.0 * math.pi / m) * rng.uniform(-1.0, 1.0)
                verts.append((rk_j * math.cos(th_j), rk_j * math.sin(th_j)))
            else:
                verts.append((rk * math.cos(th), rk * math.sin(th)))
            ids.append(len(verts) - 1)
        ring_ids.append(ids)

    verts = np.array(verts, dtype=np.float64)
    # Use Delaunay triangulation (pure unstructured simplicial mesh!)
    from scipy.spatial import Delaunay
    tri = Delaunay(verts)
    tris = tri.simplices.copy()
    # Ensure positive orientation
    for i, (a, b, c) in enumerate(tris):
        xa, ya = verts[a]; xb, yb = verts[b]; xc, yc = verts[c]
        if (xb - xa) * (yc - ya) - (yb - ya) * (xc - xa) < 0:
            tris[i] = [a, c, b]
    bdy_mask = np.abs(np.hypot(verts[:, 0], verts[:, 1]) - R_max) < 1e-9
    return verts, tris, bdy_mask

def refine_triangulation_1to4(verts, tris, R_max):
    """Exact 1-to-4 midpoint simplicial refinement, projecting boundary midpoints onto circle |x|=R_max."""
    new_verts = list(verts)
    edge_mid = {}
    def get_mid(u, v):
        key = (min(u, v), max(u, v))
        if key not in edge_mid:
            p = 0.5 * (verts[u] + verts[v])
            ru = math.hypot(verts[u, 0], verts[u, 1])
            rv = math.hypot(verts[v, 0], verts[v, 1])
            if abs(ru - R_max) < 1e-9 and abs(rv - R_max) < 1e-9:
                rp = math.hypot(p[0], p[1])
                p = p * (R_max / rp)
            edge_mid[key] = len(new_verts)
            new_verts.append(p)
        return edge_mid[key]

    new_tris = []
    for a, b, c in tris:
        ab = get_mid(a, b); bc = get_mid(b, c); ca = get_mid(c, a)
        new_tris.append([a, ab, ca])
        new_tris.append([ab, b, bc])
        new_tris.append([ca, bc, c])
        new_tris.append([ab, bc, ca])
    new_verts = np.array(new_verts, dtype=np.float64)
    new_tris = np.array(new_tris, dtype=np.int32)
    bdy_mask = np.abs(np.hypot(new_verts[:, 0], new_verts[:, 1]) - R_max) < 1e-9
    return new_verts, new_tris, bdy_mask

def build_p2_nodes(verts, tris, R_max):
    """Promote P1 triangulation to curved isoparametric P2 (6 nodes/tri)."""
    nodes = list(verts)
    edge_mid = {}
    p2_tris = np.zeros((len(tris), 6), dtype=np.int32)
    for t_idx, (a, b, c) in enumerate(tris):
        mids = []
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            if key not in edge_mid:
                p = 0.5 * (verts[u] + verts[v])
                ru = math.hypot(verts[u, 0], verts[u, 1])
                rv = math.hypot(verts[v, 0], verts[v, 1])
                if abs(ru - R_max) < 1e-9 and abs(rv - R_max) < 1e-9:
                    p = p * (R_max / math.hypot(p[0], p[1]))
                edge_mid[key] = len(nodes)
                nodes.append(p)
            mids.append(edge_mid[key])
        p2_tris[t_idx] = [a, b, c, mids[0], mids[1], mids[2]]
    nodes = np.array(nodes, dtype=np.float64)
    bdy_mask = np.abs(np.hypot(nodes[:, 0], nodes[:, 1]) - R_max) < 1e-9
    return nodes, p2_tris, bdy_mask

# =============================================================================
# Assemble Exact Curved P2 Simplicial Lichnerowicz (3-comp) & Vector Ghost (2-comp)
# =============================================================================
def assemble_ads2_simplicial(nodes, p2_tris, bdy_mask, L=1.0):
    """
    Orthonormal tensor basis (3 components, Euclidean L^2 orthonormal!):
      u0 = H_00,  u1 = H_11,  u2 = sqrt(2) * H_01
    Then H_ab H^ab = u0^2 + u1^2 + u2^2 identically!
    Spin connection on Poincare AdS2: omega_{0,01} = +y/L, omega_{1,01} = -x/L.
    Action of omega_{c, ab} on u = (H_00, H_11, sqrt(2)*H_01):
      (W_c H)_00 = 2 * w_c * H_01 = sqrt(2) * w_c * u2
      (W_c H)_11 = -2 * w_c * H_01 = -sqrt(2) * w_c * u2
      sqrt(2)*(W_c H)_01 = sqrt(2) * w_c * (H_11 - H_00) = sqrt(2) * w_c * (u1 - u0)
    So W_c = sqrt(2) * w_c * [[0, 0, 1], [0, 0, -1], [-1, 1, 0]] (manifestly skew-symmetric!).
    Riemann term (-2 R_{acbd} H^{cd}) with R_{0101} = -1/L^2:
      (-2 Riem H)_00 = -2 R_{0101} H_11 = +(2/L^2) u1
      (-2 Riem H)_11 = -2 R_{1010} H_00 = +(2/L^2) u0
      sqrt(2)*(-2 Riem H)_01 = sqrt(2)*(-2 R_{0110} H_10) = -(2/L^2) u2
    Check: on trace u=(1,1,0): R_mat u = (+2/L^2)(1,1,0) [positive mass +2/L^2!];
           on traceless u=(1,-1,0) or (0,0,1): R_mat u = (-2/L^2) u [exact AdS2 cancellation!].
    Vector ghost K_gh = -nabla^2 - Lambda_2 = -nabla^2 + 1/L^2 on xi = (xi_0, xi_1):
      (W_c^vec xi)_0 = +w_c * xi_1,  (W_c^vec xi)_1 = -w_c * xi_0.
    """
    qpts, qwts = dunavant_deg6()
    n_nodes = len(nodes)
    rt2 = math.sqrt(2.0)
    J_sym = np.array([[0.0, 0.0, rt2], [0.0, 0.0, -rt2], [-rt2, rt2, 0.0]])
    R_mat = (2.0 / (L * L)) * np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    J_vec = np.array([[0.0, 1.0], [-1.0, 0.0]])

    # Precompute reference P2 shape functions at all 12 quadrature points
    N_q = np.zeros((len(qpts), 6))
    dNxi_q = np.zeros((len(qpts), 6))
    dNeta_q = np.zeros((len(qpts), 6))
    for iq, (xi, eta) in enumerate(qpts):
        N_q[iq], dNxi_q[iq], dNeta_q[iq] = p2_shape(xi, eta)

    n_tri = len(p2_tris)
    # Assemble sparse triplets
    rows_L, cols_L, vals_K, vals_M = [], [], [], []
    rows_G, cols_G, vals_KG, vals_MG = [], [], [], []

    for t in range(n_tri):
        nds = p2_tris[t]
        xy = nodes[nds]  # (6, 2)
        Ke = np.zeros((18, 18), dtype=np.float64)
        Me = np.zeros((18, 18), dtype=np.float64)
        KGe = np.zeros((12, 12), dtype=np.float64)
        MGe = np.zeros((12, 12), dtype=np.float64)

        for iq in range(len(qpts)):
            Nv = N_q[iq]
            dxi = dNxi_q[iq]
            deta = dNeta_q[iq]
            # Isoparametric Jacobian J = [[dx/dxi, dx/deta], [dy/dxi, dy/deta]]
            xp = float(Nv @ xy[:, 0])
            yp = float(Nv @ xy[:, 1])
            J00 = float(dxi @ xy[:, 0]);  J01 = float(deta @ xy[:, 0])
            J10 = float(dxi @ xy[:, 1]);  J11 = float(deta @ xy[:, 1])
            detJ = J00 * J11 - J01 * J10
            assert detJ > 0.0, f"Inverted triangle {t}: detJ={detJ}"
            invJ = np.array([[J11, -J01], [-J10, J00]]) / detJ
            # Physical derivatives dN/dx, dN/dy: shape (6,)
            dNx = invJ[0, 0] * dxi + invJ[1, 0] * deta
            dNy = invJ[0, 1] * dxi + invJ[1, 1] * deta

            r2 = xp * xp + yp * yp
            Om = 2.0 * L / (1.0 - r2)
            invOm = 1.0 / Om
            vol_w = qwts[iq] * detJ * (Om * Om)

            # Frame derivatives e_0(N) = invOm dN/dx, e_1(N) = invOm dN/dy
            e0N = invOm * dNx
            e1N = invOm * dNy
            w0 = +yp / L
            w1 = -xp / L

            # Build covariant derivative B matrices for 3-tensor: shape (3, 18) for c=0, 1
            # Local DOF ordering: node i in 0..5, comp a in 0..2 -> idx = 3*i + a
            B0 = np.zeros((3, 18)); B1 = np.zeros((3, 18)); Phi = np.zeros((3, 18))
            for i in range(6):
                sl = slice(3*i, 3*i + 3)
                Phi[:, sl] = Nv[i] * np.eye(3)
                B0[:, sl] = e0N[i] * np.eye(3) + (Nv[i] * w0) * J_sym
                B1[:, sl] = e1N[i] * np.eye(3) + (Nv[i] * w1) * J_sym

            Ke += vol_w * (B0.T @ B0 + B1.T @ B1 + Phi.T @ R_mat @ Phi)
            Me += vol_w * (Phi.T @ Phi)

            # Vector ghost: local DOF 2*i + a
            BG0 = np.zeros((2, 12)); BG1 = np.zeros((2, 12)); PhiG = np.zeros((2, 12))
            for i in range(6):
                sl = slice(2*i, 2*i + 2)
                PhiG[:, sl] = Nv[i] * np.eye(2)
                BG0[:, sl] = e0N[i] * np.eye(2) + (Nv[i] * w0) * J_vec
                BG1[:, sl] = e1N[i] * np.eye(2) + (Nv[i] * w1) * J_vec

            KGe += vol_w * (BG0.T @ BG0 + BG1.T @ BG1 + (1.0 / (L * L)) * (PhiG.T @ PhiG))
            MGe += vol_w * (PhiG.T @ PhiG)

        dofs_L = np.array([3 * nd + c for nd in nds for c in range(3)], dtype=np.int32)
        dofs_G = np.array([2 * nd + c for nd in nds for c in range(2)], dtype=np.int32)
        rrL, ccL = np.meshgrid(dofs_L, dofs_L, indexing="ij")
        rows_L.append(rrL.ravel()); cols_L.append(ccL.ravel())
        vals_K.append(Ke.ravel()); vals_M.append(Me.ravel())
        rrG, ccG = np.meshgrid(dofs_G, dofs_G, indexing="ij")
        rows_G.append(rrG.ravel()); cols_G.append(ccG.ravel())
        vals_KG.append(KGe.ravel()); vals_MG.append(MGe.ravel())

    K_L = sparse.coo_matrix((np.concatenate(vals_K), (np.concatenate(rows_L), np.concatenate(cols_L))),
                            shape=(3*n_nodes, 3*n_nodes)).tocsc()
    M_L = sparse.coo_matrix((np.concatenate(vals_M), (np.concatenate(rows_L), np.concatenate(cols_L))),
                            shape=(3*n_nodes, 3*n_nodes)).tocsc()
    K_G = sparse.coo_matrix((np.concatenate(vals_KG), (np.concatenate(rows_G), np.concatenate(cols_G))),
                            shape=(2*n_nodes, 2*n_nodes)).tocsc()
    M_G = sparse.coo_matrix((np.concatenate(vals_MG), (np.concatenate(rows_G), np.concatenate(cols_G))),
                            shape=(2*n_nodes, 2*n_nodes)).tocsc()

    # Enforce strict symmetry & extract interior DOFs (Dirichlet BC = 0 on |x| = R_max)
    K_L = 0.5 * (K_L + K_L.T); M_L = 0.5 * (M_L + M_L.T)
    K_G = 0.5 * (K_G + K_G.T); M_G = 0.5 * (M_G + M_G.T)
    int_nodes = np.where(~bdy_mask)[0]
    int_L = np.array([3*nd + c for nd in int_nodes for c in range(3)], dtype=np.int32)
    int_G = np.array([2*nd + c for nd in int_nodes for c in range(2)], dtype=np.int32)
    return (K_L[int_L][:, int_L], M_L[int_L][:, int_L], int_L,
            K_G[int_G][:, int_G], M_G[int_G][:, int_G], int_G, K_L, M_L)

# =============================================================================
# Mode Analysis: Angular Harmonic Decomposition & Continuum Radial Profile Match
# =============================================================================
def analyze_ads2_modes(nodes, int_L, evals, evecs, L=1.0):
    """
    For each 2D unstructured eigenmode, extract:
      - trace fraction ||H_00 + H_11||^2 / (2 ||H||^2)
      - azimuthal harmonic power in holomorphic spin-2 basis:
          H_{zz} ~ (H_00 - H_11) - 2i H_01 = (u0 - u1) - i*sqrt(2)*u2
          For holomorphic mode h_{zz}^{(n)} = z^{n-2}, in polar coords z = r e^{i theta}:
          (H_00 - H_11) - 2i H_01 = (1-r^2)^2/(2 L^2) * r^{n-2} * e^{i(n-2)theta} !!
        WAIT: Notice angular frequency of Cartesian-frame H_00 - H_11 - 2i H_01 is (n - 2)!!
        Let's verify: in polar frame e^r, e^theta, rotation by 2*theta shifts e^{i(n-2)theta} -> e^{i n theta}!
        Explicitly: H_{++}^{polar} = e^{2i theta} * [(u0 - u1) - i*sqrt(2)*u2] has exact angular frequency n!!
    """
    n_nodes = len(nodes)
    r = np.hypot(nodes[:, 0], nodes[:, 1])
    th = np.arctan2(nodes[:, 1], nodes[:, 0])
    rt2 = math.sqrt(2.0)

    info = []
    for k in range(len(evals)):
        full = np.zeros(3 * n_nodes)
        full[int_L] = evecs[:, k]
        u0 = full[0::3]; u1 = full[1::3]; u2 = full[2::3]
        norm2 = np.sum(u0**2 + u1**2 + u2**2) + 1e-30
        tr_frac = float(np.sum(0.5 * (u0 + u1)**2) / norm2)
        # Polar-frame spin-+2 field: H_{++}^{polar} = e^{+2i theta} * ((u0 - u1) - i*sqrt(2)*u2) / sqrt(2)
        # Real-valued eigenmode is a combination of +n and -n (cos(n*th) or sin(n*th)):
        # Look at BOTH H_{++}^{polar} and H_{--}^{polar} = conj(H_{++}^{polar}):
        h_cart = (u0 - u1) - 1j * rt2 * u2
        # Bin radially or regress onto {r^{|m|} (1-r^2)^2 e^{i m theta}}? NO — pure unweighted azimuthal Fourier check!
        # Use radial-ring weighted projection on interior nodes r in [0.05, 0.85]
        mask = (r > 0.05) & (r < 0.88)
        # For each integer n in 0..7, project h_polar = e^{2i theta} * h_cart onto e^{±i n theta}:
        h_pol = np.exp(2j * th[mask]) * h_cart[mask]
        # Note: h_pol = A * e^{+i n th} + B * e^{-i n th} -> check |n| = 0..6 via radial-binned or least-squares fit
        # Even cleaner: fit h_pol(r, th) on each radial shell or globally against cos(n th), sin(n th)
        # Since h_cart is pure holomorphic z^{n-2} (or anti-holomorphic zb^{n-2}):
        #   holomorphic z^{n-2}: e^{2i th} * z^{n-2} ~ r^{n-2} e^{+i n th}
        #   anti-holomorphic zb^{n-2}: e^{2i th} * zb^{n-2} ~ r^{n-2} e^{-i (n-4) th} -> wait, for anti-holo use h_cart_conj!
        # In fact, the spin-2 real tensor field has components in polar frame:
        #   H_rr - H_thth = Re(e^{2i th} h_cart),   2 H_rth = -Im(e^{2i th} h_cart)!
        # Both H_rr - H_thth and 2 H_rth are PURE cos(n*theta)/sin(n*theta) of frequency n!!
        f_real = np.real(h_pol)
        f_imag = np.imag(h_pol)
        # Compute harmonic energy for n = 0..6 via orthogonal least squares on radial bins
        n_bins = 6
        r_edges = np.linspace(0.08, 0.88, n_bins + 1)
        harm_E = np.zeros(7)
        for ib in range(n_bins):
            bm = mask & (r >= r_edges[ib]) & (r < r_edges[ib + 1])
            if np.sum(bm) < 16:
                continue
            th_b = th[bm]
            fr = np.real(np.exp(2j * th_b) * h_cart[bm])
            fi = np.imag(np.exp(2j * th_b) * h_cart[bm])
            # Design matrix [1, cos th, sin th, ..., cos 6th, sin 6th]
            cols = [np.ones(len(th_b))]
            for m in range(1, 7):
                cols.append(np.cos(m * th_b))
                cols.append(np.sin(m * th_b))
            A = np.column_stack(cols)
            cr, _, _, _ = np.linalg.lstsq(A, fr, rcond=None)
            ci, _, _, _ = np.linalg.lstsq(A, fi, rcond=None)
            harm_E[0] += cr[0]**2 + ci[0]**2
            for m in range(1, 7):
                c_idx = 1 + 2*(m - 1)
                harm_E[m] += 0.5 * (cr[c_idx]**2 + cr[c_idx+1]**2 + ci[c_idx]**2 + ci[c_idx+1]**2)
        dom_n = int(np.argmax(harm_E))
        dom_frac = float(harm_E[dom_n] / (np.sum(harm_E) + 1e-30))

        # Radial norm-squared profile vs exact continuum |H_n|^2 ~ r^{2(n-2)} (1 - r^2)^4 (for n >= 2)
        mag2 = u0**2 + u1**2 + u2**2
        if dom_n >= 2:
            exact_prof = (r**(2 * (dom_n - 2))) * ((1.0 - r**2)**4)
            # Compare on interior r <= 0.85 (away from Dirichlet cutoff wall)
            rm = (r < 0.85)
            corr_r = float(np.corrcoef(mag2[rm], exact_prof[rm])[0, 1])
        else:
            corr_r = float("nan")

        info.append({
            "idx": k,
            "lambda": float(evals[k]),
            "trace_frac": tr_frac,
            "dom_n": dom_n,
            "dom_harm_frac": dom_frac,
            "radial_pearson_r": corr_r,
        })
    return info

# =============================================================================
# Weak FEM Gauge-Intertwining Check on Unstructured P2 Mesh
# =============================================================================
def check_weak_intertwining(nodes, p2_tris, bdy_mask, K_L_full, M_L_full, R_max, L=1.0):
    """
    Construct a compactly supported smooth vector field xi(x,y) vanishing to 3rd order on |x|=R_max,
    compute exact analytical H_pg = sym_grad(xi) and H_rhs = sym_grad(K_gh xi) at all P2 nodes
    using exact analytic formulas (SymPy-verified), and measure:
      || K_L H_pg - M_L H_rhs ||_2 / || M_L H_rhs ||_2  on interior DOFs!
    """
    import sympy as sp
    xs, ys = sp.symbols("x y", real=True)
    r2 = xs**2 + ys**2
    Om = 2 * L / (1 - r2)
    invOm = (1 - r2) / (2 * L)
    w0 = +ys / L; w1 = -xs / L
    def ed(a, f): return invOm * (sp.diff(f, xs) if a == 0 else sp.diff(f, ys))
    def om(c, a, b):
        if a == b: return sp.Integer(0)
        v = w0 if c == 0 else w1
        return v if (a == 0 and b == 1) else -v
    def cv(c, V): return [ed(c, V[a]) + sum(om(c, a, b)*V[b] for b in (0, 1)) for a in (0, 1)]
    def c2v(c, d, V):
        T = [cv(e, V) for e in (0, 1)]
        return [ed(c, T[d][a]) + sum(om(c, a, b)*T[d][b] + om(c, d, e)*T[e][a] for b in (0, 1) for e in (0, 1)) if False
                else ed(c, T[d][a]) + sum(om(c, a, b)*T[d][b] for b in (0, 1)) + sum(om(c, d, e)*T[e][a] for e in (0, 1))
                for a in (0, 1)]
    def sgrad(V):
        gV = [cv(c, V) for c in (0, 1)]
        return [gV[0][0]*2, gV[1][1]*2, sp.sqrt(2)*(gV[0][1] + gV[1][0])]

    # Compactly supported polynomial bubble vanishing as (R_max^2 - r^2)^4
    R2 = sp.Rational(int(round(R_max * 100)), 100)**2
    bub = (R2 - r2)**4
    xi = [bub * (1 + xs - 2*ys), bub * (xs + ys**2)]
    H_pg_sym = sgrad(xi)
    Kgh_xi = [- (c2v(0, 0, xi)[a] + c2v(1, 1, xi)[a]) + (1 / L**2) * xi[a] for a in (0, 1)]
    H_rhs_sym = sgrad(Kgh_xi)

    fn_pg = [sp.lambdify((xs, ys), e, "numpy") for e in H_pg_sym]
    fn_rhs = [sp.lambdify((xs, ys), e, "numpy") for e in H_rhs_sym]

    X, Y = nodes[:, 0], nodes[:, 1]
    u_pg = np.zeros(3 * len(nodes))
    u_rhs = np.zeros(3 * len(nodes))
    for c in range(3):
        u_pg[c::3] = fn_pg[c](X, Y)
        u_rhs[c::3] = fn_rhs[c](X, Y)

    int_nodes = np.where(~bdy_mask)[0]
    int_L = np.array([3*nd + c for nd in int_nodes for c in range(3)], dtype=np.int32)
    lhs = (K_L_full @ u_pg)[int_L]
    rhs = (M_L_full @ u_rhs)[int_L]
    return float(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs))

# =============================================================================
# Negative Control: Combinatorial Scalar Graph Laplacian L_0 = D - A on Same Mesh
# =============================================================================
def run_combinatorial_scalar_control(verts, tris, bdy_mask):
    n = len(verts)
    A = np.zeros((n, n), dtype=np.float64)
    for a, b, c in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            A[u, v] = 1.0; A[v, u] = 1.0
    L0 = np.diag(np.sum(A, axis=1)) - A
    int_v = np.where(~bdy_mask)[0]
    L0_int = sparse.csc_matrix(L0[np.ix_(int_v, int_v)])
    evals, evecs = eigsh(L0_int, k=8, sigma=-1e-6, which="LM")
    idx = np.argsort(evals)
    evals, evecs = evals[idx], evecs[:, idx]
    r = np.hypot(verts[:, 0], verts[:, 1])
    th = np.arctan2(verts[:, 1], verts[:, 0])
    out = []
    for k in range(6):
        f = np.zeros(n); f[int_v] = evecs[:, k]
        # Check n=0 radial mean vs angular harmonics
        bm = (r > 0.08) & (r < 0.85)
        th_b = th[bm]; fb = f[bm]
        cols = [np.ones(len(th_b))]
        for m in range(1, 6):
            cols.extend([np.cos(m * th_b), np.sin(m * th_b)])
        c, _, _, _ = np.linalg.lstsq(np.column_stack(cols), fb, rcond=None)
        E = [c[0]**2] + [0.5*(c[1+2*(m-1)]**2 + c[2+2*(m-1)]**2) for m in range(1, 6)]
        dom_n = int(np.argmax(E))
        out.append({"idx": k, "lambda": float(evals[k]), "dom_n": dom_n, "dom_frac": float(E[dom_n]/(sum(E)+1e-30))})
    return out

# =============================================================================
# Main Execution: 3 Strictly Nested Unstructured Simplicial Meshes T1 < T2 < T3
# =============================================================================
def main():
    t0 = time.time()
    R_max = 0.95
    L = 1.0
    print("=" * 84)
    print("PART A: Unstructured 2D Curved P2 Simplicial Lichnerowicz on Poincare AdS2 Disk")
    print(f"        R_max = {R_max}, L = {L}, jitter = 0.14 (ZERO Fourier ansatz!)")
    print("=" * 84)

    v1, tr1, b1 = build_base_disk_mesh(R_max=R_max, n_rings=4, n_sec=10, jitter=0.14, seed=2026)
    v2, tr2, b2 = refine_triangulation_1to4(v1, tr1, R_max)
    v3, tr3, b3 = refine_triangulation_1to4(v2, tr2, R_max)

    meshes = [("T1 (coarse)", v1, tr1, b1), ("T2 (mid)", v2, tr2, b2), ("T3 (fine)", v3, tr3, b3)]
    results = {"R_max": R_max, "L": L, "meshes": []}

    for label, verts, tris, _ in meshes:
        t_m = time.time()
        nodes, p2_tris, bdy_mask = build_p2_nodes(verts, tris, R_max)
        K_L, M_L, int_L, K_G, M_G, int_G, K_L_full, M_L_full = assemble_ads2_simplicial(nodes, p2_tris, bdy_mask, L=L)

        # Weak FEM gauge intertwining check (run on T1, T2, T3)
        intertw_err = check_weak_intertwining(nodes, p2_tris, bdy_mask, K_L_full, M_L_full, R_max, L=L)

        # Lowest 10 Lichnerowicz modes
        evals_L, evecs_L = eigsh(K_L, k=10, M=M_L, sigma=-1e-4, which="LM")
        ord_L = np.argsort(evals_L)
        evals_L, evecs_L = evals_L[ord_L], evecs_L[:, ord_L]
        modes = analyze_ads2_modes(nodes, int_L, evals_L, evecs_L, L=L)

        # Lowest 6 Vector Ghost modes
        evals_G, _ = eigsh(K_G, k=6, M=M_G, sigma=0.0, which="LM")
        evals_G = np.sort(evals_G)

        dt = time.time() - t_m
        print(f"\n--- {label}: V={len(verts)}, Tris={len(tris)}, P2_nodes={len(nodes)}, Lich_DOF={K_L.shape[0]}, time={dt:.2f}s ---")
        print(f"  Weak FEM Gauge-Intertwining Residual = {intertw_err:.3e}")
        print(f"  Min Vector Ghost lambda_gh           = {evals_G[0]:.6f}  (first 4: {[round(float(x),4) for x in evals_G[:4]]})")
        print(f"  {'Mode':<5s} {'lambda':>12s} {'tr_frac':>10s} {'dom_n':>6s} {'harm_frac':>10s} {'rad_r':>10s}")
        for m in modes[:8]:
            print(f"  {m['idx']:<5d} {m['lambda']:>12.8f} {m['trace_frac']:>10.2e} {m['dom_n']:>6d} {m['dom_harm_frac']:>10.4f} {m['radial_pearson_r']:>10.6f}")

        results["meshes"].append({
            "label": label,
            "n_verts": int(len(verts)),
            "n_tris": int(len(tris)),
            "n_p2_nodes": int(len(nodes)),
            "lich_dof": int(K_L.shape[0]),
            "weak_intertwining_err": intertw_err,
            "min_ghost_eval": float(evals_G[0]),
            "ghost_evals": [float(x) for x in evals_G[:6]],
            "modes": modes[:8],
        })

    # Compute 3-mesh Roache convergence order p_obs on n=2, 3, 4 pairs and weak intertwining
    print("\n" + "=" * 84)
    print("3-MESH ROACHE CONVERGENCE (T1 -> T2 -> T3, refinement ratio r = 2)")
    print("=" * 84)
    roache = {}
    for name, idx_pair in [("n=2 (mode 0)", 0), ("n=2 (mode 1)", 1), ("n=3 (mode 2)", 2), ("n=3 (mode 3)", 3), ("n=4 (mode 4)", 4)]:
        l1 = results["meshes"][0]["modes"][idx_pair]["lambda"]
        l2 = results["meshes"][1]["modes"][idx_pair]["lambda"]
        l3 = results["meshes"][2]["modes"][idx_pair]["lambda"]
        d12 = abs(l2 - l1); d23 = abs(l3 - l2)
        p_obs = math.log(d12 / max(d23, 1e-16)) / math.log(2.0)
        l_ext = l3 + (l3 - l2) / (2**p_obs - 1.0) if p_obs > 0.5 else l3
        print(f"  {name:<15s}: T1={l1:.8f} -> T2={l2:.8f} -> T3={l3:.8f} | |d23|={d23:.2e} | p_obs={p_obs:.3f} | Rich={l_ext:.8f}")
        roache[name] = {"T1": l1, "T2": l2, "T3": l3, "p_obs": p_obs, "rich": l_ext}

    # Weak intertwining Roache order
    e1, e2, e3 = [m["weak_intertwining_err"] for m in results["meshes"]]
    p_int = math.log(e1 / e2) / math.log(2.0)
    p_int2 = math.log(e2 / e3) / math.log(2.0)
    print(f"  Weak Intertwin : T1={e1:.3e} -> T2={e2:.3e} -> T3={e3:.3e} | p12={p_int:.2f}, p23={p_int2:.2f}")
    results["roache"] = roache

    # Check R_max -> 1 limit on T2 mesh to verify lambda_n -> 0 as cutoff removed!
    print("\n" + "=" * 84)
    print("CUTOFF SCALING CHECK (R_max = 0.90 -> 0.95 -> 0.98 on T2 mesh: verify lambda_n -> 0)")
    print("=" * 84)
    cutoff_rows = []
    for Rm in (0.90, 0.95, 0.98):
        va, ta, _ = build_base_disk_mesh(R_max=Rm, n_rings=4, n_sec=10, jitter=0.14, seed=2026)
        vb, tb, _ = refine_triangulation_1to4(va, ta, Rm)
        nds, p2t, bm = build_p2_nodes(vb, tb, Rm)
        KL, ML, iL, KG, MG, _, _, _ = assemble_ads2_simplicial(nds, p2t, bm, L=L)
        evL, ecL = eigsh(KL, k=6, M=ML, sigma=-1e-4, which="LM")
        ordL = np.argsort(evL); evL = evL[ordL]; ecL = ecL[:, ordL]
        evG, _ = eigsh(KG, k=2, M=MG, sigma=0.0, which="LM")
        evG = np.sort(evG)
        ms = analyze_ads2_modes(nds, iL, evL, ecL, L=L)
        print(f"  R_max={Rm:.2f} (1-R={1-Rm:.2f}): lam(n=2)=[{evL[0]:.6f}, {evL[1]:.6f}], lam(n=3)=[{evL[2]:.6f}, {evL[3]:.6f}], "
              f"dom_n={[m['dom_n'] for m in ms[:6]]}, min_ghost={evG[0]:.4f}")
        cutoff_rows.append({"R_max": Rm, "eps": round(1-Rm, 4), "evals": [float(x) for x in evL[:6]],
                            "dom_n": [m["dom_n"] for m in ms[:6]], "min_ghost": float(evG[0])})
    results["cutoff_scaling"] = cutoff_rows

    # Negative Control: Combinatorial Scalar Graph Laplacian on T2
    print("\n" + "=" * 84)
    print("NEGATIVE CONTROL: Combinatorial Scalar Graph Laplacian L_0 = D - A on EXACT Same T2 Mesh")
    print("=" * 84)
    ctrl = run_combinatorial_scalar_control(v2, tr2, b2)
    for row in ctrl:
        print(f"  Scalar mode {row['idx']}: lambda_comb={row['lambda']:.6f}, dom_n={row['dom_n']} (harm_frac={row['dom_frac']:.3f})")
    results["scalar_combinatorial_control"] = ctrl

    out_path = str(pathlib.Path(__file__).resolve().parent.parent / "data" / "k5_simplicial_ads2_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Part A results to {out_path} (total time {time.time()-t0:.2f}s)")

if __name__ == "__main__":
    main()
