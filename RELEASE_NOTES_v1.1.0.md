# Release `v1.1.0` — Exp. K5: Curved $P_2$ Simplicial Lichnerowicz Discretization-Invariance & Unreduced 3D Kerr–AdS₄ Verification

This minor release adds **Appendix A (Exp. K5)** and **Figure 3** (`fig3_k5_simplicial_bridge.png` + print edition) to the 17-page manuscript [`paper/kerr_1loop_quantum_gravity_2026.pdf`](paper/kerr_1loop_quantum_gravity_2026.pdf), expanding the non-circular reproducibility harness from **`24/24` → `32/32` audit gates** (`56/56` tracked SHA-256 checksums verified).

All `v1.0.0` experiments (`K1`, `K2`, `K3`, `K3-Deep`, `K3-EP`, `K4`), raw datasets, and Figures 1–2 remain bit-for-bit intact.

---

## What Is New in `v1.1.0`

### 1. Exact Symbolic & Bolt-Regular Weak-Form Proofs (`src/k5_simplicial_bridge_sympy.py`)
- **2D Poincaré $\mathrm{AdS}_2$ (SymPy exact `0 == 0`):** verifies torsion $= 0$, $R_{ab} = (-1/L^2)\delta_{ab}$, pure-gauge intertwining $\mathcal{O}_{\mathrm{EH}}^{2\mathrm{D}}(\nabla_{(a}\xi_{b)}) = \nabla_{(a}(K_{\mathrm{gh}}^{2\mathrm{D}}\xi)_{b)}$, holomorphic TT zero modes $h_{zz}^{(n)} = z^{n-2}$ ($n=2,3,4$), and $(1-r^2)^4 = (1+z_{\mathrm{rad}}/2)^{-4}$.
- **4D Rotating Kerr–$\mathrm{AdS}_4$ Stokes weak-vs-strong equivalence:** `5.325e-16` (10-tensor Lichnerowicz) and `7.661e-16` (4-vector ghost) in strictly real $\mathcal{PT}$-symmetric bases (`max_im = 0.0`).
- **Exact 3D $\mathrm{SO}(2)$ bolt-desingularized Cartesian tetrad:** cancels the $1/y$ horizon-bolt spin-connection singularity identically ($|\omega_{\mathrm{old}}(10^{-5})| = 6.63\times 10^4 \to |\tilde{\omega}(10^{-5})| = 2.2305$) with 3D complex-bilinear Stokes mismatch `1.052e-13` (10-tensor) and `1.429e-13` (4-vector).

### 2. Stage K5A — Unstructured 2D Poincaré $\mathrm{AdS}_2$ Curved $P_2$ Disk (`src/k5_simplicial_ads2_unstructured.py`)
- Three strictly nested jittered (`jitter = 0.14`) unstructured Delaunay $P_2$ meshes $T_1 \prec T_2 \prec T_3$ (`160 → 640 → 2,560` tris) with **zero azimuthal Fourier ansatz**:
  - Zero $n = 0, 1$ traceless near-zero modes; spontaneous doubly-degenerate traceless pairs for $n = 2, 3, 4, 5$ ($p_{\mathrm{obs}} = 3.822, 3.738, 3.769$, radial Pearson $r = 0.999999$); cutoff collapse $\lambda(n=2): 0.0470 \to 0.00724 \to 0.000604$ ($R_{\max} = 0.90 \to 0.98$); 2-vector ghost gap $\ge +2.044/L^2$.
- **Combinatorial scalar negative control ($L_0 = D - A$ on identical $T_2$ mesh):** ground state collapses to $n = 0$ ($\lambda_{\mathrm{comb}} = 0.1698$, purity `0.9982`) followed by $n = 1$, destroying $\mathrm{SL}(2,\mathbb{R})$ $|n|\ge 2$ protection.

### 3. Stage K5B — Full-Spacetime 4D Rotating Kerr–$\mathrm{AdS}_4$ Simplicial $P_2$ (`src/k5_simplicial_kerr_ads4_2d.py`)
- Three strictly nested jittered ($\pm 16\%$) curved $P_2$ triangulations $M_1 \prec M_2 \prec M_3$ (`64 → 256 → 1,024` tris, `20,256` DOFs) at $r_+/L = 0.50$ with **zero continuum Schwarzian ansatz**:
  - 3-mesh convergence at $T_H = 0.001$ vs. Exp. K3 Chebyshev: **`0.00557%`** ($n=2$), **`0.01435%`** ($n=3$), **`0.02938%`** ($n=4$); Roache $p_{\mathrm{obs}} = 2.68, 3.39, 3.47$.
  - Multi-temperature $T_H \to 0$ slopes on $M_3$ vs. Theorem 1 ($b_n = 4.5\pi |n|$): **`0.0243%`** ($n=2$), **`0.0639%`** ($n=3$), **`0.1269%`** ($n=4$); ratios $\lambda_3/\lambda_2 \to \mathbf{1.50060}$ (`0.040%`) and $\lambda_4/\lambda_2 \to \mathbf{2.00206}$ (`0.103%`).
  - $n_\tau = 1$ $\mathrm{SL}(2,\mathbb{R})$ protection (zero positive modes in $(0, 1)$) and recovery of the negative $U(1)_\phi$ rotational mode at $\sigma_r = 0.08$ (`-0.034061` vs. `-0.034171`, **`0.322%`** error).
  - Exact covariant $L^2$ audits on $M_3$ ($n=2$): `H++ = 0.999985`, `tr = 2.26e-17`, `div/grad = 1.64e-4`, bolt polar flatness **`0.158%`**, equatorial $(1+z/2)^{-4}$ Pearson $r = \mathbf{0.999995}$, and 4-vector ghost floor $\ge \mathbf{+6.0147/L^2} > +5.25/L^2$.

### 4. Stage K5C — Unreduced 3D $(X,Y,\theta)$ Tetrahedral $P_2$ Kerr–$\mathrm{AdS}_4$ (`src/k5_simplicial_kerr_ads4_3d.py`, `src/k5_simplicial_kerr_ads4_3d_ghost.py`)
- Drops the $e^{i n_\tau \kappa\tau}$ Fourier ansatz and horizon-bolt boundary conditions **completely** on conforming unstructured jittered 10-node $P_2$ tetrahedral meshes $C_1 \to C_2 \to C_3$ (`720 → 1,632 → 2,496` tets, `32,841` complex DOFs, $\|\mathbf{K}-\mathbf{K}^T\|/\|\mathbf{K}\| = 5.36\times 10^{-17}$):
  - Zero positive spin-2 modes below $n_\tau = 2$ on all three 3D meshes; spontaneous degenerate real pairs ($\operatorname{Im}\lambda \sim 10^{-18}$) for $n_\tau = 2..6$: $C_3$ $n=2$ reaches **`+0.02873`** (**`1.73%`** vs. Chebyshev, radial $r = \mathbf{0.99994}$, interior-bolt polar dev `2.16%`).
  - **Unreduced 3D 4-vector ghost exclusion across all $n_\tau \in \mathbb{Z}$ simultaneously:** $\lambda_{\mathrm{gh}}^{3\mathrm{D}} \ge \mathbf{+6.0534/L^2} > +5.25/L^2$ (`even_u` & `odd_u`).
  - **Polar-resolved ($N_\theta = 8$, `3,456` tets, `44,597` DOFs) unreduced 3D check:** spontaneously recovers a doubly-degenerate real negative `dom_n = 1` $U(1)_\phi$ pair (`V3+ = 0.766`, `H++ = 0.558`, `tr = 2.1e-15`) beneath simultaneous $n_\tau = 2, 3$ Schwarzian pairs.
  - **3D combinatorial scalar negative control ($L_0 = D - A$ on identical $C_1$ tet mesh):** collapses to $n = 0$ ground state (`0.9139`, purity `0.9993`) followed by $n = 1$.

### 5. Publication Figure 3 & Verification Harness
- Added [`src/render_fig3_k5_simplicial_bridge.py`](src/render_fig3_k5_simplicial_bridge.py) generating Dark OLED (`figures/fig3_k5_simplicial_bridge.png`) and White Print (`figures/fig3_k5_simplicial_bridge_print.png` / `paper/fig3_k5_simplicial_bridge_print.png`).
- Recompiled 17-page [`paper/kerr_1loop_quantum_gravity_2026.pdf`](paper/kerr_1loop_quantum_gravity_2026.pdf) (Appendix A, Table 7, Figure 3).
- Verified cleanly with `bash reproduce_all.sh --verify-fast`: **`32/32` non-circular gates PASS**, `0` C++20 warnings, **`56/56` SHA-256 digests OK**.
