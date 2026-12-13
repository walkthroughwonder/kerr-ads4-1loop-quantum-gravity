# Non-Perturbative One-Loop Quantum Gravity on Rotating 4D Kerr and Kerr–AdS₄ Black Holes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24717015.svg)](https://doi.org/10.5281/zenodo.24717015)

Standalone, zero-circularity computational and analytical suite (**v1.2.0**) for non-perturbative two-dimensional $(r, \theta)$ and unreduced three-dimensional $(X, Y, \theta)$ one-loop quantum gravity on rotating 4D Euclidean Kerr and Kerr–AdS₄ spacetimes (C++20 + Python/SymPy/SciPy, zero background subtraction, zero finite differences in tetrad/spin-connection/curvature assembly via forward-mode `ComplexDual` autodiff and exact subtraction-free horizon-Taylor $\Delta_r(r_+ + y)$ factorization to $10^{-16}$).

- **Zenodo Concept DOI (all versions — resolves to latest `v1.2.0`):** [`10.5281/zenodo.24717015`](https://doi.org/10.5281/zenodo.24717015) · **Prior `v1.0.0` DOI:** [`10.5281/zenodo.24717016`](https://doi.org/10.5281/zenodo.24717016)
- **Paper PDF (21 pp., Theorems 1–3, Figs. 1–4, Appendix A):** [`paper/kerr_1loop_quantum_gravity_2026.pdf`](paper/kerr_1loop_quantum_gravity_2026.pdf)
- **LaTeX Source:** [`paper/paper.tex`](paper/paper.tex) & [`paper/references.bib`](paper/references.bib)
- **Release Notes (`v1.2.0`):** [`RELEASE_NOTES_v1.2.0.md`](RELEASE_NOTES_v1.2.0.md)
- **Pinned Dependencies:** [`requirements.txt`](requirements.txt)
- **Audit Gate:** `40/40` non-circular verification checks (`bash reproduce_all.sh --verify-fast`)

---

## Key Results

| Experiment | Summary | Headline Verified Numbers | Code |
| :--- | :--- | :--- | :--- |
| **Exp. K1** | 2D $(r,\theta)$ rotating 4D Kerr scalar heat kernel inside the exact Kay–Wald velocity-of-light cavity ($r_{\max} < r_{\mathrm{VLS}}^{\mathrm{exact}}$), polar Weyl anomaly sign-flip & superradiant negative control | 3-mesh $p_{\mathrm{obs}} = 4.008$ (bolt) / $3.981$ (interior); 144-cell 2D Pearson $r = 1.000000$; negative pole match $+0.026\%$; un-diluted cavity error $-0.0206\%$ (`RF3`), $+0.0451\%$ (`FREE_A2`), $+0.0124\%$ (`FREE_A0_A2Z`), $-0.237\%$ (`FREE3_TRUE`) at $\chi=0.60$ ($58.6\%$ cavity fraction; pre-Richardson $\sigma_{\mathrm{disc}} = 3.03\%$; combined total $-0.0121\%$ vs. Sen's $+1/45$); immediate breakdown for $r_{\max} > r_{\mathrm{VLS}}^{\mathrm{exact}}$ | [`src/kerr_2d_scalar_hk.cpp`](src/kerr_2d_scalar_hk.cpp), [`src/k1_analyze_2d_heat_kernel.py`](src/k1_analyze_2d_heat_kernel.py) |
| **Exp. K2** | 10–14 digit non-perturbative 4D Kerr Gross–Perry–Yaffe negative mode flow $\lambda_{\mathrm{GPY}}(a/M)$ across $0 \le a/M \le 0.99$ & real-section $\alpha/M \le 1.20$ | Schwarzschild $\lambda M^2 = -0.19191426252302$ ($|G_3-G_2|=3.6\times 10^{-14}$); $\chi=0.99$: $-2.013826920818$ ($\mathrm{tr}=4\times 10^{-15}$, $\mathrm{div}=1\times 10^{-11}$); smooth across Davies point $\chi_D = \sqrt{2\sqrt{3}-3}$ | [`src/k2_kerr_gpy_negative_mode.py`](src/k2_kerr_gpy_negative_mode.py) |
| **Exp. K3 (Flagship)** | First full-spacetime 2D $(r,\theta)$ numerical construction of near-extremal 4D Kerr–AdS₄ Schwarzian & negative $U(1)_\phi$ rotational Lichnerowicz towers + Theorem 1 + converged $(48\times 16)$ subleading audit + normalizable Bochner vector-ghost exclusion | Theorem 1 via $G C_{\mathrm{Sch}}\Xi_{\mathrm{ext}} \equiv r_+ L_2^2$ giving $\lambda_n^{\mathrm{Sch}} = \frac{3\pi |n|}{r_+}(1 - r_+^2/L^2)T_H$ (verified to $2.3\times 10^{-5}$ across $r_+/L \in [0.10, 0.55] \to 6\pi$ flat Kerr); NHEK polar constancy $0.19\%$; converged $(48\times 16)$ purely analytic $O(T_H^2)$ law (`M4` beats `M3` by $5.1\times$–$12.1\times$ across all $n_\tau=2,3,4$; $c_n = \alpha_2 n^2 + \alpha_1 |n|$ predicts $c_4$ to $0.0081\%$); normalizable $r^{-2}$ 4-vector ghosts $\ge +6.023/L^2$ obeying exact Bochner floor $\Delta_H + 6/L^2 \ge +6.00/L^2$ (continuum edge $+25/(4L^2) = +6.25/L^2$) | [`src/k3_kerr_ads4_schwarzian_modes.py`](src/k3_kerr_ads4_schwarzian_modes.py), [`src/k3_deep_subleading_and_rotational.py`](src/k3_deep_subleading_and_rotational.py), [`src/02_nhek_schwarzian_analytic_proof.py`](src/02_nhek_schwarzian_analytic_proof.py) |
| **Exp. K4** | 2D rotating 4D Kerr Dirac ($s=1/2$) twisted co-rotating spin-structure control | Exact 2D Lichnerowicz–Weitzenböck ($1.0$–$2.8\times 10^{-12}$); physical anti-periodic ($\tilde{n}_\tau = \tfrac{1}{2}$, $\lambda_0 = +1.715303905073 - 0.196697452638i$, $|G_3-G_2|=4.26\times 10^{-14}$) vs. fair all-odd periodic ($\tilde{n}_\tau = 0$, $7.79\times 10^{-3}$): $1.83\times 10^{11}\times$ separation | [`src/k4_kerr_dirac_spin_structure.py`](src/k4_kerr_dirac_spin_structure.py) |
| **Exp. K5 (Appendix A)** | Independent curved-metric $P_2$ simplicial FEM discretization-invariance verification on unstructured 2D $\mathrm{AdS}_2$, 2D $(y,\theta)$ Kerr–AdS₄, and unreduced 3D $(X,Y,\theta)$ tetrahedral Kerr–AdS₄ (**zero $\tau$-Fourier ansatz, zero bolt BCs**), plus combinatorial & metric-weighted scalar controls | Stokes mismatch `5.3e-16` / `7.7e-16` (2D), `1.05e-13` / `5.15e-15` (3D); 2D FEM $M_3$ vs. Cheb: `0.0056%` ($n=2$), `0.0144%` ($n=3$), `0.0294%` ($n=4$); $T_H\to 0$ slopes `0.024%–0.127%` vs. Thm 1; $n=1$ $\mathrm{SL}(2,\mathbb{R})$ protected & $\lambda_{\mathrm{rot}}$ `0.322%`; normalizable $w_2$ ghosts $\ge +6.025/L^2$ (2D) & $\ge +6.085/L^2$ (3D); unreduced 3D $C_3$ (`2,496` tets, `32,841` DOFs): zero $n=0,1$ positive modes, $n=2$ `1.73%`, $r=0.99994$; both combinatorial $L_0$ and metric-weighted scalar FEM (`n0=+2.54 < n1=+2.92 < n2=+3.12`) lack $|n|\ge 2$ protection | [`src/k5_simplicial_bridge_sympy.py`](src/k5_simplicial_bridge_sympy.py), [`src/k5_simplicial_ads2_unstructured.py`](src/k5_simplicial_ads2_unstructured.py), [`src/k5_simplicial_kerr_ads4_2d.py`](src/k5_simplicial_kerr_ads4_2d.py), [`src/k5_simplicial_kerr_ads4_3d.py`](src/k5_simplicial_kerr_ads4_3d.py), [`src/k5_simplicial_kerr_ads4_3d_ghost.py`](src/k5_simplicial_kerr_ads4_3d_ghost.py) |
| **Exp. K6 (v1.2 Theorem 2)** | First-principles $\eta$-Krein rational norm & zero-parameter Matched Asymptotic Expansion (MAE) theorem for $b_1^{\mathrm{rot}}(r_+/L)$ across all 13 radii $x \in [0.00, 0.57]$ | Exact $K^T = \eta K \eta$ (`2.4e-18`), exact closed-form extremal $U(1)_\phi$ zero mode, exact cancellation of $\arctan(a_{\mathrm{ext}})$ giving $\mathcal{N}_{\mathrm{Krein}}(x) = -\frac{6x^2(1-x^2)^2}{1+6x^2-3x^4}$; zero Frobenius log obstruction; zero-param MAE matches fixed-$\sigma_r$ 4-octave PDE (`log+quad`) to **`0.021%–0.147%`** across all 9 core radii (`0.204%–0.349%` down to $x=0.05$); **`b_2/b_1 = 1.99990–2.00050`** (`52×14`); exact flat-Kerr cancellation (`3.8e-7`) & 4-octave $O(T_H^2)$ proof ($\lambda_1/T_H^2 \to -77$) | [`src/k6_rotational_krein_mae_theorem.py`](src/k6_rotational_krein_mae_theorem.py), [`src/03_rotational_kk_analytic_check.py`](src/03_rotational_kk_analytic_check.py) |
| **Exp. K7 (v1.2 Theorem 3)** | Definitive non-Hermitian Jordan-block, complex-$T_H$ monodromy, Krein collision, Hawking–Reall / KSW boundary & actual 5,022-DOF FEM action-Hessian phase continuity across $T_{\mathrm{EP}} = 0.01779818$ | Covariant $L^2$ FEM `M2` exponents $\alpha = 0.4995$, $\gamma = 0.9989$; complex-$T_H$ monodromy swap **`1.01e-11`** vs. control **`6.37e-12`**; archived TT audits (`38×14` `div=1.8e-6`, `col=0.99994`, $\sigma_r$ spread `1.2e-5`); `M3` witness `0.0043%`/`0.0027%` (`w_2` ghost `+6.176/+7.034/L²`); Hermitian real-section annihilation (`3.4e-18`) + 21-step `complex128` deformation; Branch-2 positive-Krein (`+0.594`) GPY bound state; post-EP pair crosses $+2.25/L^2$ inside $\Omega_H L > 1$ (zero discrete pairs in $\Omega_H L \le 1$); actual 5,022-DOF FEM `M2` Hessian $S_2$ smoothly `(-,+)` (`[-3.877 -> -3.872, +0.245 -> +0.245]`, zero Stokes jump, continuous phase `+1`) | [`src/k3_pt_exceptional_point.py`](src/k3_pt_exceptional_point.py), [`src/k7_ep_jordan_monodromy_hessian.py`](src/k7_ep_jordan_monodromy_hessian.py) |

---

## Repository Structure

```text
├── paper/                 # JHEP/PRD LaTeX manuscript (paper.tex, references.bib) & compiled 21-pp. PDF
├── src/                   # C++20 heat-kernel engine, SymPy proofs, Zero-FD Lichnerowicz/Dirac/FEM solvers & plotters
├── data/                  # Raw multi-mesh/multi-grid JSON datasets for K1, K2, K3, K3-Deep, K3-EP, K4, K5A/B/C, K6, K7
├── figures/               # Publication figures (Dark OLED + White Print PNGs for Figs. 1–4)
├── requirements.txt       # Pinned Python dependencies (numpy, scipy, sympy, matplotlib)
├── reproduce_all.sh       # One-command verification (--verify-fast) & full recomputation (--full)
├── MANIFEST_SHA256.txt    # Cryptographic checksums for all tracked source, data, figure, and paper files
├── RELEASE_NOTES_v1.2.0.md# Full changelog & peer-review audit closure
├── CITATION.cff           # Machine-readable citation metadata
└── LICENSE                # MIT License
```

## Quick Verification (`~70 s`)

```bash
bash reproduce_all.sh --verify-fast
```

This auto-detects a Python 3 environment with `numpy`/`scipy`/`sympy`, compiles `src/kerr_2d_scalar_hk.cpp` under `-O3 -std=c++20 -Wall -Wextra -Wpedantic` (0 warnings), executes all exact symbolic & Stokes proofs (`00..03`, `k5_simplicial_bridge_sympy.py`, `k6_rotational_krein_mae_theorem.py --verify-only`, and `k7_ep_jordan_monodromy_hessian.py --verify-only` including the live 5,022-DOF FEM `M2` action-Hessian check), verifies 2D vs. Carter equivalence ($10^{-16}$) and zero-FD `ComplexDual` tetrad identities ($10^{-16}$), re-runs K1 analysis and K4 live 3-grid Dirac solves, checks all **`40/40`** non-circular audit gates (K1–K7 + `8/8` figure files), and validates `MANIFEST_SHA256.txt`. Pass `--full` to re-run the C++20 K1 3-mesh suite, K2–K5 solvers, K6 13-radius MAE, K7 6-point FEM `M2` Hessian, and all four publication figures (preserving the archived heavy multi-hour K6 `52×14` PDE and K7 monodromy/homotopy/Hawking–Reall sweep blocks in `data/`).

## Citation & License

MIT License (see [`LICENSE`](LICENSE)) and [`CITATION.cff`](CITATION.cff). Author: **Edwin Rosero** (computational architecture and verification assisted by Google Gemini 4).
