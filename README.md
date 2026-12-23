# Non-Perturbative One-Loop Quantum Gravity on Rotating 4D Kerr and Kerr–AdS₄ Black Holes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24717015.svg)](https://doi.org/10.5281/zenodo.24717015)

Standalone, zero-circularity computational and analytical suite (**v1.3.0**) for non-perturbative two-dimensional $(r, \theta)$ and unreduced three-dimensional $(X, Y, \theta)$ one-loop quantum gravity on rotating 4D Euclidean Kerr and Kerr–AdS₄ spacetimes (C++20 + Python/SymPy/SciPy, zero background subtraction, zero finite differences in tetrad/spin-connection/curvature assembly via forward-mode `ComplexDual` autodiff and exact subtraction-free horizon-Taylor $\Delta_r(r_+ + y)$ factorization to $10^{-16}$).

- **Zenodo Concept DOI (all versions — resolves to latest `v1.3.0`):** [`10.5281/zenodo.24717015`](https://doi.org/10.5281/zenodo.24717015) · **Prior `v1.0.0` DOI:** [`10.5281/zenodo.24717016`](https://doi.org/10.5281/zenodo.24717016)
- **Paper PDF (23 pp., Theorems 1–3, Figs. 1–4, Tables 1–8, Appendix A):** [`paper/kerr_1loop_quantum_gravity_2026.pdf`](paper/kerr_1loop_quantum_gravity_2026.pdf)
- **LaTeX Source:** [`paper/paper.tex`](paper/paper.tex) & [`paper/references.bib`](paper/references.bib)
- **Release Notes (`v1.3.0`):** [`RELEASE_NOTES_v1.3.0.md`](RELEASE_NOTES_v1.3.0.md) (prior [`RELEASE_NOTES_v1.2.0.md`](RELEASE_NOTES_v1.2.0.md))
- **Pinned Dependencies:** [`requirements.txt`](requirements.txt)
- **Audit Gate:** `44/44` non-circular verification checks (`bash reproduce_all.sh --verify-fast`)

---

## Key Results

| Experiment | Summary | Headline Verified Numbers | Code |
| :--- | :--- | :--- | :--- |
| **Exp. K1** | 2D $(r,\theta)$ rotating 4D Kerr scalar heat kernel inside the exact Kay–Wald velocity-of-light cavity ($r_{\max} < r_{\mathrm{VLS}}^{\mathrm{exact}}$), polar Weyl anomaly sign-flip & superradiant negative control | 3-mesh $p_{\mathrm{obs}} = 4.008$ (bolt) / $3.981$ (interior); 144-cell 2D Pearson $r = 1.000000$; negative pole match $+0.026\%$; un-diluted cavity error $-0.0206\%$ (`RF3`), $+0.0451\%$ (`FREE_A2`), $+0.0124\%$ (`FREE_A0_A2Z`), $-0.237\%$ (`FREE3_TRUE`) at $\chi=0.60$ ($58.6\%$ cavity fraction; pre-Richardson $\sigma_{\mathrm{disc}} = 3.03\%$; combined total $-0.0121\%$ vs. Sen's $+1/45$); immediate breakdown for $r_{\max} > r_{\mathrm{VLS}}^{\mathrm{exact}}$ | [`src/kerr_2d_scalar_hk.cpp`](src/kerr_2d_scalar_hk.cpp), [`src/k1_analyze_2d_heat_kernel.py`](src/k1_analyze_2d_heat_kernel.py) |
| **Exp. K2** | 10–14 digit non-perturbative 4D Kerr Gross–Perry–Yaffe negative mode flow $\lambda_{\mathrm{GPY}}(a/M)$ across $0 \le a/M \le 0.99$ & real-section $\alpha/M \le 1.20$ | Schwarzschild $\lambda M^2 = -0.19191426252302$ ($|G_3-G_2|=3.6\times 10^{-14}$); $\chi=0.99$: $-2.013826920818$ ($\mathrm{tr}=4\times 10^{-15}$, $\mathrm{div}=1\times 10^{-11}$); smooth across Davies point $\chi_D = \sqrt{2\sqrt{3}-3}$ | [`src/k2_kerr_gpy_negative_mode.py`](src/k2_kerr_gpy_negative_mode.py) |
| **Exp. K3 (Flagship)** | First full-spacetime 2D $(r,\theta)$ numerical construction of near-extremal 4D Kerr–AdS₄ Schwarzian & negative $U(1)_\phi$ rotational Lichnerowicz towers + Theorem 1 + converged $(48\times 16)$ subleading audit + normalizable Bochner vector-ghost exclusion | Theorem 1 via $G C_{\mathrm{Sch}}\Xi_{\mathrm{ext}} \equiv r_+ L_2^2$ giving $\lambda_n^{\mathrm{Sch}} = \frac{3\pi |n|}{r_+}(1 - r_+^2/L^2)T_H$ (verified to $2.3\times 10^{-5}$ across $r_+/L \in [0.10, 0.55] \to 6\pi$ flat Kerr); NHEK polar constancy $0.19\%$; converged $(48\times 16)$ purely analytic $O(T_H^2)$ law (`M4` beats `M3` by $5.1\times$–$12.1\times$ across all $n_\tau=2,3,4$; $c_n = \alpha_2 n^2 + \alpha_1 |n|$ predicts $c_4$ to $0.0081\%$); normalizable $r^{-2}$ 4-vector ghosts $\ge +6.023/L^2$ obeying exact Bochner floor $\Delta_H + 6/L^2 \ge +6.00/L^2$ (continuum edge $+25/(4L^2) = +6.25/L^2$) | [`src/k3_kerr_ads4_schwarzian_modes.py`](src/k3_kerr_ads4_schwarzian_modes.py), [`src/k3_deep_subleading_and_rotational.py`](src/k3_deep_subleading_and_rotational.py), [`src/02_nhek_schwarzian_analytic_proof.py`](src/02_nhek_schwarzian_analytic_proof.py) |
| **Exp. K4** | 2D rotating 4D Kerr Dirac ($s=1/2$) twisted co-rotating spin-structure control | Exact 2D Lichnerowicz–Weitzenböck ($1.0$–$2.8\times 10^{-12}$); physical anti-periodic ($\tilde{n}_\tau = \tfrac{1}{2}$, $\lambda_0 = +1.715303905073 - 0.196697452638i$, $|G_3-G_2|=4.26\times 10^{-14}$) vs. fair all-odd periodic ($\tilde{n}_\tau = 0$, $7.79\times 10^{-3}$): $1.83\times 10^{11}\times$ separation | [`src/k4_kerr_dirac_spin_structure.py`](src/k4_kerr_dirac_spin_structure.py) |
| **Exp. K5 (Appendix A)** | Independent curved-metric $P_2$ simplicial FEM discretization-invariance verification on unstructured 2D $\mathrm{AdS}_2$, 2D $(y,\theta)$ Kerr–AdS₄, and unreduced 3D $(X,Y,\theta)$ tetrahedral Kerr–AdS₄ (**zero $\tau$-Fourier ansatz, zero bolt BCs**), plus combinatorial & metric-weighted scalar controls | Stokes mismatch `5.3e-16` / `7.7e-16` (2D), `1.05e-13` / `5.15e-15` (3D); 2D FEM $M_3$ vs. Cheb: `0.0056%` ($n=2$), `0.0144%` ($n=3$), `0.0294%` ($n=4$); $T_H\to 0$ slopes `0.024%–0.127%` vs. Thm 1; $n=1$ $\mathrm{SL}(2,\mathbb{R})$ protected & $\lambda_{\mathrm{rot}}$ `0.322%`; normalizable $w_2$ ghosts $\ge +6.025/L^2$ (2D) & $\ge +6.085/L^2$ (3D); unreduced 3D $C_3$ (`2,496` tets, `32,841` DOFs): zero $n=0,1$ positive modes, $n=2$ `1.73%`, $r=0.99994$; both combinatorial $L_0$ and metric-weighted scalar FEM (`n0=+2.54 < n1=+2.92 < n2=+3.12`) lack $|n|\ge 2$ protection | [`src/k5_simplicial_bridge_sympy.py`](src/k5_simplicial_bridge_sympy.py), [`src/k5_simplicial_ads2_unstructured.py`](src/k5_simplicial_ads2_unstructured.py), [`src/k5_simplicial_kerr_ads4_2d.py`](src/k5_simplicial_kerr_ads4_2d.py), [`src/k5_simplicial_kerr_ads4_3d.py`](src/k5_simplicial_kerr_ads4_3d.py), [`src/k5_simplicial_kerr_ads4_3d_ghost.py`](src/k5_simplicial_kerr_ads4_3d_ghost.py) |
| **Exp. K6 (`v1.3.0` Exact Theorem 2)** | Exact closed-form Universal 4D Kerr–AdS₄ Rotational Eigenvalue Theorem, exact closed-form 10-comp exterior graviton zero mode $H_{\mathrm{ext}}(r,u;x)$, and exact general-$|n|$ NHEK zero modes $H_0^{(n)}$ across all 13 radii $x \in [0.00, 0.57]$ | Proved `0 == 0` in SymPy: $\lambda_n^{\mathrm{rot}} = -\frac{24\pi |n| x^2}{r_+(1+3x^4)} T_H = -\frac{3|n|}{r_+^2}(\partial\ln r_+/\partial T_H)_{\Omega_H}^{\mathrm{ext}} T_H + O(T_H^2\ln T_H^{-1})$ (exact $\arctan(a_{\mathrm{ext}})$ cancellation in both $\mathcal{N}_{\mathrm{Krein}}(x)$ and $J_{\mathrm{NHEK}}+J_W$); closed-form $H_{\mathrm{ext}}$ verified `0 == 0` in SymPy & to `3.37e-15` (`Dual2`, live BVP $J_W(0.30)$ `4.04e-09`); matches fixed-$\sigma_r$ 4-octave PDE to **`0.0043%`** ($x=0.50$), **`0.0095%`** ($x=0.55$, `56×16`), and **`0.004%–0.131%`** across $x \in [0.10, 0.55]$; **`b_2/b_1 = 1.99990–2.00050`** (`52×14`); exact flat-Kerr $J_{\mathrm{tot}}(0) \equiv 0$, $b_1 r_+/x^2 \to -24\pi$, and $-6\pi|n|$ limit at $x \to 1/\sqrt{3}$ | [`src/k6_rotational_krein_mae_theorem.py`](src/k6_rotational_krein_mae_theorem.py), [`src/03_rotational_kk_analytic_check.py`](src/03_rotational_kk_analytic_check.py) |
| **Exp. K7 (`v1.3.0` Theorem 3)** | Infinite higher-harmonic $\mathcal{PT}$-breaking EP tower $T_{\mathrm{EP}}(r_+/L, n_\tau) \simeq \omega_*(r_+/L)/(2\pi n_\tau) \to 0^+$, $n_\tau=1,2$ Jordan-block/monodromy, Krein GPY collision, Hawking–Reall / KSW boundary & all-harmonic actual FEM action-Hessian phase continuity | Infinite tower mapped $n_\tau = 1..5, 8$ at $r_+/L = 0.50$ ($\omega_{\mathrm{EP}} \to 0.1131$, `n=5` 7-digit grid-invariant) & $r_+/L \in \{0.30, 0.40, 0.50, 0.55\}$ ($n_\tau=1..3$, all 16 EPs strictly $\Omega_H L > 1$); covariant $L^2$ FEM `M2` exponents ($n=1$: $\alpha=0.4995, \gamma=0.9989$; $n=2$: $\alpha=0.5122, \gamma=1.0244$); complex-$T_H$ monodromy swaps **`1.01e-11`** ($n=1$) & **`1.01e-12`** ($n=2$); FEM witnesses `0.0043%` ($M_3, n=1$) & `0.0291%` ($M_2, n=2$); Hermitian control (`3.4e-18`); post-EP pair crosses $+2.25/L^2$ inside $\Omega_H L > 1$ (zero discrete pairs in $\Omega_H L \le 1$); actual `5,022 / 5,008 / 4,991`-DOF FEM `M2` Hessians $S_2$ smoothly `(-,+)` for **ALL $n_\tau = 1, 2, 3$** (`sym <= 5.4e-18`, zero Stokes jump, universal continuous phase `+1`) | [`src/k3_pt_exceptional_point.py`](src/k3_pt_exceptional_point.py), [`src/k7_ep_jordan_monodromy_hessian.py`](src/k7_ep_jordan_monodromy_hessian.py) |

---

## Repository Structure

```text
├── paper/                 # JHEP/PRD LaTeX manuscript (paper.tex, references.bib) & compiled 23-pp. PDF
├── src/                   # C++20 heat-kernel engine, SymPy proofs, Zero-FD Lichnerowicz/Dirac/FEM solvers & plotters
├── data/                  # Raw multi-mesh/multi-grid JSON datasets for K1, K2, K3, K3-Deep, K3-EP, K4, K5A/B/C, K6, K7
├── figures/               # Publication figures (Dark OLED + White Print PNGs for Figs. 1–4)
├── requirements.txt       # Pinned Python dependencies (numpy, scipy, sympy, matplotlib)
├── reproduce_all.sh       # One-command verification (--verify-fast) & full recomputation (--full)
├── MANIFEST_SHA256.txt    # Cryptographic checksums for all tracked source, data, figure, and paper files
├── RELEASE_NOTES_v1.3.0.md# Full v1.3.0 changelog (Exact Theorem 2 & Infinite Higher-Harmonic EP Tower)
├── RELEASE_NOTES_v1.2.0.md# Archived v1.2.0 changelog & peer-review audit closure
├── CITATION.cff           # Machine-readable citation metadata
└── LICENSE                # MIT License
```

## Quick Verification (`~125 s`)

```bash
bash reproduce_all.sh --verify-fast
```

This auto-detects a Python 3 environment with `numpy`/`scipy`/`sympy`, compiles `src/kerr_2d_scalar_hk.cpp` under `-O3 -std=c++20 -Wall -Wextra -Wpedantic` (0 warnings), executes all exact symbolic & Stokes proofs (`00..03`, `k5_simplicial_bridge_sympy.py`, `k6_rotational_krein_mae_theorem.py --verify-only` running live global 3-variable `(r, u, a_ext)` `0 == 0` SymPy proofs of $H_{\mathrm{ext}}$, Theorem 2', all-$(t, u)$ $H_0^{(1..4)}$, and Kerr–$\mathrm{AdS}_4$ $J_{\mathrm{NHEK}}^{(2)} \equiv J_{\mathrm{NHEK}}^{(1)}$ + zero-FD `Dual2` $H_{\mathrm{ext}}$ + live preconditioned $T_H=0$ BVP $J_W(0.30)$ to `4.04e-09`, and `k7_ep_jordan_monodromy_hessian.py --verify-only` running exact SymPy/thimble proof + live `n=1` 5,022-DOF and `n=2` 5,008-DOF FEM `M2` action-Hessian checks), verifies 2D vs. Carter equivalence ($10^{-16}$) and zero-FD `ComplexDual` tetrad identities ($10^{-16}$), re-runs K1 analysis and K4 live 3-grid Dirac solves, checks all **`44/44`** non-circular audit gates (K1–K7 + `8/8` figure files), and validates `MANIFEST_SHA256.txt`. Pass `--full` to re-run the C++20 K1 3-mesh suite, K2–K5 solvers, K6 full general-symbolic-$a$ Theorem 2' & 13-radius table, K7 $n_\tau = 1, 2, 3$ FEM `M2` action Hessians, and all four publication figures (preserving the archived heavy multi-hour K6 `52×14`/`56×16` PDE and K7 monodromy/homotopy/higher-harmonic sweeps in `data/`).

## Citation & License

MIT License (see [`LICENSE`](LICENSE)) and [`CITATION.cff`](CITATION.cff). Author: **Edwin Rosero** (computational architecture and verification assisted by Google Gemini 4).
