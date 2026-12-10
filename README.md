# Non-Perturbative One-Loop Quantum Gravity on Rotating 4D Kerr and Kerr–AdS₄ Black Holes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24717015.svg)](https://doi.org/10.5281/zenodo.24717015)

Standalone, zero-circularity computational and analytical suite for non-perturbative two-dimensional $(r, \theta)$ one-loop quantum gravity on rotating 4D Euclidean Kerr and Kerr–AdS₄ spacetimes (C++20 + Python/SymPy/SciPy, zero background subtraction, zero finite differences in tetrad/spin-connection/curvature assembly via forward-mode `ComplexDual` autodiff to $10^{-16}$).

- **Zenodo Concept DOI (all versions — resolves to latest `v1.1.0`):** [`10.5281/zenodo.24717015`](https://doi.org/10.5281/zenodo.24717015) · **Prior `v1.0.0` DOI:** [`10.5281/zenodo.24717016`](https://doi.org/10.5281/zenodo.24717016)
- **Paper PDF (17 pp., incl. Appendix A & Fig. 3):** [`paper/kerr_1loop_quantum_gravity_2026.pdf`](paper/kerr_1loop_quantum_gravity_2026.pdf)
- **LaTeX Source:** [`paper/paper.tex`](paper/paper.tex) & [`paper/references.bib`](paper/references.bib)
- **Release Notes (`v1.1.0`):** [`RELEASE_NOTES_v1.1.0.md`](RELEASE_NOTES_v1.1.0.md)
- **Audit Gate:** `32/32` non-circular verification checks (`bash reproduce_all.sh --verify-fast`)

---

## Key Results

| Experiment | Summary | Headline Verified Numbers | Code |
| :--- | :--- | :--- | :--- |
| **Exp. K1** | 2D $(r,\theta)$ rotating 4D Kerr scalar heat kernel inside the exact Kay–Wald velocity-of-light cavity ($r_{\max} < r_{\mathrm{VLS}}^{\mathrm{exact}}$), polar Weyl anomaly sign-flip & superradiant negative control | 3-mesh $p_{\mathrm{obs}} = 4.008$ (bolt) / $3.981$ (interior); 144-cell 2D Pearson $r = 1.000000$; negative pole match $+0.026\%$; un-diluted cavity error $-0.0206\%$ (`RF3`), $+0.0451\%$ (`RF3_FREE_A2`), $+0.0124\%$ (`FREE_A0_A2Z`) at $\chi=0.60$ ($58.6\%$ cavity fraction; combined total $-0.0121\%$ vs. Sen's $+1/45$); immediate breakdown for $r_{\max} > r_{\mathrm{VLS}}^{\mathrm{exact}}$ | [`src/kerr_2d_scalar_hk.cpp`](src/kerr_2d_scalar_hk.cpp), [`src/k1_analyze_2d_heat_kernel.py`](src/k1_analyze_2d_heat_kernel.py) |
| **Exp. K2** | 10–14 digit non-perturbative 4D Kerr Gross–Perry–Yaffe negative mode flow $\lambda_{\mathrm{GPY}}(a/M)$ across $0 \le a/M \le 0.99$ & real-section $\alpha/M \le 1.20$ | Schwarzschild $\lambda M^2 = -0.19191426252302$ ($|G_3-G_2|=3.6\times 10^{-14}$); $\chi=0.99$: $-2.013826920818$ ($\mathrm{tr}=4\times 10^{-15}$, $\mathrm{div}=1\times 10^{-11}$); smooth across Davies point $\chi_D = \sqrt{2\sqrt{3}-3}$ | [`src/k2_kerr_gpy_negative_mode.py`](src/k2_kerr_gpy_negative_mode.py) |
| **Exp. K3 (Flagship)** | First full-spacetime 2D $(r,\theta)$ numerical construction of near-extremal 4D Kerr–AdS₄ Schwarzian & negative $U(1)_\phi$ Kaluza–Klein rotational Lichnerowicz towers + first-principles Schwarzian slope theorem + vector-ghost exclusion + $\mathcal{PT}$-breaking Exceptional Point | First-principles proof via $G C_{\mathrm{Sch}}\Xi_{\mathrm{ext}} \equiv r_+ L_2^2$ giving $\lambda_n^{\mathrm{Sch}} = \frac{3\pi |n|}{r_+}(1 - r_+^2/L^2)T_H$ (verified to $2.3\times 10^{-5}$ across $r_+/L \in [0.10, 0.55] \to 6\pi$ flat Kerr); NHEK polar constancy $0.19\%$; purely analytic $O(T_H^2)$ subleading law $c_n = \alpha_2 n^2 + \alpha_1 |n|$; audited negative $U(1)_\phi$ KK tower ($n \ge 1$, $b_2/b_1 \to 2.00$, $O_{\mathrm{gh}} \ge +5.47/L^2$); 3-grid-verified $\mathcal{PT}$-EP at $T_{\mathrm{EP}} \approx 0.01779$ | [`src/k3_kerr_ads4_schwarzian_modes.py`](src/k3_kerr_ads4_schwarzian_modes.py), [`src/k3_deep_subleading_and_rotational.py`](src/k3_deep_subleading_and_rotational.py), [`src/k3_pt_exceptional_point.py`](src/k3_pt_exceptional_point.py), [`src/02_nhek_schwarzian_analytic_proof.py`](src/02_nhek_schwarzian_analytic_proof.py) |
| **Exp. K4** | 2D rotating 4D Kerr Dirac ($s=1/2$) twisted co-rotating spin-structure control | Exact 2D Lichnerowicz–Weitzenböck ($1.0$–$2.8\times 10^{-12}$); physical anti-periodic ($\tilde{n}_\tau = \tfrac{1}{2}$, $|G_3-G_2|=4.26\times 10^{-14}$) vs. fair all-odd periodic ($\tilde{n}_\tau = 0$, $7.79\times 10^{-3}$): $1.83\times 10^{11}\times$ separation | [`src/k4_kerr_dirac_spin_structure.py`](src/k4_kerr_dirac_spin_structure.py) |
| **Exp. K5 (v1.1 Appendix)** | Discretization-invariance & simplicial-to-continuum bridge: curved $P_2$ simplicial symmetric-tensor Lichnerowicz FEM on (A) unstructured 2D $\mathrm{AdS}_2$, (B) 2D $(y,\theta)$ 4D Kerr–AdS₄, and (C) unreduced 3D $(X,Y,\theta)$ tetrahedral 4D Kerr–AdS₄ (**zero $\tau$-Fourier ansatz, zero bolt BCs**), plus combinatorial scalar graph negative controls | Stokes mismatch `5.3e-16` / `7.7e-16` (2D), `1.05e-13` (3D); 2D simplicial $M_3$ vs. Cheb: `0.0056%` ($n=2$), `0.014%` ($n=3$), `0.029%` ($n=4$); $T_H\to 0$ slopes `0.024%–0.127%` vs. Thm 1 ($\lambda_3/\lambda_2 = 1.5006$, $\lambda_4/\lambda_2 = 2.0021$); $n=1$ $\mathrm{SL}(2,\mathbb{R})$ protected & $\lambda_{\mathrm{rot}}$ `0.322%`; radial $(1+z/2)^{-4}$ $r=0.999995$, bolt dev `0.16%`, 4-vector ghost $\ge +6.015/L^2$; unreduced 3D $C_3$ (`2,496` tets, `32,841` DOFs, zero $\tau$-ansatz): zero $n=0,1$ positive modes, spontaneous degenerate $n=2..6$ pairs ($n=2$ `1.73%`, $r=0.99994$); 2D & 3D combinatorial scalar Laplacians fail to $n=0$ | [`src/k5_simplicial_bridge_sympy.py`](src/k5_simplicial_bridge_sympy.py), [`src/k5_simplicial_ads2_unstructured.py`](src/k5_simplicial_ads2_unstructured.py), [`src/k5_simplicial_kerr_ads4_2d.py`](src/k5_simplicial_kerr_ads4_2d.py), [`src/k5_simplicial_kerr_ads4_3d.py`](src/k5_simplicial_kerr_ads4_3d.py) |

---

## Repository Structure

```text
├── paper/                 # JHEP/PRD LaTeX manuscript (paper.tex, references.bib) & compiled PDF
├── src/                   # C++20 heat-kernel engine, SymPy proofs, Zero-FD Lichnerowicz/Dirac solvers & plotters
├── data/                  # Raw multi-mesh/multi-grid JSON datasets for K1, K2, K3, K3-Deep, K3-EP, K4
├── figures/               # Publication figures (Dark OLED + White Print PNGs)
├── reproduce_all.sh       # One-command verification (--verify-fast) & full recomputation (--full)
├── MANIFEST_SHA256.txt    # Cryptographic checksums for all tracked source, data, figure, and paper files
├── CITATION.cff           # Machine-readable citation metadata
└── LICENSE                # MIT License
```

## Quick Verification (`~10 s`)

```bash
bash reproduce_all.sh --verify-fast
```

This compiles `src/kerr_2d_scalar_hk.cpp` under `-O3 -std=c++20 -Wall -Wextra -Wpedantic` (0 warnings), executes all five exact symbolic & Stokes proofs (`00..03` plus `k5_simplicial_bridge_sympy.py`), verifies 2D vs. Carter complex-orthogonal equivalence ($10^{-16}$) and zero-FD `ComplexDual` tetrad Lichnerowicz identities ($10^{-16}$), re-runs K1 analysis and K4 live 3-grid Dirac solves, checks all `32/32` non-circular audit gates (K1–K5 + 6 figure files), and validates `MANIFEST_SHA256.txt` (`56/56` files). Pass `--full` to recompute every dataset and figure from scratch.

## Citation & License

MIT License (see [`LICENSE`](LICENSE)) and [`CITATION.cff`](CITATION.cff). Author: **Edwin Rosero** (computational architecture and verification assisted by Google Gemini 4).
