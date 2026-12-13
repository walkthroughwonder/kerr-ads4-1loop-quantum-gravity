#!/usr/bin/env python3
"""
Render Figure 3 (Dark OLED + White Print) — Experiment K5 (Appendix A):
Simplicial-to-Continuum Bridge via Curved P2 Symmetric-Tensor Lichnerowicz Complexes:
  fig3_k5_simplicial_bridge.png
  fig3_k5_simplicial_bridge_print.png

Panels:
  (a) Unstructured 2D Poincare AdS2 (Zero Angular Ansatz): Cutoff Collapse lambda_n(R_max) -> 0
      vs. Gapped 2-Vector Ghost (> +2.04/L^2) + Combinatorial Scalar L_0 Negative Control (n=0)
  (b) Full-Spacetime 4D Kerr-AdS4 Curved P2 Convergence (r_+/L=0.50, T_H=0.001):
      2D Nested M1->M2->M3 (to 0.0056%!) & Unreduced 3D Tetrahedral C1->C2->C3 (to 1.73%!)
  (c) Multi-Temperature Linear-T_H Scaling on Simplicial M3 vs. Exact Theorem 1
      (b_n = 4.5*pi*n matched to 0.024%--0.127%; ratios lam_3/lam_2 = 1.5006, lam_4/lam_2 = 2.0021)
  (d) Unreduced 3D (X,Y,theta) Tetrahedral Kerr-AdS4 Spectrum (C3: 2,496 tets, 32,841 DOFs,
      Zero tau-Fourier Ansatz, Zero Bolt BCs) + Unreduced 3D 4-Vector Ghost Exclusion (>= +6.085/L^2)
      & 3D Combinatorial Scalar Negative Control
"""
import json
import math
import pathlib
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
KDIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
PAPER_DIR = ROOT / "paper"


def render_fig3(dark=True):
    k5a = json.loads((KDIR / "k5_simplicial_ads2_results.json").read_text())
    k5b = json.loads((KDIR / "k5_simplicial_kerr_2d_results.json").read_text())
    k5c = json.loads((KDIR / "k5_simplicial_kerr_3d_results.json").read_text())
    k5g = json.loads((KDIR / "k5_simplicial_kerr_3d_ghost_rot_results.json").read_text())

    if dark:
        bg = "#000000"
        panel_bg = "#080A0F"
        fg = "#EAECEF"
        muted = "#8E96A4"
        grid_c = "#1A1F2B"
        spine_c = "#2B3242"
        c_cyan = "#38BDF8"
        c_mag = "#F472B6"
        c_em = "#34D399"
        c_vio = "#A78BFA"
        c_red = "#FB7185"
        c_silv = "#CBD5E1"
        out_name = "fig3_k5_simplicial_bridge.png"
    else:
        bg = "#FFFFFF"
        panel_bg = "#FAFBFC"
        fg = "#111827"
        muted = "#4B5563"
        grid_c = "#E5E7EB"
        spine_c = "#9CA3AF"
        c_cyan = "#0284C7"
        c_mag = "#BE185D"
        c_em = "#059669"
        c_vio = "#6D28D9"
        c_red = "#DC2626"
        c_silv = "#374151"
        out_name = "fig3_k5_simplicial_bridge_print.png"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.6,
        "text.color": fg,
        "axes.labelcolor": fg,
        "xtick.color": muted,
        "ytick.color": muted,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.8), dpi=220, facecolor=bg)
    fig.subplots_adjust(left=0.068, right=0.955, top=0.892, bottom=0.068, wspace=0.25, hspace=0.31)

    fig.suptitle(
        "Exp. K5: Curved-Metric $P_2$ Simplicial FEM Verification of 4D Kerr–AdS$_4$ Schwarzian Modes",
        fontsize=13.5, fontweight="bold", color=fg, y=0.972
    )
    fig.text(
        0.5, 0.939,
        "Unstructured 2D AdS$_2$ Cutoff Collapse & Scalar Control (a)  ·  2D & Unreduced 3D Convergence incl. $n_\\tau=3$ (b)  ·  "
        "$T_H \\to 0$ Slope Theorem (c)  ·  Unreduced 3D Spectrum, Metric-Scalar Control & Exact Bochner Ghost Gap (d)",
        ha="center", fontsize=8.6, color=muted
    )

    for ax in axes.flat:
        ax.set_facecolor(panel_bg)
        ax.grid(True, color=grid_c, lw=0.7, alpha=0.85)
        for sp in ax.spines.values():
            sp.set_color(spine_c)
            sp.set_linewidth(0.9)

    # =========================================================================
    # PANEL (a): Unstructured 2D Poincare AdS2 Cutoff Collapse vs Vector Ghost
    #            + Combinatorial Scalar Graph Laplacian Negative Control
    # =========================================================================
    ax = axes[0, 0]
    cut = k5a["cutoff_scaling"]
    eps_arr = np.array([r["eps"] for r in cut])
    l2_arr = np.array([r["evals"][0] for r in cut])
    l3_arr = np.array([r["evals"][2] for r in cut])
    l4_arr = np.array([r["evals"][4] for r in cut])
    gh_arr = np.array([r["min_ghost"] for r in cut])

    ax.loglog(eps_arr, gh_arr, "-D", color=c_red, lw=2.2, ms=6.2,
              label="2-Vector Ghost $\\min\\lambda_{\\mathrm{gh}}$ ($2.20 \\to 2.044/L^2$)")
    ax.axhline(2.25, color=c_red, lw=1.0, ls=":", alpha=0.75, label="AdS$_2$ Vector Continuum Edge ($+9/4L^2 = +2.25$)")
    ax.axhline(2.00, color=c_silv, lw=1.0, ls="--", alpha=0.80, label="Exact Bochner Floor ($\\Delta_H + 2/L^2 \\geq +2.00$)")
    ax.loglog(eps_arr, l2_arr, "-o", color=c_cyan, lw=2.2, ms=6.0, label="Simplicial $n=2$ pair ($p_{\\mathrm{obs}}=3.82$, $r=0.999999$)")
    ax.loglog(eps_arr, l3_arr, "-s", color=c_em, lw=2.0, ms=5.5, label="Simplicial $n=3$ pair ($p_{\\mathrm{obs}}=3.74$)")
    ax.loglog(eps_arr, l4_arr, "-^", color=c_vio, lw=2.0, ms=5.8, label="Simplicial $n=4$ pair ($p_{\\mathrm{obs}}=3.77$)")

    ax.invert_xaxis()
    ax.set_title("(a) Unstructured 2D AdS$_2$ ($P_2$ Disk, Zero Fourier Ansatz)", fontweight="bold", pad=8)
    ax.set_xlabel("IR Boundary Cutoff $\\epsilon = 1 - R_{\\max}$   ($R_{\\max} = 0.90 \\to 0.95 \\to 0.98$)")
    ax.set_ylabel("Simplicial Eigenvalue $\\lambda L^2$  (log scale)")
    ax.set_ylim(2.5e-4, 14.0)
    ax.legend(loc="lower left", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92, fontsize=6.9)

    # Clean inset in open upper-middle cavity between vector ghost (>2.00) and n=4 curve (<0.06 at right)
    ax_in = ax.inset_axes([0.55, 0.49, 0.41, 0.27])
    ax_in.set_facecolor(bg)
    for sp in ax_in.spines.values():
        sp.set_color(spine_c); sp.set_linewidth(0.8)
    ctrl_a = k5a["scalar_combinatorial_control"]
    t2_modes = k5a["meshes"][1]["modes"]
    idx_m = np.arange(5)
    n_spin2 = [t2_modes[i]["dom_n"] for i in range(5)]
    n_scal  = [ctrl_a[i]["dom_n"] for i in range(5)]
    w = 0.36
    ax_in.bar(idx_m - w/2, n_spin2, width=w, color=c_cyan, label="Spin-2 $P_2$ ($|n|\\geq 2$)")
    ax_in.bar(idx_m + w/2, n_scal,  width=w, color=c_mag,  label="Scalar $L_0$ ($n=0,1$)")
    ax_in.axhline(1.5, color=c_silv, lw=0.8, ls="--", alpha=0.6)
    ax_in.set_title("Lowest 5 Modes: Harmonic $n$ ($T_2$)", fontsize=7.2, fontweight="bold", pad=3)
    ax_in.set_xticks(idx_m); ax_in.set_xticklabels([f"m{i}" for i in idx_m], fontsize=6.6)
    ax_in.set_yticks([0, 1, 2, 3, 4]); ax_in.tick_params(labelsize=6.5)
    ax_in.set_ylim(0, 4.6)
    ax_in.legend(loc="upper left", fontsize=6.2, frameon=False)

    # =========================================================================
    # PANEL (b): 4D Rotating Kerr-AdS4 Simplicial Convergence (2D M1-M3 & 3D C1-C3)
    # =========================================================================
    ax = axes[0, 1]
    by_n = k5b["gate_G2A_3mesh_convergence"]["by_n_tau"]
    h_2d = np.array([1.0, 0.5, 0.25])  # M1 -> M2 -> M3 (1-to-4 midpoint refinement)
    for nk, col, mk, lbl in [
        ("2", c_cyan, "o", "2D Simplicial $n_\\tau=2$ ($M_3$: $0.0056\\%$)"),
        ("3", c_em,   "s", "2D Simplicial $n_\\tau=3$ ($M_3$: $0.0144\\%$)"),
        ("4", c_vio,  "^", "2D Simplicial $n_\\tau=4$ ($M_3$: $0.0294\\%$)"),
    ]:
        errs = np.array([100.0 * r["rel_err_vs_cheb"] for r in by_n[nk]])
        ax.loglog(h_2d, errs, f"-{mk}", color=col, lw=2.2, ms=6.2, label=lbl)

    # Unreduced 3D tetrahedral meshes C1 (nr=4) -> C2 (nr=7) -> C3 (nr=10): effective h_r = 4 / nr
    # Transparently include ALL three modes n_tau = 2, 3, 4 (including C3 n_tau = 3 polar overshoot!)
    m3d = k5c["meshes"]
    h_3d = np.array([4.0 / r["n_rings"] for r in m3d])
    e3d_n2 = np.array([100.0 * r["modes"][0]["rel_err_vs_cheb"] for r in m3d])
    e3d_n3 = np.array([100.0 * max(r["modes"][2]["rel_err_vs_cheb"], r["modes"][3]["rel_err_vs_cheb"]) for r in m3d])
    e3d_n4 = np.array([100.0 * max(r["modes"][4]["rel_err_vs_cheb"], r["modes"][5]["rel_err_vs_cheb"]) for r in m3d])
    ax.loglog(h_3d, e3d_n2, "--D", color=c_mag, lw=2.0, ms=5.8,
              label="Unreduced 3D Tet $n_\\tau=2$ ($C_3$: $1.73\\%$)")
    ax.loglog(h_3d, e3d_n3, "-.v", color=c_silv, lw=1.7, ms=5.6,
              label="Unreduced 3D Tet $n_\\tau=3$ ($C_3$ max: $4.66\\%$, $N_\\theta\\!=\\!2$)")
    ax.loglog(h_3d, e3d_n4, ":P", color=c_red, lw=1.8, ms=5.8,
              label="Unreduced 3D Tet $n_\\tau=4$ ($C_3$ max: $7.55\\%$)")

    # Reference O(h^3.4) slope guide
    h_ref = np.array([0.28, 0.85])
    ax.loglog(h_ref, 0.8 * (h_ref / 0.85)**3.4, color=c_silv, lw=1.0, ls=":", alpha=0.55,
              label="Reference $O(h^{3.4})$ ($p_{\\mathrm{obs}} = 2.68$–$3.47$)")

    ax.invert_xaxis()
    ax.set_title("(b) 4D Kerr–AdS$_4$ Convergence vs. Exp. K3 Chebyshev ($T_H=0.001$)", fontweight="bold", pad=8)
    ax.set_xlabel("Relative Simplicial Mesh Size $h / h_{\\mathrm{coarse}}$   (log scale, refining $\\longrightarrow$)")
    ax.set_ylabel("Relative Eigenvalue Error vs. Chebyshev (%)")
    ax.set_ylim(2.5e-3, 3.0e2)
    ax.legend(loc="lower left", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92, fontsize=6.7)

    # =========================================================================
    # PANEL (c): Multi-Temperature Linear-T_H Scaling on Simplicial M3 vs Theorem 1
    # =========================================================================
    ax = axes[1, 0]
    sw = k5b["gate_G2B_TH_sweep"]["T_sweep"]
    sf = k5b["gate_G2B_TH_sweep"]["slope_fits"]
    T_arr = np.array([r["T_H"] for r in sw])

    for nk, col, mk, offset_y in [
        ("2", c_cyan, "o", +0.55),
        ("3", c_em,   "s", +0.55),
        ("4", c_vio,  "^", +0.55),
    ]:
        y_val = np.array([r["modes"][nk]["lambda_over_TH"] for r in sw])
        b_ex = sf[nk]["b_exact"]
        b_q = sf[nk]["b_extrap_quad"]
        err_q = 100.0 * sf[nk]["rel_err_quad"]
        # Smooth quadratic curve down to T_H = 0
        T_dense = np.linspace(0.0, 0.0042, 80)
        poly = np.polyfit(T_arr, y_val, 2)
        ax.plot(T_dense, np.polyval(poly, T_dense), color=col, lw=1.9, alpha=0.85)
        ax.scatter(T_arr, y_val, color=col, marker=mk, s=48, zorder=6, edgecolors=bg, lw=0.7,
                   label=f"Simplicial $M_3$ $n_\\tau={nk}$ ($T_H\\!\\to\\!0$: {b_q:.3f}, err {err_q:.3f}%)")
        ax.scatter([0.0], [b_ex], color=c_mag, marker="*", s=135, zorder=8, edgecolors=bg, lw=0.6)
        ax.axhline(b_ex, color=col, lw=0.9, ls=":", alpha=0.55)

    # Dummy legend handle for Theorem 1 stars
    ax.scatter([], [], color=c_mag, marker="*", s=110, label="Theorem 1 Exact $b_n = 4.5\\pi n$")

    r32_0 = k5b["gate_G2B_TH_sweep"]["ratio_3_2_extrap"]
    r42_0 = k5b["gate_G2B_TH_sweep"]["ratio_4_2_extrap"]
    ax.text(
        0.50, 0.27,
        f"Simplicial $M_3$ ($1{{,}}024$ jittered tris, zero ansatz):\n"
        f"$\\lambda_3 / \\lambda_2 \\to {r32_0:.5f}$  (exact $3/2$, err $0.040\\%$)\n"
        f"$\\lambda_4 / \\lambda_2 \\to {r42_0:.5f}$  (exact $2$, err $0.103\\%$)\n"
        f"Stokes mismatch: $5.33 \\times 10^{{-16}}$ (10-tensor)",
        transform=ax.transAxes, fontsize=7.4, color=fg, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=bg, edgecolor=c_cyan, alpha=0.94, lw=0.8),
    )

    ax.set_title("(c) Simplicial $M_3$ Linear-$T_H$ Slope Scaling vs. Theorem 1 ($r_+/L=0.50$)", fontweight="bold", pad=8)
    ax.set_xlabel("Hawking Temperature $T_H L$   (uniform throat map $\\sigma_r = 40\\,T_H r_+$)")
    ax.set_ylabel("Scaled Eigenvalue $\\lambda_n^{\\mathrm{Sch}}(T_H) / T_H$")
    ax.set_xlim(-0.00022, 0.00425)
    ax.set_ylim(24.0, 61.5)
    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.68), frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.94, fontsize=7.2)

    # =========================================================================
    # PANEL (d): Unreduced 3D Tetrahedral Kerr-AdS4 Spectrum (C3) + 3D Ghost Gap
    # =========================================================================
    ax = axes[1, 1]
    c3_modes = k5c["meshes"][2]["modes"]
    cheb_ref = k5c["benchmark"]["cheb_ref"]
    gh_3d_min = k5g["unreduced_3d_vector_ghost"]["min_ghost_3d_overall"]
    ctrl_3d = k5c["scalar_3d_combinatorial_control"]

    # Plot discovered C3 unreduced 3D modes by harmonic n_tau on x-axis vs lambda (log y-axis!)
    # Highlight SL(2,R) empty zone at n = 0, 1!
    ax.axvspan(-0.45, 1.45, color=c_em, alpha=0.10, zorder=1)
    ax.text(0.50, 0.042, "$\\mathrm{SL}(2,\\mathbb{R})$ Protected\nZERO Spin-2 Pos. Modes\nat $n_\\tau = 0, 1$!",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_em,
            bbox=dict(boxstyle="round,pad=0.30", facecolor=bg, edgecolor=c_em, alpha=0.90, lw=0.8))

    # Plot C3 spontaneous degenerate pairs (n = 2..6)
    n_vals = np.array([m["dom_n"] for m in c3_modes], dtype=float)
    l_vals = np.array([m["lambda_re"] for m in c3_modes], dtype=float)
    # Slight horizontal offset for each member of a degenerate pair so both markers are visible
    x_jit = n_vals.copy()
    for i in range(0, len(x_jit), 2):
        x_jit[i] -= 0.09
        if i + 1 < len(x_jit):
            x_jit[i + 1] += 0.09

    ax.semilogy(x_jit, l_vals, "o", color=c_cyan, ms=6.8, zorder=6, markeredgecolor=bg, markeredgewidth=0.7,
                label="Unreduced 3D $C_3$ Spin-2 Pairs ($2{,}496$ tets, $\\mathrm{Im}\\,\\lambda \\sim 10^{-18}$)")

    # Overlay Exp. K3 exact Chebyshev targets for n = 2, 3, 4
    ax.scatter([2, 3, 4], [cheb_ref["2"], cheb_ref["3"], cheb_ref["4"]],
               color=c_mag, marker="*", s=145, zorder=8, edgecolors=bg, lw=0.6,
               label="Exp. K3 Chebyshev Exact ($n_\\tau = 2, 3, 4$)")

    # Overlay 2D metric-weighted scalar FEM negative control (n = 0, 1, 2) + 3D combinatorial L_0 control
    sc_m = k5b["gate_G3C_metric_scalar_control"]["sectors"]
    ax.scatter([0, 1, 2], [sc_m["0"]["lowest_eval"], sc_m["1"]["lowest_eval"], sc_m["2"]["lowest_eval"]],
               color=c_em, marker="s", s=54, zorder=7, edgecolors=bg, lw=0.6,
               label="Metric-Weighted Scalar FEM ($n_\\tau=0$ lowest: $+2.54/L^2$)")
    sc_n = np.array([r["dom_n"] for r in ctrl_3d[:5]], dtype=float)
    sc_l = np.array([r["lambda"] for r in ctrl_3d[:5]], dtype=float)
    ax.scatter(sc_n, sc_l, color=c_vio, marker="X", s=60, zorder=7, edgecolors=bg, lw=0.6,
               label="3D Scalar $L_0 = D - A$ Control ($n=0$ ground state)")

    # Overlay Exact AdS4 Vector Continuum Edge (+6.25), Bochner Floor (+6.00) & w_pow=2 3D Ghost Floor
    ax.axhline(6.25, color=c_red, lw=1.1, ls=":", alpha=0.80, label="AdS$_4$ Vector Continuum Edge ($+25/4L^2 = +6.25$)")
    ax.axhline(6.00, color=c_silv, lw=1.1, ls="-.", alpha=0.80, label="Exact Bochner Floor ($\\Delta_H + 6/L^2 \\geq +6.00$)")
    ax.axhline(gh_3d_min, color=c_red, lw=2.0, ls="--", alpha=0.95,
               label=f"3D $w_2$ 4-Vector Ghost Floor ($\\geq +{gh_3d_min:.2f}/L^2$)")
    ax.axhspan(gh_3d_min, 16.0, color=c_red, alpha=0.10, zorder=1)

    ax.set_title("(d) Unreduced 3D Kerr–AdS$_4$ Spectrum, Scalar Controls & Ghost Gap", fontweight="bold", pad=8)
    ax.set_xlabel("Spontaneous Carter-Frame Euclidean-Time Harmonic $n_\\tau$")
    ax.set_ylabel("Eigenvalue $\\lambda L^2$   (log scale)")
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax.set_xlim(-0.55, 6.55)
    ax.set_ylim(0.015, 16.0)
    ax.legend(loc="center right", bbox_to_anchor=(0.985, 0.56), frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.94, fontsize=6.4)

    FIG_DIR.mkdir(exist_ok=True); PAPER_DIR.mkdir(exist_ok=True)
    out_path = FIG_DIR / out_name
    fig.savefig(out_path, dpi=220, facecolor=bg)
    plt.close(fig)
    print(f"Saved -> {out_path}")
    if not dark:
        shutil.copy2(out_path, PAPER_DIR / out_name)
        print(f"Copied -> {PAPER_DIR / out_name}")


if __name__ == "__main__":
    render_fig3(dark=True)
    render_fig3(dark=False)
