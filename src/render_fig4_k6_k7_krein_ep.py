#!/usr/bin/env python3
"""
Render Figure 4 (Dark OLED + White Print) — Experiments K6 & K7 (v1.2.0 Theorems 2 & 3):
  fig4_k6_k7_krein_ep.png
  fig4_k6_k7_krein_ep_print.png

Panels:
  (a) Theorem 2 (Exp. K6): Zero-Parameter MAE Theorem b_1^MAE(x) = (J_NHEK + J_W)/D_K vs.
      Fixed-sigma_r 4-Octave PDE (0.021%--0.35% across x in [0.05, 0.55]) + Inset Exact Rational
      Krein Norm N_Krein(x) = -6 x^2(1-x^2)^2/(1+6x^2-3x^4) & 4-Octave Flat-Kerr O(T_H^2) Proof
  (b) Theorem 3A (Exp. K7): Definitive Non-Hermitian Jordan-Block Proof — Covariant L^2 FEM M2
      Biorthogonal Overlap (~ |dT|^{0.50}) & Petermann Factor (~ |dT|^{-1.00}) + Inset Complex-T_H
      Monodromy Sheet-Swap Loop (1.01e-11) vs. Trivial Control Loop (6.37e-12)
  (c) Theorem 3B (Exp. K7): Branch-2 Positive-Krein GPY Collision & Continuous Post-EP Complex-Pair
      Trajectory Crossing the +2.25/L^2 AdS4 TT Continuum Edge Inside Omega_H L > 1
  (d) Theorem 3C (Exp. K7): Actual 5,022-DOF Curved P_2 FEM M2 2x2 Projected Action Hessian S_2(dT)
      Smooth (-, +) Signature Through T_EP (Zero Stokes Jump, Continuous One-Loop Phase +1)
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


def render_fig4(dark=True):
    k6 = json.loads((KDIR / "k6_rotational_krein_mae_results.json").read_text())
    k7 = json.loads((KDIR / "k7_ep_jordan_monodromy_hessian_results.json").read_text())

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
        out_name = "fig4_k6_k7_krein_ep.png"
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
        out_name = "fig4_k6_k7_krein_ep_print.png"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.4,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.3,
        "text.color": fg,
        "axes.labelcolor": fg,
        "xtick.color": muted,
        "ytick.color": muted,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.8), dpi=220, facecolor=bg)
    fig.subplots_adjust(left=0.068, right=0.932, top=0.892, bottom=0.068, wspace=0.28, hspace=0.31)

    fig.suptitle(
        "Exps. K6 & K7: Exact Krein–MAE Rotational Theorem, Jordan-Block Monodromy & One-Loop Phase Continuity",
        fontsize=13.2, fontweight="bold", color=fg, y=0.972
    )
    fig.text(
        0.5, 0.939,
        "Zero-Parameter MAE Theorem & Rational Krein Norm (a)  ·  Biorthogonal Collapse & Complex-$T_H$ Monodromy (b)  ·  "
        "Complex-Pair Trajectory Across $+2.25/L^2$ & $\\Omega_H L=1$ (c)  ·  Actual 5,022-DOF FEM Action Hessian (d)",
        ha="center", fontsize=8.6, color=muted
    )

    for ax in axes.flat:
        ax.set_facecolor(panel_bg)
        ax.grid(True, color=grid_c, lw=0.7, alpha=0.85)
        for sp in ax.spines.values():
            sp.set_color(spine_c)
            sp.set_linewidth(0.9)

    # =========================================================================
    # PANEL (a): Theorem 2 — Zero-Parameter MAE vs Fixed-sigma_r 4-Octave PDE
    # =========================================================================
    ax = axes[0, 0]
    rows13 = [r for r in k6["mae_all_13_radii"] if r["b1_MAE"] is not None]
    x_mae = np.array([r["x"] for r in rows13][::-1])
    b_mae = np.array([r["b1_MAE"] for r in rows13][::-1])
    x_pde = np.array([r["x"] for r in rows13 if "pde_fixed_sigr" in r][::-1])
    b_pde = np.array([r["pde_fixed_sigr"]["b_4pt_log_quad"] for r in rows13 if "pde_fixed_sigr" in r][::-1])

    # Also plot the falsified naive NHEK curve for dramatic contrast!
    x_grid = np.linspace(0.0, 0.57, 150)
    b_naive = -60.0 * math.pi * (1.0 + x_grid**2) * (1.0 + 6.0 * x_grid**2 - 3.0 * x_grid**4) / (
        (1.0 + 3.0 * x_grid**4) * (5.0 - 6.0 * x_grid**2 - 3.0 * x_grid**4)
    )
    ax.plot(x_grid, b_naive, color=c_red, lw=1.5, ls=":", alpha=0.75,
            label="Falsified naive NHEK ($16\\pi\\chi_J / I_{\\phi\\phi} \\to -12\\pi$)")
    ax.plot(np.concatenate([[0.0], x_mae]), np.concatenate([[0.0], b_mae]), color=c_cyan, lw=2.3,
            label="Theorem 2: Zero-Param MAE $(J_{\\mathrm{NHEK}}+J_W)/D_K$")
    ax.scatter(x_pde, b_pde, color=c_em, marker="o", s=46, zorder=6, edgecolors=bg, lw=0.7,
               label="Fixed-$\\sigma_r$ 4-Octave PDE (log+quad, $0.021\\%$–$0.35\\%$)")
    ax.scatter([0.0], [0.0], color=c_mag, marker="*", s=140, zorder=7, edgecolors=bg, lw=0.6,
               label="Exact Flat-Kerr Vanishing $b_1^{\\mathrm{rot}}(0) = 0$ ($3.8\\times 10^{-7}$)")
    ax.axvline(1.0 / math.sqrt(3.0), color=c_silv, lw=1.0, ls="--", alpha=0.7)

    ax.set_title("(a) Exp. K6: Zero-Parameter MAE Theorem vs. Fixed-$\\sigma_r$ PDE", fontweight="bold", pad=8)
    ax.set_xlabel("AdS$_4$ Horizon Ratio $x = r_+ / L$   ($0 =$ Flat Kerr $\\longleftrightarrow 1/\\sqrt{3}$)")
    ax.set_ylabel("Rotational Slope $b_1^{\\mathrm{rot}}(x)\\, r_+$")
    ax.set_xlim(-0.02, 0.60)
    ax.set_ylim(-55.0, 2.5)
    ax.legend(loc="center left", bbox_to_anchor=(0.015, 0.56), frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92, fontsize=6.7)

    # Inset in wide-open lower-right cavity (zero overlap with blue MAE, red naive curve, or legend!)
    ax_in = ax.inset_axes([0.55, 0.11, 0.41, 0.34])
    ax_in.set_facecolor(bg)
    for sp in ax_in.spines.values():
        sp.set_color(spine_c); sp.set_linewidth(0.8)
    n_kr = -6.0 * x_grid**2 * (1.0 - x_grid**2)**2 / (1.0 + 6.0 * x_grid**2 - 3.0 * x_grid**4)
    ax_in.plot(x_grid, n_kr, color=c_vio, lw=2.0)
    ax_in.axhline(0.0, color=muted, lw=0.7, ls=":")
    ax_in.set_title("Exact Rational Krein Norm $\\mathcal{N}_{\\mathrm{Krein}}(x)$", fontsize=6.7, fontweight="bold", pad=2)
    ax_in.set_xlabel("$x = r_+/L$", fontsize=6.6, labelpad=1)
    ax_in.set_ylabel("$\\mathcal{N}_{\\mathrm{Krein}}$", fontsize=6.6, labelpad=1)
    ax_in.grid(True, color=grid_c, lw=0.5)
    ax_in.tick_params(labelsize=6.2)

    # =========================================================================
    # PANEL (b): Theorem 3A — Biorthogonal Collapse, Petermann & Complex Monodromy
    # =========================================================================
    ax = axes[0, 1]
    fem_bio = k7["fem_covariant_L2_biorthogonal"]
    dT_pre = np.array([r["dT"] for r in fem_bio["pre_EP"]])
    ov_pre = np.array([r["overlap_b0"] for r in fem_bio["pre_EP"]])
    kp_pre = np.array([r["K_P_b0"] for r in fem_bio["pre_EP"]])
    dT_post = np.array([r["dT"] for r in fem_bio["post_EP"]])
    ov_post = np.array([r["overlap_b0"] for r in fem_bio["post_EP"]])
    kp_post = np.array([r["K_P_b0"] for r in fem_bio["post_EP"]])

    ax.loglog(dT_pre, ov_pre, "-o", color=c_cyan, lw=2.0, ms=5.5,
              label=f"Overlap Pre-EP ($\\alpha={fem_bio['exp_pre']['alpha_overlap']:.3f}$, exact $0.50$)")
    ax.loglog(dT_post, ov_post, "--s", color=c_em, lw=1.9, ms=5.0,
              label=f"Overlap Post-EP ($\\alpha={fem_bio['exp_post']['alpha_overlap']:.3f}$, exact $0.50$)")
    ax2 = ax.twinx()
    ax2.loglog(dT_pre, kp_pre, "-^", color=c_mag, lw=2.0, ms=5.5,
               label=f"Petermann $K_P$ Pre ($\\gamma={fem_bio['exp_pre']['gamma_Petermann']:.3f}$, exact $1.00$)")
    ax2.loglog(dT_post, kp_post, "--v", color=c_red, lw=1.8, ms=5.0,
               label=f"Petermann $K_P$ Post ($\\gamma={fem_bio['exp_post']['gamma_Petermann']:.3f}$, exact $1.00$)")
    ax2.set_ylabel("Petermann Factor $K_P = |\\langle v_L|M|v_R\\rangle|^{-2}$", color=c_mag)
    ax2.tick_params(axis="y", colors=c_mag)
    for sp in ax2.spines.values():
        sp.set_color(spine_c)

    ax.invert_xaxis()
    ax.set_title("(b) Exp. K7: Jordan-Block Self-Orthogonality & Monodromy", fontweight="bold", pad=8)
    ax.set_xlabel("Distance from EP $|T_H - T_{\\mathrm{EP}}|$   (approaching EP $\\longrightarrow$)")
    ax.set_ylabel("Covariant $L^2$ Overlap $|\\langle v_L|M|v_R\\rangle|$", color=c_cyan)
    ax.tick_params(axis="y", colors=c_cyan)
    ax.set_ylim(5e-4, 0.85)
    ax2.set_ylim(1.2e1, 3.0e6)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.50, 0.015), frameon=True,
              facecolor=bg, edgecolor=spine_c, framealpha=0.94, fontsize=6.3)

    # Inset cleanly in open upper-center triangle above the X-crossing!
    ax_in = ax.inset_axes([0.27, 0.62, 0.46, 0.33])
    ax_in.set_facecolor(bg)
    for sp in ax_in.spines.values():
        sp.set_color(spine_c); sp.set_linewidth(0.8)
    m1 = k7["monodromy"]["loop1_enclosing"]
    m2 = k7["monodromy"]["loop2_control"]
    p1_a = np.array(m1["path_lam1"]); p1_b = np.array(m1["path_lam2"])
    p2_a = np.array(m2["path_lam1"])
    ax_in.plot(p1_a[:, 0], p1_a[:, 1], color=c_cyan, lw=1.6, label="$\\lambda_1 \\to \\lambda_2$ ($10^{-11}$)")
    ax_in.plot(p1_b[:, 0], p1_b[:, 1], color=c_mag, lw=1.6, ls="--", label="$\\lambda_2 \\to \\lambda_1$")
    ax_in.plot(p2_a[:, 0], p2_a[:, 1], color=c_em, lw=1.3, label="Ctrl ($6\\times 10^{-12}$)")
    ax_in.scatter([-3.2612], [0.0], color=c_red, marker="*", s=50, zorder=6)
    ax_in.set_title("Complex-$T_H$ Monodromy ($\\lambda$-plane)", fontsize=6.5, fontweight="bold", pad=2)
    ax_in.set_xlabel("$\\mathrm{Re}\\,\\lambda$", fontsize=6.2, labelpad=1)
    ax_in.set_ylabel("$\\mathrm{Im}\\,\\lambda$", fontsize=6.2, labelpad=1)
    ax_in.tick_params(labelsize=5.8)
    ax_in.grid(True, color=grid_c, lw=0.4)
    ax_in.legend(loc="lower right", fontsize=5.2, frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.88)

    # =========================================================================
    # PANEL (c): Continuous Post-EP Complex-Pair Trajectory Across +2.25/L^2 & HR
    # =========================================================================
    ax = axes[1, 0]
    tr_ch = k7["hawking_reall_continuous_complex_track"]["cheb_track"]
    tr_fm = k7["hawking_reall_continuous_complex_track"]["fem_m2_wpow2_track"]
    a_ch = np.array([r["a"] for r in tr_ch])
    re_ch = np.array([r["re"] for r in tr_ch])
    im_ch = np.array([r["im"] for r in tr_ch])
    a_fm = np.array([r["a"] for r in tr_fm])
    re_fm = np.array([r["re"] for r in tr_fm])
    im_fm = np.array([r["im"] for r in tr_fm])

    ax.axvspan(0.10, 0.25, color=c_em, alpha=0.10, label="Hawking–Reall / KSW Allowable ($\\Omega_H L \\leq 1$)")
    ax.axvline(0.25, color=c_em, lw=1.3, ls="--")
    ax.axhline(2.25, color=c_red, lw=1.2, ls=":", label="AdS$_4$ $L^2$ TT Continuum Edge ($+9/4L^2 = +2.25$)")
    ax.plot(a_ch, re_ch, "-o", color=c_cyan, lw=2.1, ms=5.0, label="Cheb (30×10) $\\mathrm{Re}(\\lambda_\\pm)$")
    ax.plot(a_fm, re_fm, "--s", color=c_vio, lw=1.8, ms=4.8, label="FEM $M_2$ ($w_2$) $\\mathrm{Re}(\\lambda_\\pm)$")
    ax.plot(a_ch, im_ch, "-^", color=c_mag, lw=2.0, ms=5.0, label="Cheb $|\\mathrm{Im}(\\lambda_\\pm)|$ (peak $+3.78i$ at $a=0.60$)")
    ax.plot(a_fm, im_fm, ":v", color=c_red, lw=1.7, ms=4.8, label="FEM $M_2$ $|\\mathrm{Im}(\\lambda_\\pm)|$ (diverges $>+2.25$)")

    ax.annotate("Sub-continuum TT pair\n$a=0.60$: $+1.53 \\pm 3.78i$\n($\\mathrm{div}=4.7\\times 10^{-7}$)",
                xy=(0.60, 1.529), xytext=(0.45, -2.5),
                fontsize=7.0, color=fg,
                arrowprops=dict(arrowstyle="->", color=c_cyan, lw=1.0),
                bbox=dict(boxstyle="round,pad=0.28", facecolor=bg, edgecolor=c_cyan, alpha=0.92, lw=0.8))

    ax.invert_xaxis()
    ax.set_title("(c) Exp. K7: Post-EP Complex Pair Crossing $+2.25/L^2$ & $\\Omega_H L=1$", fontweight="bold", pad=8)
    ax.set_xlabel("Black Hole Spin $a / L$   ($r_+/L=0.50$; decreasing spin $\\longrightarrow$ $a_{\\mathrm{HR}}=0.25$)")
    ax.set_ylabel("Eigenvalue Real & Imaginary Parts ($L^2$)")
    ax.set_xlim(0.71, 0.12)
    ax.set_ylim(-3.4, 8.6)
    ax.legend(loc="upper left", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92, fontsize=6.5)

    # =========================================================================
    # PANEL (d): Actual 5,022-DOF FEM M2 2x2 Action Hessian Across T_EP
    # =========================================================================
    ax = axes[1, 1]
    hrows = k7["actual_fem_m2_hessian_6pt"]
    dT_m = np.array([r["dT"] * 1e3 for r in hrows])  # in units of 10^-3
    mu_minus = np.array([r["eigs_S2"][0] for r in hrows])
    mu_plus = np.array([r["eigs_S2"][1] for r in hrows])
    det_O = np.array([r["det_O2"] for r in hrows])

    ax.axvline(0.0, color=c_red, lw=1.3, ls=":", label="Jordan-Block Exceptional Point ($\\delta T = 0$)")
    ax.axhline(0.0, color=muted, lw=0.9, ls="-", alpha=0.6)
    ax.plot(dT_m, mu_plus, "-o", color=c_em, lw=2.3, ms=5.8,
            label="Actual 5,022-DOF Hessian $\\mu_+(\\delta T) > 0$ (smooth)")
    ax.plot(dT_m, mu_minus, "-s", color=c_cyan, lw=2.3, ms=5.8,
            label="Actual 5,022-DOF Hessian $\\mu_-(\\delta T) < 0$ (smooth)")

    ax2 = ax.twinx()
    ax2.plot(dT_m, det_O, "--D", color=c_mag, lw=2.0, ms=5.2,
             label="$\\det(\\mathcal{O}_2) = \\lambda_1\\lambda_2 > 0$ (slope $+365.1$, right)")
    ax2.set_ylabel("2D Subspace Determinant $\\det(\\mathcal{O}_2) = \\lambda_1\\lambda_2$", color=c_mag)
    ax2.tick_params(axis="y", colors=c_mag)
    ax2.set_ylim(8.6, 11.8)
    for sp in ax2.spines.values():
        sp.set_color(spine_c)

    ax.text(
        0.48, 0.36,
        "Actual 5,022-DOF $M$-Orthonormal FEM $M_2$ Projection:\n"
        "$\\mathrm{sym}(\\eta K) = 2.4\\times 10^{-18}$,  $\\mathrm{res}_{\\mathrm{inv}} \\leq 1.2\\times 10^{-12}$\n"
        "$\\det(S_2) = -0.9492 \\to -0.9497 < 0$ (NO zero crossing)\n"
        "ZERO Stokes jump $\\Rightarrow$ continuous one-loop phase $+1$",
        transform=ax.transAxes, fontsize=7.0, color=fg, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.33", facecolor=bg, edgecolor=c_em, alpha=0.94, lw=0.8),
    )

    ax.set_title("(d) Exp. K7: Actual 5,022-DOF FEM Action Hessian $S_2 = G_2\\mathcal{O}_2$", fontweight="bold", pad=8)
    ax.set_xlabel("Temperature Shift $\\delta T = T_H - T_{\\mathrm{EP}}^{M_2}$   ($\\times 10^{-3}$)")
    ax.set_ylabel("Real Symmetric Action Hessian Eigenvalues $\\mu_\\pm(\\delta T)$")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-5.2, 1.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.94, fontsize=6.4)

    FIG_DIR.mkdir(exist_ok=True); PAPER_DIR.mkdir(exist_ok=True)
    out_path = FIG_DIR / out_name
    fig.savefig(out_path, dpi=220, facecolor=bg)
    plt.close(fig)
    print(f"Saved -> {out_path}")
    if not dark:
        shutil.copy2(out_path, PAPER_DIR / out_name)
        print(f"Copied -> {PAPER_DIR / out_name}")


if __name__ == "__main__":
    render_fig4(dark=True)
    render_fig4(dark=False)
