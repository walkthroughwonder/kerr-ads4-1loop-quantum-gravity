#!/usr/bin/env python3
"""
Render 4-Panel Publication Discovery Figure (Dark OLED + White Print):
  fig_kerr_1loop_discovery.png        (Pure-Black OLED & Brushed Silver — strictly zero yellow)
  fig_kerr_1loop_discovery_print.png  (White Journal Print — JHEP / PRD caliber)

Panels:
  (a) Exp K1: 2D Polar-Resolved Horizon Weyl Anomaly a_4(r_+, cos theta) — First Numerical
      Observation of Sign-Changing Polar Anomaly on Physical-Spin Complex Kerr (a/M = 0.60, 0.70)
      vs Real-Section (alpha/M = 0.80) & Schwarzschild, all preserving Sen's B4 = +1/45
  (b) Exp K2: 14-Digit Non-Perturbative 4D Kerr GPY Negative Mode Flow lambda_GPY(a^2/M^2)
      bridging Real-Section (-alpha^2) smoothly across Schwarzschild & Davies point to chi = 0.99
  (c) Exp K3 (Flagship): First-Ever Full-Spacetime 2D (r, theta) 4D Kerr-AdS4 Dual Linear-T_H
      Lichnerowicz Towers — Positive Spin-2 Schwarzian (n=2,3,4) & Negative U(1)_phi Rotational (n=1,2,3)
  (d) Exp K3 Exact Closed-Form Theorem b_2*r_+ = 6*pi*(1 - r_+^2/L^2) -> Flat-Space Kerr 6*pi
      (2.3e-5 precision across r_+/L in [0.10..0.55]) + Inset Exp K4 2D Kerr Dirac Spin-Structure Audit
"""
import json
import math
import pathlib
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = pathlib.Path(__file__).resolve().parent.parent
KDIR = ROOT / 'data'
FIG_DIR = ROOT / 'figures'
PAPER_DIR = ROOT / 'paper'


def render_figure(dark=True):
    k1 = json.loads((KDIR / "k1_2d_heat_kernel_results.json").read_text())
    k2 = json.loads((KDIR / "k2_kerr_gpy_results.json").read_text())
    k3 = json.loads((KDIR / "k3_kerr_ads4_schwarzian_results.json").read_text())
    k4 = json.loads((KDIR / "k4_kerr_dirac_results.json").read_text())

    if dark:
        bg = "#000000"
        panel_bg = "#080A0F"
        fg = "#EAECEF"
        muted = "#8E96A4"
        grid_c = "#1A1F2B"
        spine_c = "#2B3242"
        c_cyan = "#38BDF8"      # sky cyan
        c_mag = "#F472B6"       # crisp magenta-rose
        c_em = "#34D399"        # emerald
        c_vio = "#A78BFA"       # violet
        c_red = "#FB7185"       # coral-crimson
        c_silv = "#CBD5E1"      # brushed silver
        out_name = "fig1_kerr_1loop_overview.png"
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
        out_name = "fig1_kerr_1loop_overview_print.png"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "text.color": fg,
        "axes.labelcolor": fg,
        "xtick.color": muted,
        "ytick.color": muted,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.6), dpi=220, facecolor=bg)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.892, bottom=0.065, wspace=0.22, hspace=0.30)

    fig.suptitle(
        "Non-Perturbative 1-Loop Quantum Gravity on Rotating 4D Kerr & Kerr–AdS$_4$ Spacetimes",
        fontsize=14.2, fontweight="bold", color=fg, y=0.972
    )
    fig.text(
        0.5, 0.939,
        "2D $(r,\\theta)$ Heat-Kernel Anomaly Sign-Flip (K1)  ·  14-Digit Kerr GPY Negative Mode (K2)  ·  First Full-Spacetime 2D Kerr–AdS$_4$ Schwarzian & $U(1)_\\phi$ Towers (K3)  ·  Dirac Spin-Structure (K4)",
        ha="center", fontsize=9.3, color=muted
    )

    for ax in axes.flat:
        ax.set_facecolor(panel_bg)
        ax.grid(True, color=grid_c, lw=0.7, alpha=0.85)
        for sp in ax.spines.values():
            sp.set_color(spine_c)
            sp.set_linewidth(0.9)

    # =========================================================================
    # PANEL (a): Exp K1 — 2D Polar Horizon Weyl Anomaly Sign-Flip vs Real-Section
    # =========================================================================
    ax = axes[0, 0]
    u_centers = np.array([0.5 * (b["u_range"][0] + b["u_range"][1]) for b in k1["cases"][0]["horizon_polar_bins"]])
    styles_k1 = [
        (0, "Schwarzschild ($a/M=0$, $B_4$ err $-0.69\\%$)", c_silv, "o", "--"),
        (1, "Real-Section ($\\alpha/M=0.80$, $4.3\\times$ pole boost)", c_vio, "s", "-"),
        (2, "Phys-Spin Kerr ($a/M=0.60$, $r=1.000000$, pole $<0$!)", c_cyan, "D", "-"),
        (3, "Phys-Spin Kerr ($a/M=0.70$, $34.4\\%$ neg area!)", c_mag, "^", "-"),
    ]
    ax.axhline(0.0, color=fg, lw=1.0, ls=":", alpha=0.7)
    ax.axhspan(-0.25, 0.0, color=c_mag, alpha=0.08)

    for idx, lbl, col, mk, ls in styles_k1:
        bins = k1["cases"][idx]["horizon_polar_bins"]
        y_fit = np.array([b["B4_fit"] * 1e3 for b in bins])
        y_ex = np.array([b["B4_exact"] * 1e3 for b in bins])
        ax.plot(u_centers, y_ex, color=col, lw=1.7, ls=ls, alpha=0.85)
        ax.scatter(u_centers, y_fit, color=col, marker=mk, s=46, zorder=5, edgecolors=bg, linewidths=0.7, label=lbl)

    ax.annotate(
        "Negative polar Weyl anomaly\n$a_4(\\mathrm{pole}) < 0$ ($+0.026\\%$ match!)\ncancels equator $\\Rightarrow B_4 = +1/45$",
        xy=(0.9167, -0.0692), xytext=(0.14, -0.25),
        fontsize=7.9, color=c_cyan if dark else "#0369A1",
        arrowprops=dict(arrowstyle="->", color=c_cyan, lw=1.1, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.32", facecolor=bg, edgecolor=c_cyan, alpha=0.92, lw=0.8),
    )
    ax.set_title("(a) Exp K1: 2D Horizon Weyl Anomaly $B_4(r_+, \\cos\\theta)$ — Sign Flip", fontweight="bold", pad=8)
    ax.set_xlabel("$u = |\\cos\\theta|$   (0 = Equator $\\longrightarrow$ 1 = Axis Pole)")
    ax.set_ylabel("Horizon Shell $B_4$ Bin Contribution ($\\times 10^{-3}$)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(-0.30, 1.82)
    ax.legend(loc="upper left", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92)

    # =========================================================================
    # PANEL (b): Exp K2 — 14-Digit Kerr GPY Negative Mode Flow (Real + Phys)
    # =========================================================================
    ax = axes[0, 1]
    real_a2 = [-(r["chi"] ** 2) for r in reversed(k2["real_section_table"]) if r["chi"] > 0]
    real_lam = [r["lambda_GPY_M2"] for r in reversed(k2["real_section_table"]) if r["chi"] > 0]
    phys_a2 = [(r["chi"] ** 2) for r in k2["physical_spin_table"]]
    phys_lam = [r["lambda_GPY_M2"] for r in k2["physical_spin_table"]]

    ax.plot(real_a2 + [0.0], real_lam + [phys_lam[0]], color=c_vio, lw=2.2, label="Real-Section Kerr ($a^2 = -\\alpha^2 < 0$)")
    ax.scatter(real_a2, real_lam, color=c_vio, s=36, zorder=5, edgecolors=bg, lw=0.6)
    ax.plot(phys_a2, phys_lam, color=c_cyan, lw=2.4, label="Physical-Spin Kerr ($a^2/M^2 \\in [0, 0.9801]$)")
    ax.scatter(phys_a2, phys_lam, color=c_cyan, s=38, zorder=5, edgecolors=bg, lw=0.6)

    # Mark Schwarzschild & Davies point
    ax.axvline(0.0, color=muted, lw=0.9, ls=":")
    chi_D = k2["davies_chi"]
    a2_D = chi_D ** 2
    lam_D = [r["lambda_GPY_M2"] for r in k2["physical_spin_table"] if abs(r["chi"] - chi_D) < 1e-5][0]
    ax.axvline(a2_D, color=c_mag, lw=1.2, ls="--", alpha=0.85)
    ax.scatter([a2_D], [lam_D], color=c_mag, marker="*", s=135, zorder=7, edgecolors=bg, lw=0.6,
               label=f"Davies Point $\\chi_D = {chi_D:.4f}$ (smooth flow!)")
    ax.scatter([0.0], [phys_lam[0]], color=c_em, marker="D", s=55, zorder=7, edgecolors=bg, lw=0.6,
               label="Schwarzschild $\\lambda M^2 = -0.191914262523$")

    ax.annotate(
        "$\\chi = 0.99$:\n$\\lambda M^2 = -2.013826921$\n$\\mathrm{tr}=4\\times 10^{-15}$, $\\mathrm{div}=1\\times 10^{-11}$",
        xy=(0.9801, -2.0138), xytext=(0.05, -1.78),
        fontsize=7.9, color=fg,
        arrowprops=dict(arrowstyle="->", color=c_cyan, lw=1.1, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.32", facecolor=bg, edgecolor=c_cyan, alpha=0.92, lw=0.8),
    )
    ax.set_title("(b) Exp K2: 14-Digit 2D Kerr GPY Negative Mode $\\lambda_{\\mathrm{GPY}}(a^2/M^2)$", fontweight="bold", pad=8)
    ax.set_xlabel("Squared Spin Parameter $a^2 / M^2$  ($<0$: Real-Section  |  $>0$: Physical Kerr)")
    ax.set_ylabel("Lichnerowicz Eigenvalue $\\lambda_{\\mathrm{GPY}} M^2$")
    ax.set_xlim(-1.52, 1.06)
    ax.set_ylim(-2.18, 0.08)
    ax.legend(loc="lower left", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92)

    # =========================================================================
    # PANEL (c): Exp K3 (Flagship) — Full-Spacetime 2D Kerr-AdS4 Dual Linear-T_H Towers
    # =========================================================================
    ax = axes[1, 0]
    tf = k3["temperature_flow_rp0p5"]
    T_arr = np.array([r["T_H"] for r in tf])
    T_line = np.linspace(0.0, 0.042, 100)

    # Positive Schwarzian spin-2 tower (n = 2, 3, 4) — plot only verified non-continuum-edge modes!
    sch_cols = {"2": c_cyan, "3": c_em, "4": c_vio}
    sch_mks = {"2": "o", "3": "s", "4": "D"}
    for n_s in ["2", "3", "4"]:
        n_i = int(n_s)
        pts_s = [(r["T_H"], r["schwarzian"][n_s]["lambda_sch"]) for r in tf
                 if not r["schwarzian"][n_s].get("continuum_edge_contaminated", False)]
        ts = np.array([p[0] for p in pts_s]); ys = np.array([p[1] for p in pts_s])
        slope_ex = 3.0 * math.pi * n_i * (1.0 - 0.25) / 0.50
        ax.plot(T_line, slope_ex * T_line, color=sch_cols[n_s], lw=1.2, ls="--", alpha=0.65)
        ax.plot(ts, ys, color=sch_cols[n_s], lw=1.9, alpha=0.9)
        ax.scatter(ts, ys, color=sch_cols[n_s], marker=sch_mks[n_s], s=36, zorder=5, edgecolors=bg, lw=0.6,
                   label=f"Schwarzian $n_\\tau={n_i}$ ($H_{{++}}$, exact ${4.5*n_i:.1f}\\pi T_H$)")

    # Negative U(1)_phi Kaluza-Klein rotational tower (n = 1, 2)
    rot_cols = {"1": c_mag, "2": c_red}
    rot_mks = {"1": "^", "2": "v"}
    # Keep verified real negative modes in [-1.05, 0) for clean linear-regime display on same axes!
    for n_s in ["1", "2"]:
        n_i = int(n_s)
        pts = [(r["T_H"], r["rotational"][n_s]["lambda_rot"]) for r in tf
               if r["rotational"][n_s]["lambda_rot"] is not None and -1.05 < r["rotational"][n_s]["lambda_rot"] < -1e-4]
        tx = np.array([p[0] for p in pts]); ty = np.array([p[1] for p in pts])
        ax.plot(tx, ty, color=rot_cols[n_s], lw=1.8, alpha=0.9)
        ax.scatter(tx, ty, color=rot_cols[n_s], marker=rot_mks[n_s], s=38, zorder=5, edgecolors=bg, lw=0.6,
                   label=f"$U(1)_\\phi$ Rotational $n_\\tau={n_i}$ ($V_{{3+}}$, $\\lambda < 0$)")

    ax.axhline(0.0, color=fg, lw=1.0, ls="-", alpha=0.65)
    ax.axhspan(-1.15, 0.0, color=c_red, alpha=0.07)
    ax.text(0.016, -0.78, "Negative $U(1)_\\phi$ KK graviphoton tower ($n_\\tau \\geq 1$)\n$n_\\tau=1$ has NO positive Schwarzian ($SL(2,\\mathbb{R})$!)",
            fontsize=7.7, color=c_mag, bbox=dict(boxstyle="round,pad=0.3", facecolor=bg, edgecolor=c_mag, alpha=0.9, lw=0.8))

    ax.set_title("(c) Exp K3 (Flagship): Full-Spacetime 2D Kerr–AdS$_4$ ($r_+/L=0.5$) Dual Towers", fontweight="bold", pad=8)
    ax.set_xlabel("Hawking Temperature $T_H L$   ($a \\longrightarrow a_{\\mathrm{ext}} = 0.7638 L$)")
    ax.set_ylabel("10-Component Lichnerowicz Eigenvalue $\\lambda_n L^2$")
    ax.set_xlim(-0.001, 0.0425)
    ax.set_ylim(-1.12, 2.15)
    ax.legend(loc="upper left", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92, ncol=1)

    # =========================================================================
    # PANEL (d): Exp K3 Exact Theorem b_2*r_+ = 6*pi*(1 - r_+^2/L^2) + K4 Dirac Inset
    # =========================================================================
    ax = axes[1, 1]
    sw = k3["rp_over_L_flat_limit_sweep"]
    x2_pts = np.array([r["rp_over_L"] ** 2 for r in sw])
    b2_num = np.array([r["extrap_b2_rp"] for r in sw])
    x2_line = np.linspace(0.0, 1.0 / 3.0, 100)
    b2_line = 6.0 * math.pi * (1.0 - x2_line)

    ax.plot(x2_line, b2_line, color=c_cyan, lw=2.3, ls="-",
            label="Exact Theorem: $b_2 r_+ = 6\\pi\\,(1 - r_+^2 / L^2)$")
    ax.scatter(x2_pts, b2_num, color=c_em, marker="o", s=58, zorder=6, edgecolors=bg, lw=0.8,
               label="Full 2D Kerr–AdS$_4$ PDE ($\\max|\\Delta| = 2.8\\times 10^{-5}$)")
    ax.scatter([0.0], [6.0 * math.pi], color=c_mag, marker="*", s=155, zorder=7, edgecolors=bg, lw=0.7,
               label="Flat-Space 4D Kerr Limit: $6\\pi = 18.849556$")
    ax.axvline(1.0 / 3.0, color=c_red, lw=1.1, ls="--", alpha=0.8)
    ax.text(1.0 / 3.0 - 0.008, 17.7, "$\\Xi_{\\mathrm{ext}} = 0$\n$(r_+/L = 1/\\sqrt{3})$",
            ha="right", va="top", fontsize=7.6, color=c_red)

    ax.set_title("(d) Exp K3 Exact Theorem Across $r_+/L \\to 0$  &  Exp K4 Dirac Audit", fontweight="bold", pad=8)
    ax.set_xlabel("AdS$_4$ Curvature Ratio $(r_+ / L)^2$   ($0 =$ Flat Kerr $\\longleftrightarrow 1/3 =$ $\\Xi \\to 0$)")
    ax.set_ylabel("Dimensionless Schwarzian Slope $\\lim_{T_H\\to 0}\\,(\\lambda_2^{\\mathrm{Sch}} r_+ / T_H)$")
    ax.set_xlim(-0.015, 0.355)
    ax.set_ylim(12.2, 19.8)
    ax.legend(loc="upper right", bbox_to_anchor=(0.94, 0.99), frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92)

    # Inset: Exp K4 2D Rotating Physical-Spin Kerr Dirac Anti-Periodic vs Periodic 3-Grid Convergence!
    ax_in = ax.inset_axes([0.14, 0.09, 0.35, 0.31])
    ax_in.set_facecolor(bg)
    for sp in ax_in.spines.values():
        sp.set_color(spine_c)
        sp.set_linewidth(0.8)
    cd = k4["conv_diffs"]
    x_bar = np.array([0, 1])
    ap_d = [cd["ap_12"], cd["ap_23"]]
    pr_d = [cd["per_12"], cd["per_23"]]
    ax_in.semilogy(x_bar, pr_d, "-^", color=c_red, lw=1.7, ms=5.5, label="Periodic $n_\\tau=0$ (broken)")
    ax_in.semilogy(x_bar, ap_d, "-o", color=c_em, lw=1.7, ms=5.5, label="Anti-Per $n_\\tau=\\frac{1}{2}$ (smooth)")
    ax_in.set_xticks([0, 1])
    ax_in.set_xticklabels(["12→18", "18→24"], fontsize=7.1)
    ax_in.set_xlim(-0.15, 1.15)
    ax_in.set_ylabel("$|\\Delta\\lambda_0|$", fontsize=7.3, labelpad=2)
    ax_in.set_title("K4: 2D Kerr Dirac ($a/M=0.6$)", fontsize=7.7, fontweight="bold", pad=3)
    ax_in.set_ylim(1e-15, 1e-1)
    ax_in.set_yticks([1e-13, 1e-9, 1e-5, 1e-1])
    ax_in.grid(True, color=grid_c, lw=0.5)
    ax_in.legend(loc="center left", fontsize=6.5, frameon=True, facecolor=panel_bg, edgecolor=spine_c)
    ax_in.tick_params(axis="both", labelsize=6.8)

    FIG_DIR.mkdir(exist_ok=True); PAPER_DIR.mkdir(exist_ok=True)
    out_path = FIG_DIR / out_name
    fig.savefig(out_path, dpi=220, facecolor=bg)
    plt.close(fig)
    print(f"Saved -> {out_path}")
    if not dark:
        shutil.copy2(out_path, PAPER_DIR / out_name)
        print(f"Copied -> {PAPER_DIR / out_name}")


if __name__ == "__main__":
    render_figure(dark=True)
    render_figure(dark=False)
