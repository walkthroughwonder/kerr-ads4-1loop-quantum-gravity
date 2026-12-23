#!/usr/bin/env python3
"""
Render Figure 4 (Dark OLED + White Print, 3x2) — Experiments K6 & K7 (v1.3.0 Theorems 2' & 3):
  fig4_k6_k7_krein_ep.png
  fig4_k6_k7_krein_ep_print.png

Panels:
  (a) Theorem 2' (Exp. K6): Exact Closed-Form -24*pi*x^2/(1+3*x^4) vs. Fixed-sigma_r 4-Octave PDE
      (0.0043% at x=0.50, 0.0095% at x=0.55) + Falsified Naive NHEK + Inset Exact Rational N_Krein(x)
  (b) Theorem 2' (Exp. K6): Zero-Bias Tightening (v1.2.0 Numerical MAE vs. v1.3.0 Exact Closed-Form,
      up to 17x tighter) & Exact Scaling Limit b_1^rot r_+ / x^2 = -24*pi/(1+3*x^4) -> -24*pi (x -> 0)
  (c) Theorem 3A (Exp. K7): Non-Hermitian Jordan-Block Biorthogonal Collapse & Petermann Factor
      on Covariant L^2 FEM M2 (n_tau = 1 & n_tau = 2) + Inset Complex-T_H Monodromy (n=1, 2)
  (d) Theorem 3B (Exp. K7): Infinite Higher-Harmonic EP Tower T_EP(r_+/L, n_tau) ~ omega_*(r_+/L)/(2*pi*n_tau) -> 0+
      across n_tau = 1..8 & r_+/L in {0.30, 0.40, 0.50, 0.55} + Inset Flat Matsubara Collapse omega_EP -> omega_*
  (e) Theorem 3C (Exp. K7): Continuous Post-EP Complex-Pair Trajectory (n_tau = 1) Crossing the Exact
      +2.25/L^2 AdS4 L^2 TT Continuum Edge Inside Omega_H L > 1 & Dissolving Before Omega_H L = 1
  (f) Theorem 3D (Exp. K7): Actual 5,022 / 5,008 / 4,991-DOF Curved P_2 FEM M2 2x2 Projected Action Hessian
      S_2(dT) Smooth (-, +) Signature Through T_EP for n_tau = 1, 2, 3 (Zero Stokes Jump, Phase +1)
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
        "font.size": 9.4,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.1,
        "text.color": fg,
        "axes.labelcolor": fg,
        "xtick.color": muted,
        "ytick.color": muted,
    })

    fig, axes = plt.subplots(3, 2, figsize=(14.8, 15.2), dpi=220, facecolor=bg)
    fig.subplots_adjust(left=0.068, right=0.928, top=0.924, bottom=0.045, wspace=0.28, hspace=0.31)

    fig.suptitle(
        "Exps. K6 & K7: Exact Closed-Form Rotational Theorem, Infinite EP Tower & All-Harmonic Phase Continuity",
        fontsize=13.2, fontweight="bold", color=fg, y=0.978
    )
    fig.text(
        0.5, 0.954,
        "Exact $-24\\pi x^2/(1+3x^4)$ Law (a)  ·  17$\\times$ Zero-Bias Tightening & $-24\\pi$ Limit (b)  ·  "
        "$n_\\tau\\!=\\!1,2$ Jordan Block & Monodromy (c)  ·  Infinite $n_\\tau\\!=\\!1..8$ EP Tower (d)  ·  "
        "$+2.25/L^2$ & $\\Omega_H L\\!=\\!1$ (e)  ·  $n_\\tau\\!=\\!1,2,3$ FEM Hessian (f)",
        ha="center", fontsize=8.3, color=muted
    )

    for ax in axes.flat:
        ax.set_facecolor(panel_bg)
        ax.grid(True, color=grid_c, lw=0.7, alpha=0.85)
        for sp in ax.spines.values():
            sp.set_color(spine_c)
            sp.set_linewidth(0.9)

    # =========================================================================
    # PANEL (a): Theorem 2' — Exact Closed-Form -24*pi*x^2/(1+3*x^4) vs PDE
    # =========================================================================
    ax = axes[0, 0]
    rows13 = [r for r in k6["mae_all_13_radii"] if r["b1_exact"] is not None]
    x_pde = np.array([r["x"] for r in rows13 if "pde_fixed_sigr" in r][::-1])
    b_pde = np.array([r["pde_fixed_sigr"]["b_4pt_log_quad"] for r in rows13 if "pde_fixed_sigr" in r][::-1])

    x_max_ext = 1.0 / math.sqrt(3.0)
    x_grid = np.linspace(0.0, x_max_ext, 180)
    b_exact_curve = -24.0 * math.pi * (x_grid ** 2) / (1.0 + 3.0 * (x_grid ** 4))
    b_naive = -60.0 * math.pi * (1.0 + x_grid**2) * (1.0 + 6.0 * x_grid**2 - 3.0 * x_grid**4) / (
        (1.0 + 3.0 * x_grid**4) * (5.0 - 6.0 * x_grid**2 - 3.0 * x_grid**4)
    )
    ax.plot(x_grid, b_naive, color=c_red, lw=1.5, ls=":", alpha=0.78,
            label="Falsified naive NHEK ($16\\pi\\chi_J / I_{\\phi\\phi} \\to -12\\pi$)")
    ax.plot(x_grid, b_exact_curve, color=c_cyan, lw=2.3,
            label="Theorem 2: Exact $-24\\pi x^2/(1+3x^4)$ (0==0 SymPy)")
    ax.scatter(x_pde, b_pde, color=c_em, marker="o", s=44, zorder=6, edgecolors=bg, lw=0.7,
               label="Fixed-$\\sigma_r$ 4-Octave PDE ($0.004\\%$–$0.13\\%$, $x\\geq 0.10$)")
    ax.scatter([0.0, x_max_ext], [0.0, -6.0 * math.pi], color=c_mag, marker="*", s=135, zorder=7, edgecolors=bg, lw=0.6,
               label="Exact endpoints: $0$ ($x=0$) & $-6\\pi$ ($x=1/\\sqrt{3}$)")
    ax.axvline(x_max_ext, color=c_silv, lw=1.0, ls="--", alpha=0.7)

    ax.set_title("(a) Exp. K6: Exact Closed-Form Theorem 2 vs. Fixed-$\\sigma_r$ PDE", fontweight="bold", pad=7)
    ax.set_xlabel("AdS$_4$ Horizon Ratio $x = r_+ / L$   ($0 =$ Flat Kerr $\\longleftrightarrow 1/\\sqrt{3}$)")
    ax.set_ylabel("Rotational Slope $b_1^{\\mathrm{rot}}(x)\\, r_+$")
    ax.set_xlim(-0.02, 0.605)
    ax.set_ylim(-55.0, 2.8)
    ax.legend(loc="center left", bbox_to_anchor=(0.015, 0.56), frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92, fontsize=6.6)

    ax_in = ax.inset_axes([0.525, 0.10, 0.405, 0.34])
    ax_in.set_facecolor(bg)
    for sp in ax_in.spines.values():
        sp.set_color(spine_c); sp.set_linewidth(0.8)
    n_kr = -6.0 * x_grid**2 * (1.0 - x_grid**2)**2 / (1.0 + 6.0 * x_grid**2 - 3.0 * x_grid**4)
    ax_in.plot(x_grid, n_kr, color=c_vio, lw=2.0)
    ax_in.axhline(0.0, color=muted, lw=0.7, ls=":")
    ax_in.set_title("Exact Rational Krein Norm $\\mathcal{N}_{\\mathrm{Krein}}(x)$", fontsize=6.5, fontweight="bold", pad=2)
    ax_in.set_xlabel("$x = r_+/L$", fontsize=6.4, labelpad=1)
    ax_in.set_ylabel("$\\mathcal{N}_{\\mathrm{Krein}}$", fontsize=6.4, labelpad=1)
    ax_in.set_xlim(-0.02, 0.59)
    ax_in.set_xticks([0.0, 0.2, 0.4, 0.55])
    ax_in.grid(True, color=grid_c, lw=0.5)
    ax_in.tick_params(labelsize=6.0)

    # =========================================================================
    # PANEL (b): Zero-Bias Tightening & Exact -24*pi Scaling Closure
    # =========================================================================
    ax = axes[0, 1]
    core_rows = [r for r in k6["mae_all_13_radii"] if 0.10 <= r["x"] <= 0.55][::-1]
    xc = np.array([r["x"] for r in core_rows])
    err_exact = np.array([r["pde_fixed_sigr"]["rel_err_vs_exact_pct"] for r in core_rows])
    err_v12 = np.array([
        100.0 * abs(r["pde_fixed_sigr"]["b_4pt_log_quad"] - r["v12_biased_b1_MAE"]) / abs(r["v12_biased_b1_MAE"])
        for r in core_rows
    ])
    ratio_pde = np.array([r["pde_fixed_sigr"]["b_4pt_log_quad"] / (r["x"] ** 2) for r in core_rows])
    ratio_exact_curve = -24.0 * math.pi / (1.0 + 3.0 * (x_grid ** 4))

    ax.semilogy(xc, err_v12, "--s", color=c_red, lw=1.7, ms=5.0, alpha=0.85,
                label="v1.2 Numerical MAE err ($O(h z^2)$ bias)")
    ax.semilogy(xc, err_exact, "-o", color=c_cyan, lw=2.2, ms=5.6, zorder=6,
                label="v1.3 Exact Thm. 2 err ($0.0043\\%$ at $0.50$)")
    ax.set_ylabel("Relative PDE Residual $|\\Delta b_1 / b_1|$  (%)", color=c_cyan)
    ax.tick_params(axis="y", colors=c_cyan)
    ax.set_ylim(1.6e-3, 0.85)

    ax2 = ax.twinx()
    ax2.plot(x_grid, ratio_exact_curve, color=c_em, lw=2.0, alpha=0.92,
             label="Exact $b_1 r_+/x^2 = -24\\pi/(1+3x^4)$ (right)")
    ax2.scatter(xc, ratio_pde, color=c_mag, marker="^", s=38, zorder=7, edgecolors=bg, lw=0.6,
                label="Fixed-$\\sigma_r$ PDE $b_1 r_+/x^2$ (right)")
    ax2.axhline(-24.0 * math.pi, color=c_em, lw=1.0, ls=":", alpha=0.85)
    ax2.set_ylabel("Scaled Slope $b_1^{\\mathrm{rot}}(x)\\, r_+ / x^2$", color=c_em)
    ax2.tick_params(axis="y", colors=c_em)
    ax2.set_ylim(-83.5, -51.5)
    for sp in ax2.spines.values():
        sp.set_color(spine_c)

    ax.annotate("17$\\times$ tighter\n$0.0043\\%$", xy=(0.50, 0.00434), xytext=(0.355, 0.0033),
                fontsize=6.9, fontweight="bold", color=c_cyan,
                arrowprops=dict(arrowstyle="->", color=c_cyan, lw=1.0))
    ax.text(0.03, 0.96,
            "Flat Kerr ($x=0$): $J_{\\mathrm{tot}}(0)\\equiv 0$ ($4\\pi(10+3\\pi)$ exact)\n"
            "$b_1 r_+/x^2 \\to -24\\pi = -75.398$, $\\lambda_1^{\\mathrm{rot}}/T_H^2 \\to -77.2$",
            transform=ax.transAxes, fontsize=6.6, color=fg, va="top",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=bg, edgecolor=c_em, alpha=0.92, lw=0.8))

    ax.set_title("(b) Exp. K6: Zero-Bias Tightening & Exact $-24\\pi$ Flat Limit", fontweight="bold", pad=7)
    ax.set_xlabel("AdS$_4$ Horizon Ratio $x = r_+ / L$")
    ax.set_xlim(0.0, 0.59)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.015, 0.02), frameon=True,
              facecolor=bg, edgecolor=spine_c, framealpha=0.93, fontsize=6.3)

    # =========================================================================
    # PANEL (c): Theorem 3A — Biorthogonal Collapse (n=1 & n=2) & Monodromy
    # =========================================================================
    ax = axes[1, 0]
    fem_bio = k7["fem_covariant_L2_biorthogonal"]
    dT_pre = np.array([r["dT"] for r in fem_bio["pre_EP"]])
    ov_pre = np.array([r["overlap_b0"] for r in fem_bio["pre_EP"]])
    kp_pre = np.array([r["K_P_b0"] for r in fem_bio["pre_EP"]])
    dT_post = np.array([r["dT"] for r in fem_bio["post_EP"]])
    ov_post = np.array([r["overlap_b0"] for r in fem_bio["post_EP"]])
    kp_post = np.array([r["K_P_b0"] for r in fem_bio["post_EP"]])

    ht = k7["higher_harmonic_ep_tower"]
    fb2 = ht["fem_m2_n2_biorthogonal"]
    dT_n2 = np.array([r["dT"] for r in fb2["points"]])
    ov_n2 = np.array([r["overlap"] for r in fb2["points"]])
    kp_n2 = np.array([r["K_P"] for r in fb2["points"]])

    ax.loglog(dT_pre, ov_pre, "-o", color=c_cyan, lw=2.0, ms=5.0,
              label=f"$n_\\tau\\!=\\!1$ Overlap Pre ($\\alpha\\!=\\!{fem_bio['exp_pre']['alpha_overlap']:.3f}$)")
    ax.loglog(dT_post, ov_post, "--s", color=c_em, lw=1.8, ms=4.6,
              label=f"$n_\\tau\\!=\\!1$ Overlap Post ($\\alpha\\!=\\!{fem_bio['exp_post']['alpha_overlap']:.3f}$)")
    ax.loglog(dT_n2, ov_n2, ":D", color=c_vio, lw=1.9, ms=5.2,
              label=f"$n_\\tau\\!=\\!2$ Overlap ($\\alpha\\!=\\!{fb2['slope_overlap']:.3f}$)")

    ax2 = ax.twinx()
    ax2.loglog(dT_pre, kp_pre, "-^", color=c_mag, lw=2.0, ms=5.0,
               label=f"$n_\\tau\\!=\\!1$ $K_P$ Pre ($\\gamma\\!=\\!{fem_bio['exp_pre']['gamma_Petermann']:.3f}$, right)")
    ax2.loglog(dT_n2, kp_n2, "--v", color=c_red, lw=1.8, ms=5.2,
               label=f"$n_\\tau\\!=\\!2$ $K_P$ ($\\gamma\\!=\\!{abs(fb2['slope_KP']):.3f}$, right)")
    ax2.set_ylabel("Petermann Factor $K_P = |\\langle v_L|M|v_R\\rangle|^{-2}$", color=c_mag)
    ax2.tick_params(axis="y", colors=c_mag)
    for sp in ax2.spines.values():
        sp.set_color(spine_c)

    ax.invert_xaxis()
    ax.set_title("(c) Exp. K7: Jordan-Block Self-Orthogonality & Monodromy ($n_\\tau=1,2$)", fontweight="bold", pad=7)
    ax.set_xlabel("Distance from EP $|T_H - T_{\\mathrm{EP}}|$   (approaching EP $\\longrightarrow$)")
    ax.set_ylabel("Covariant $L^2$ Overlap $|\\langle v_L|M|v_R\\rangle|$", color=c_cyan)
    ax.tick_params(axis="y", colors=c_cyan)
    ax.set_ylim(4.5e-4, 2.2)
    ax2.set_ylim(1.2e1, 1.5e7)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.50, 0.012), ncol=2, frameon=True,
              facecolor=bg, edgecolor=spine_c, framealpha=0.94, fontsize=5.9, columnspacing=0.8)

    ax_in = ax.inset_axes([0.27, 0.655, 0.46, 0.305])
    ax_in.set_facecolor(bg)
    for sp in ax_in.spines.values():
        sp.set_color(spine_c); sp.set_linewidth(0.8)
    m1 = k7["monodromy"]["loop1_enclosing"]
    m2 = k7["monodromy"]["loop2_control"]
    p1_a = np.array(m1["path_lam1"]); p1_b = np.array(m1["path_lam2"])
    p2_a = np.array(m2["path_lam1"])
    ax_in.plot(p1_a[:, 0], p1_a[:, 1], color=c_cyan, lw=1.6, label="$\\lambda_1\\to\\lambda_2$ ($n\\!=\\!1$)")
    ax_in.plot(p1_b[:, 0], p1_b[:, 1], color=c_mag, lw=1.6, ls="--", label="$\\lambda_2\\to\\lambda_1$ ($n\\!=\\!1$)")
    ax_in.plot(p2_a[:, 0], p2_a[:, 1], color=c_em, lw=1.3, label="Ctrl ($6\\times 10^{-12}$)")
    ax_in.scatter([-3.2612], [0.0], color=c_red, marker="*", s=48, zorder=6)
    ax_in.set_title("Monodromy ($n\\!=\\!1$: $10^{-11}$, $n\\!=\\!2$: $10^{-12}$)", fontsize=6.1, fontweight="bold", pad=2)
    ax_in.set_xlabel("$\\mathrm{Re}\\,\\lambda$", fontsize=6.0, labelpad=1)
    ax_in.set_ylabel("$\\mathrm{Im}\\,\\lambda$", fontsize=6.0, labelpad=1)
    ax_in.tick_params(labelsize=5.7)
    ax_in.grid(True, color=grid_c, lw=0.4)
    ax_in.legend(loc="lower right", fontsize=5.0, frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.88)

    # =========================================================================
    # PANEL (d): NEW v1.3.0 — Infinite Higher-Harmonic EP Tower n_tau = 1..8
    # =========================================================================
    ax = axes[1, 1]
    n50 = [r["n_tau"] for r in ht["rp050_harmonics_n1_to_n5"]] + [ht["rp050_high_n_36x12_sig010"][1]["n_tau"]]
    T50 = [r["T_ep"] for r in ht["rp050_harmonics_n1_to_n5"]] + [ht["rp050_high_n_36x12_sig010"][1]["T_ep"]]
    w50 = [r["omega_ep"] for r in ht["rp050_harmonics_n1_to_n5"]] + [ht["rp050_high_n_36x12_sig010"][1]["omega_ep"]]

    rad_series = {}
    for rv in (0.30, 0.40, 0.55):
        sub = [r for r in ht["radius_locus_n1_to_n3"] if abs(r["rp_over_L"] - rv) < 1e-6]
        sub.sort(key=lambda r: r["n_tau"])
        rad_series[rv] = (
            np.array([r["n_tau"] for r in sub]),
            np.array([r["T_ep"] for r in sub]),
            np.array([r["omega_ep"] for r in sub]),
        )

    n_cont = np.linspace(1.0, 8.2, 160)
    styles = [
        (0.30, rad_series[0.30][0], rad_series[0.30][1], rad_series[0.30][2], c_vio, "s", "$r_+/L=0.30$ ($\\omega_*\\approx 0.198$)"),
        (0.40, rad_series[0.40][0], rad_series[0.40][1], rad_series[0.40][2], c_mag, "^", "$r_+/L=0.40$ ($\\omega_*\\approx 0.140$)"),
        (0.50, np.array(n50), np.array(T50), np.array(w50), c_cyan, "o", "$r_+/L=0.50$ ($n\\!=\\!1..8,\\; \\omega_*\\approx 0.1131$)"),
        (0.55, rad_series[0.55][0], rad_series[0.55][1], rad_series[0.55][2], c_em, "D", "$r_+/L=0.55$ ($\\omega_*\\approx 0.1068$)"),
    ]
    for rv, ns, Ts, ws, col, mk, lbl in styles:
        w_star = ws[-1]
        ax.plot(n_cont, w_star / (2.0 * math.pi * n_cont), color=col, lw=1.2, ls="--", alpha=0.55)
        ax.plot(ns, Ts, color=col, lw=2.0, alpha=0.92)
        ax.scatter(ns, Ts, color=col, marker=mk, s=46, zorder=6, edgecolors=bg, lw=0.65, label=lbl)

    # Mark independent FEM M2 n=2 witness on r_+/L = 0.50!
    f_n2 = ht["fem_m2_n2_localization"]
    ax.scatter([2.0], [f_n2["T_ep_fem"]], color=c_red, marker="*", s=125, zorder=8, edgecolors=bg, lw=0.6,
               label=f"FEM $M_2$ $n_\\tau\\!=\\!2$ ($0.029\\%$ match)")

    ax.axhline(0.0, color=muted, lw=0.8, ls=":", alpha=0.6)
    ax.set_title("(d) Exp. K7: Infinite Higher-Harmonic EP Tower $T_{\\mathrm{EP}} \\simeq \\omega_*/(2\\pi n_\\tau) \\to 0^+$", fontweight="bold", pad=7)
    ax.set_xlabel("Euclidean Matsubara Harmonic $n_\\tau$   (all EPs strictly $\\Omega_H L > 1$)")
    ax.set_ylabel("Exceptional Point Temperature $T_{\\mathrm{EP}}(r_+/L, n_\\tau)\\, L$")
    ax.set_xlim(0.7, 8.4)
    ax.set_ylim(-0.001, 0.0365)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    ax.legend(loc="center right", bbox_to_anchor=(0.985, 0.30), frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.94, fontsize=6.0)

    # Upper-right inset: razor-flat Matsubara frequency collapse omega_EP = 2*pi*n_tau*T_EP -> omega_*!
    ax_in = ax.inset_axes([0.41, 0.54, 0.55, 0.42])
    ax_in.set_facecolor(bg)
    for sp in ax_in.spines.values():
        sp.set_color(spine_c); sp.set_linewidth(0.8)
    for rv, ns, Ts, ws, col, mk, _ in styles:
        ax_in.plot(ns, ws, color=col, lw=1.7, marker=mk, ms=4.0)
        ax_in.axhline(ws[-1], color=col, lw=0.8, ls=":", alpha=0.55)
    ax_in.set_title("Matsubara Frequency Collapse $\\omega_{\\mathrm{EP}} = 2\\pi n_\\tau T_{\\mathrm{EP}} \\to \\omega_*$", fontsize=6.4, fontweight="bold", pad=2)
    ax_in.set_xlabel("$n_\\tau$", fontsize=6.2, labelpad=1)
    ax_in.set_ylabel("$\\omega_{\\mathrm{EP}} L$", fontsize=6.2, labelpad=1)
    ax_in.set_xlim(0.7, 8.4)
    ax_in.set_ylim(0.085, 0.222)
    ax_in.set_xticks([1, 2, 3, 4, 5, 8])
    ax_in.tick_params(labelsize=5.9)
    ax_in.grid(True, color=grid_c, lw=0.45)

    # =========================================================================
    # PANEL (e): Continuous Post-EP Complex-Pair Trajectory Across +2.25/L^2 & HR
    # =========================================================================
    ax = axes[2, 0]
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
    ax.plot(a_ch, re_ch, "-o", color=c_cyan, lw=2.1, ms=4.8, label="Cheb (30×10) $\\mathrm{Re}(\\lambda_\\pm)$")
    ax.plot(a_fm, re_fm, "--s", color=c_vio, lw=1.8, ms=4.6, label="FEM $M_2$ ($w_2$) $\\mathrm{Re}(\\lambda_\\pm)$")
    ax.plot(a_ch, im_ch, "-^", color=c_mag, lw=2.0, ms=4.8, label="Cheb $|\\mathrm{Im}(\\lambda_\\pm)|$ (peak $+3.78i$ at $a=0.60$)")
    ax.plot(a_fm, im_fm, ":v", color=c_red, lw=1.7, ms=4.6, label="FEM $M_2$ $|\\mathrm{Im}(\\lambda_\\pm)|$ (diverges $>+2.25$)")

    ax.annotate("Sub-continuum TT pair\n$a=0.60$: $+1.53 \\pm 3.78i$\n($\\mathrm{div}=4.7\\times 10^{-7}$)",
                xy=(0.60, 1.529), xytext=(0.45, -2.5),
                fontsize=6.8, color=fg,
                arrowprops=dict(arrowstyle="->", color=c_cyan, lw=1.0),
                bbox=dict(boxstyle="round,pad=0.26", facecolor=bg, edgecolor=c_cyan, alpha=0.92, lw=0.8))

    ax.invert_xaxis()
    ax.set_title("(e) Exp. K7: Post-EP Complex Pair Crossing $+2.25/L^2$ & $\\Omega_H L=1$ ($n_\\tau=1$)", fontweight="bold", pad=7)
    ax.set_xlabel("Black Hole Spin $a / L$   ($r_+/L=0.50$; decreasing spin $\\longrightarrow$ $a_{\\mathrm{HR}}=0.25$)")
    ax.set_ylabel("Eigenvalue Real & Imaginary Parts ($L^2$)")
    ax.set_xlim(0.71, 0.12)
    ax.set_ylim(-3.4, 8.6)
    ax.legend(loc="upper left", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92, fontsize=6.2)

    # =========================================================================
    # PANEL (f): Actual 5,022/5,008/4,991-DOF FEM M2 Action Hessian (n=1, 2, 3)
    # =========================================================================
    ax = axes[2, 1]
    h1_rows = k7["actual_fem_m2_hessian_6pt"]
    h2_rows = ht["actual_fem_m2_hessian_n2_n3"]["2"]
    h3_rows = ht["actual_fem_m2_hessian_n2_n3"]["3"]

    dT1 = np.array([r["dT"] * 1e3 for r in h1_rows])
    m1_neg = np.array([r["eigs_S2"][0] for r in h1_rows])
    m1_pos = np.array([r["eigs_S2"][1] for r in h1_rows])
    detS1 = np.array([r["det_S2"] for r in h1_rows])

    dT2 = np.array([r["dT"] * 1e3 for r in h2_rows])
    m2_neg = np.array([r["eigs_S2"][0] for r in h2_rows])
    m2_pos = np.array([r["eigs_S2"][1] for r in h2_rows])
    detS2 = np.array([r["det_S2"] for r in h2_rows])

    dT3 = np.array([r["dT"] * 1e3 for r in h3_rows])
    m3_neg = np.array([r["eigs_S2"][0] for r in h3_rows])
    m3_pos = np.array([r["eigs_S2"][1] for r in h3_rows])
    detS3 = np.array([r["det_S2"] for r in h3_rows])

    ax.axvline(0.0, color=c_red, lw=1.3, ls=":", label="Jordan-Block EP ($\\delta T = 0$)")
    ax.axhline(0.0, color=muted, lw=0.9, ls="-", alpha=0.6)
    ax.plot(dT1, m1_pos, "-o", color=c_em, lw=2.1, ms=5.0, label="$n_\\tau\\!=\\!1$ (5,022 DOF) $\\mu_+,\\mu_-$")
    ax.plot(dT1, m1_neg, "-o", color=c_cyan, lw=2.1, ms=5.0)
    ax.plot(dT2, m2_pos, "--s", color=c_vio, lw=1.9, ms=5.0, label="$n_\\tau\\!=\\!2$ (5,008 DOF) $\\mu_+,\\mu_-$")
    ax.plot(dT2, m2_neg, "--s", color=c_vio, lw=1.9, ms=5.0)
    ax.plot(dT3, m3_pos, ":^", color=c_mag, lw=1.9, ms=5.2, label="$n_\\tau\\!=\\!3$ (4,991 DOF) $\\mu_+,\\mu_-$")
    ax.plot(dT3, m3_neg, ":^", color=c_mag, lw=1.9, ms=5.2)

    ax2 = ax.twinx()
    ax2.plot(dT1, detS1, "-D", color=c_red, lw=1.6, ms=4.2, alpha=0.85, label="$\\det(S_2)<0$ ($n\\!=\\!1$, right)")
    ax2.plot(dT2, detS2, "--v", color=c_silv, lw=1.5, ms=4.2, alpha=0.85, label="$\\det(S_2)<0$ ($n\\!=\\!2,3$, right)")
    ax2.plot(dT3, detS3, ":v", color=c_silv, lw=1.4, ms=4.0, alpha=0.75)
    ax2.set_ylabel("Action Hessian Determinant $\\det(S_2) < 0$", color=c_red)
    ax2.tick_params(axis="y", colors=c_red)
    ax2.set_ylim(-1.32, -0.78)
    for sp in ax2.spines.values():
        sp.set_color(spine_c)

    ax.text(
        0.50, 0.38,
        "Actual Curved $P_2$ FEM $M_2$ ($n_\\tau=1,2,3$):\n"
        "$\\mathrm{sym}(\\eta K) \\leq 5.4\\times 10^{-18}$, $\\mathrm{res}_{\\mathrm{inv}} \\leq 1.2\\times 10^{-12}$\n"
        "$\\det(S_2) \\in [-0.98, -0.91] < 0$ across ALL harmonics\n"
        "ZERO Stokes jump $\\Rightarrow$ universal continuous phase $+1$",
        transform=ax.transAxes, fontsize=6.7, color=fg, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=bg, edgecolor=c_em, alpha=0.94, lw=0.8),
    )

    ax.set_title("(f) Exp. K7: All-Harmonic FEM Action Hessian $S_2 = G_2\\mathcal{O}_2$ ($n_\\tau=1,2,3$)", fontweight="bold", pad=7)
    ax.set_xlabel("Temperature Shift $\\delta T = T_H - T_{\\mathrm{EP}}(n_\\tau)$   ($\\times 10^{-3}$)")
    ax.set_ylabel("Real Symmetric Action Hessian Eigenvalues $\\mu_\\pm(\\delta T)$")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-5.2, 1.35)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.012, 0.012), ncol=2, frameon=True,
              facecolor=bg, edgecolor=spine_c, framealpha=0.94, fontsize=5.8, columnspacing=0.7)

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
