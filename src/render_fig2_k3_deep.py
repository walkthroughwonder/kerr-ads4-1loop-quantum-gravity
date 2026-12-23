#!/usr/bin/env python3
"""
Render Figure 2 (Dark OLED + White Print) — Deep Flagship Analysis of Experiment K3:
  fig2_k3_deep_subleading_and_rotational.png
  fig2_k3_deep_subleading_and_rotational_print.png

Panels:
  (a) Full-Spacetime 2D Kerr-AdS4 Schwarzian Eigenfunction Anatomy:
      Radial throat profile |H_++(r, u=0)| + Exact NHEK Polar Universality |H_++(r_+, u)|/eq
      vs. 3.26x NHEK polar warp factor Gamma(theta) = 1 + (a^2/r_+^2) cos^2(theta)
  (b) Converged (48x16) 4-Octave Subleading Defect delta_n(tau*) = [lam_n*r_+/T_H - 3*pi*n*(1-x^2)] / (T_H*r_+)
      for n_tau = 2, 3, 4 (r_+/L = 0.50) and r_+/L = 0.20 (n=2): Analytic vs Log-Anomaly Audit
  (c) Negative U(1)_phi Kaluza-Klein Rotational Zero-Mode Tower Slope b_1^rot(r_+/L)
      across r_+/L in [0.15 .. 0.55] + Exact Matsubara Linearity Ratio b_2^rot / b_1^rot -> 2.00
  (d) Continuous Finite-T_H Flow of Negative U(1)_phi Rotational Mode lambda_1^rot(T_H)
      at r_+/L = 0.50 + Component Norm Anatomy (V_3+ graviphoton vs H_++ vs V_2+)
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
KDIR = ROOT / 'data'
FIG_DIR = ROOT / 'figures'
PAPER_DIR = ROOT / 'paper'


def render_fig2(dark=True):
    k3 = json.loads((KDIR / "k3_kerr_ads4_schwarzian_results.json").read_text())
    k3d = json.loads((KDIR / "k3_deep_subleading_rotational_results.json").read_text())
    k6 = json.loads((KDIR / "k6_rotational_krein_mae_results.json").read_text())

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
        out_name = "fig2_k3_deep_subleading_and_rotational.png"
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
        out_name = "fig2_k3_deep_subleading_and_rotational_print.png"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.6,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.9,
        "text.color": fg,
        "axes.labelcolor": fg,
        "xtick.color": muted,
        "ytick.color": muted,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.6), dpi=220, facecolor=bg)
    fig.subplots_adjust(left=0.068, right=0.928, top=0.892, bottom=0.068, wspace=0.29, hspace=0.31)

    fig.suptitle(
        "Deep Anatomy of Full-Spacetime 2D Kerr–AdS$_4$ Schwarzian & $U(1)_\\phi$ Rotational Modes",
        fontsize=14.0, fontweight="bold", color=fg, y=0.972
    )
    fig.text(
        0.5, 0.939,
        "NHEK Polar Universality (a)  ·  Converged $(48\\times 16)$ Subleading $O(T_H^2)$ Audit (b)  ·  Exact Thm. 2 $-24\\pi x^2/(1+3x^4)$ & $b_2/b_1\\to 2.000$ (c)  ·  $\\mathcal{PT}$-Breaking EP (d)",
        ha="center", fontsize=8.8, color=muted
    )

    for ax in axes.flat:
        ax.set_facecolor(panel_bg)
        ax.grid(True, color=grid_c, lw=0.7, alpha=0.85)
        for sp in ax.spines.values():
            sp.set_color(spine_c)
            sp.set_linewidth(0.9)

    # =========================================================================
    # PANEL (a): NHEK Polar Universality |H_++(r_+, u)| vs 3.26x Gamma(theta)
    #            + Radial Throat Decay Inset
    # =========================================================================
    ax = axes[0, 0]
    mode_ref = [r for r in k3["temperature_flow_rp0p5"] if abs(r["T_H"] - 0.001) < 1e-9][0]["schwarzian"]["2"]
    u_arr = np.array(mode_ref["u_grid"])
    pol_arr = np.array(mode_ref["H_pp_bolt_polar"])
    a_ref = mode_ref["a"]; rp_ref = mode_ref["rp"]
    gam_arr = (1.0 + (a_ref / rp_ref) ** 2 * u_arr ** 2)
    gam_norm = gam_arr / gam_arr[0]

    ax.plot(u_arr, gam_norm, color=c_mag, lw=2.2, ls="--",
            label="NHEK Polar Warp $\\Gamma(\\theta)/\\Gamma(\\frac{\\pi}{2}) = 1 + (a^2/r_+^2)\\cos^2\\theta$ ($3.26\\times$)")
    ax.plot(u_arr, 1.0 / gam_norm, color=c_vio, lw=1.6, ls=":",
            label="Inverse Warp $\\Gamma(\\theta)^{-1}$")
    ax.axhline(1.0, color=c_silv, lw=1.0, ls="-", alpha=0.55)
    ax.plot(u_arr, pol_arr, color=c_cyan, lw=2.2)
    ax.scatter(u_arr, pol_arr, color=c_em, s=46, zorder=6, edgecolors=bg, lw=0.7,
               label="Full 2D PDE $|H_{++}(r_+, u)| / |H_{++}(r_+, 0)|$ (dev $\\leq 0.19\\%$!)")

    ax.set_title("(a) NHEK Tetrad Polar Universality ($r_+/L=0.50$, $T_H=0.001$)", fontweight="bold", pad=8)
    ax.set_xlabel("$u = \\cos\\theta$   (0 = Equator $\\longrightarrow$ 1 = Rotation Pole)")
    ax.set_ylabel("Normalized Horizon Bolt Amplitude")
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(0.12, 3.72)
    ax.legend(loc="upper left", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92)

    # Radial throat localization inset inside Panel (a) (clean empty middle-left cavity)
    ax_in = ax.inset_axes([0.11, 0.44, 0.36, 0.27])
    ax_in.set_facecolor(bg)
    for sp in ax_in.spines.values():
        sp.set_color(spine_c); sp.set_linewidth(0.8)
    r_grid = np.array(mode_ref["r_grid"])
    hpp_r = np.array(mode_ref["H_pp_abs_2d"])[:, 0]
    hpp_r = hpp_r / max(1e-30, hpp_r[0])
    dr_norm = (r_grid - rp_ref) / rp_ref
    ax_in.loglog(dr_norm, hpp_r, "-o", color=c_cyan, lw=1.7, ms=3.2)
    ax_in.set_title("Radial Throat Profile $(r-r_+)/r_+$", fontsize=7.5, fontweight="bold", pad=3)
    ax_in.set_xlabel("$(r - r_+)/r_+$", fontsize=7.1, labelpad=1)
    ax_in.set_ylabel("$|H_{++}|$", fontsize=7.1, labelpad=1)
    ax_in.set_ylim(1e-7, 2.0)
    ax_in.grid(True, color=grid_c, lw=0.5)
    ax_in.tick_params(labelsize=6.6)

    # =========================================================================
    # PANEL (b): Converged (48x16) 4-Octave Subleading Defect delta_n(tau*) (n = 2, 3, 4)
    # =========================================================================
    ax = axes[0, 1]
    pa = k3d["part_a_subleading_schwarzian"]
    curves_b = [
        ("rp_0.50", "2", "$r_+/L=0.50,\\; n_\\tau=2$", c_cyan, "o"),
        ("rp_0.50", "3", "$r_+/L=0.50,\\; n_\\tau=3$", c_em, "s"),
        ("rp_0.50", "4", "$r_+/L=0.50,\\; n_\\tau=4$", c_vio, "D"),
        ("rp_0.20", "2", "$r_+/L=0.20,\\; n_\\tau=2$", c_mag, "^"),
    ]
    for rk, nk, lbl, col, mk in curves_b:
        if rk in pa and nk in pa[rk]:
            rows = [r for r in pa[rk][nk]["rows"] if r["div"] < 1e-3]
            ts = np.array([r["tau_star"] for r in rows])
            ds = np.array([r["delta_dimless"] for r in rows])
            ax.semilogx(ts, ds, color=col, lw=2.0, alpha=0.9)
            ax.scatter(ts, ds, color=col, marker=mk, s=42, zorder=5, edgecolors=bg, lw=0.6, label=lbl)
            # Mark analytic M1 intercept at tau* -> 0 on left edge
            c_int = pa[rk][nk]["models"]["M1_analytic_2p"]["c"]
            ax.axhline(c_int, color=col, lw=0.85, ls=":", alpha=0.55)

    # Annotate converged (48x16) RMS comparison & 0.008% Matsubara quadratic check
    m_ref = pa["rp_0.50"]["2"]["models"]
    r_m1 = m_ref["M1_analytic_2p"]["rms"]
    r_m2 = m_ref["M2_log_2p"]["rms"]
    r_m3 = m_ref["M3_log_lin_3p"]["rms"]
    r_m4 = m_ref["M4_analytic_quad_3p"]["rms"]
    r34_2 = m_ref["log_over_analytic_3p_rms_ratio"]
    r34_3 = pa["rp_0.50"]["3"]["models"]["log_over_analytic_3p_rms_ratio"]
    r34_4 = pa["rp_0.50"]["4"]["models"]["log_over_analytic_3p_rms_ratio"]
    c4_err = k3d["part_a_matsubara_poly_check"]["rel_err_pct"]
    ax.text(
        0.03, 0.04,
        f"Converged $(48\\times 16)$ Fit Audit ($r_+/L=0.50,\\; \\tau^* \\leq 0.004$, 5 pts / 4 oct):\n"
        f"$n_\\tau=2$: M1/M2={r_m1:.2e}/{r_m2:.2e} ({r_m2/r_m1:.1f}$\\times$) | M4 beats M3 by {r34_2:.1f}$\\times$\n"
        f"M4 beats M3 across ALL $n$: $5.1\\times$ ($n\\!=\\!2$), ${r34_3:.1f}\\times$ ($n\\!=\\!3$), ${r34_4:.1f}\\times$ ($n\\!=\\!4$)\n"
        f"Exact $c_n = \\alpha_2 n^2 + \\alpha_1 |n|$ predicts $c_4$ to ${c4_err:.4f}\\%$",
        transform=ax.transAxes, fontsize=7.1, color=fg, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=bg, edgecolor=c_cyan, alpha=0.92, lw=0.8),
    )

    ax.set_title("(b) Converged $(48\\times 16)$ Subleading Defect $\\delta_n(\\tau^*)$ (4 Octaves)", fontweight="bold", pad=8)
    ax.set_xlabel("Dimensionless Temperature $\\tau^* = T_H r_+$  (log scale; fit on 5 pts / 4 octaves)")
    ax.set_ylabel("Subleading $O(T_H^2)$ Coefficient $\\delta_n(\\tau^*)$")
    ax.set_ylim(-550, 20)
    ax.invert_xaxis()
    ax.legend(loc="center right", bbox_to_anchor=(0.985, 0.45), frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92)

    # =========================================================================
    # PANEL (c): Zero-Parameter MAE Theorem b_1^rot(r_+/L) & 52x14 b_2/b_1 -> 2.000
    # =========================================================================
    ax = axes[1, 0]
    rsw = k3d["part_b2_rotational_rp_sweep"]
    x_rp = np.array([r["rp_over_L"] for r in rsw])
    rat21_old = np.array([r["ratio_b2_b1"] for r in rsw])

    # Exact closed-form Theorem 2' curve + fixed-sigma_r 4-octave PDE points from K6
    mae_rows = [r for r in k6["mae_all_13_radii"] if r["b1_MAE"] is not None][::-1]
    x_smooth = np.linspace(0.0, 1.0 / math.sqrt(3.0), 160)
    b_smooth = -24.0 * math.pi * (x_smooth ** 2) / (1.0 + 3.0 * (x_smooth ** 4))
    x_pde = np.array([r["x"] for r in mae_rows if "pde_fixed_sigr" in r])
    b_pde = np.array([r["pde_fixed_sigr"]["b_4pt_log_quad"] for r in mae_rows if "pde_fixed_sigr" in r])

    ax.plot(x_smooth, b_smooth, color=c_cyan, lw=2.3, label="Theorem 2: Exact $-24\\pi x^2/(1+3x^4)$")
    ax.scatter(x_pde, b_pde, color=c_mag, marker="^", s=46, zorder=6, edgecolors=bg, lw=0.7,
               label="Fixed-$\\sigma_r$ 4-Octave PDE ($0.004\\%$–$0.13\\%$, $x\\geq 0.10$)")
    ax.axhline(0.0, color=fg, lw=0.9, ls=":", alpha=0.6)

    ax2 = ax.twinx()
    ax2.plot(x_rp, rat21_old, color=c_silv, lw=1.3, ls=":", marker="o", ms=3.5, alpha=0.75,
             label="Shallow 3-pt quad $b_2/b_1$ ($\\sim 2.014$, bias)")
    b2cl = k6["b2_over_b1_52x14_closure"]
    x_cl = np.array([0.15, 0.30, 0.50])
    r_cl = np.array([b2cl["0.15"]["ratio_b2_b1_4pt"], b2cl["0.30"]["ratio_b2_b1_4pt"], b2cl["0.50"]["ratio_b2_b1_4pt"]])
    ax2.scatter(x_cl, r_cl, color=c_em, marker="D", s=56, zorder=7, edgecolors=bg, lw=0.7,
                label="52×14 4-pt log+quad $b_2/b_1$ ($1.9999$–$2.0005$)")
    ax2.axhline(2.0, color=c_em, lw=1.0, ls="--", alpha=0.70)
    ax2.set_ylabel("Matsubara Ratio $b_2^{\\mathrm{rot}} / b_1^{\\mathrm{rot}}$", color=c_em)
    ax2.tick_params(axis="y", colors=c_em)
    ax2.set_ylim(1.94, 2.04)
    for sp in ax2.spines.values():
        sp.set_color(spine_c)

    ax.set_title("(c) Exact Theorem 2 $b_1^{\\mathrm{rot}}(r_+/L)$ & Exact $b_2/b_1 \\to 2.000$", fontweight="bold", pad=8)
    ax.set_xlabel("AdS$_4$ Horizon Ratio $r_+ / L$")
    ax.set_ylabel("Dimensionless Rotational Slope $b_1^{\\mathrm{rot}} r_+$")
    ax.set_xlim(-0.02, 0.59)
    ax.set_ylim(-20.0, 1.2)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92, fontsize=6.9)

    # =========================================================================
    # PANEL (d): Finite-T_H Continuation & PT-Symmetry-Breaking Exceptional Point
    # =========================================================================
    ax = axes[1, 1]
    rfl = k3d["part_b1_rotational_T_flow_rp0p5"]
    neg_fl = [r for r in rfl if r["lam"] < -1e-4]
    T_fl = [r["T_H"] for r in neg_fl]
    lam_fl = [r["lam"] for r in neg_fl]

    ep_path = KDIR / "k3_pt_exceptional_point_results.json"
    ep = json.loads(ep_path.read_text())
    # Pre-EP real branches (T <= 0.01775) & Post-EP complex conjugate pair (T >= 0.0178)
    T_pre1, L_pre1 = list(T_fl), list(lam_fl)
    T_pre2, L_pre2 = [], []
    T_post, L_post_re, L_post_im = [], [], []
    for row in ep["scan"]:
        th = row["T_H"]
        ne = row["neg_eigs"]
        if len(ne) == 1:
            if th not in T_pre1:
                T_pre1.append(th); L_pre1.append(ne[0][0])
        elif len(ne) >= 2:
            if abs(ne[0][1]) < 1e-4:
                # Two distinct real negative branches (sorted ascending: ne[0] is lower branch2, ne[1] is upper branch1)
                T_pre2.append(th); L_pre2.append(ne[0][0])
                if th not in T_pre1:
                    T_pre1.append(th); L_pre1.append(ne[1][0])
            else:
                T_post.append(th); L_post_re.append(ne[0][0]); L_post_im.append(abs(ne[0][1]))

    # Sort branch 1 by T_H
    ord1 = np.argsort(T_pre1)
    T_pre1 = np.array(T_pre1)[ord1]; L_pre1 = np.array(L_pre1)[ord1]
    T_pre2 = np.array(T_pre2); L_pre2 = np.array(L_pre2)
    T_post = np.array(T_post); L_post_re = np.array(L_post_re); L_post_im = np.array(L_post_im)

    ax.plot(T_pre1, L_pre1, "-o", color=c_cyan, lw=2.1, ms=4.2, label="Branch 1: $U(1)_\\phi$ rot. mode $\\lambda_1^{\\mathrm{rot}}$ (real)")
    ax.plot(T_pre2, L_pre2, "-s", color=c_vio, lw=2.0, ms=4.4, label="Branch 2: colliding TT $V_{3+}$ mode (real)")
    ax.plot(T_post, L_post_re, "--D", color=c_mag, lw=2.0, ms=4.2, label="Post-EP $\\mathrm{Re}(\\lambda_\\pm)$ (PT-broken pair)")
    ax.axvline(0.017798, color=c_red, lw=1.2, ls=":", alpha=0.85)
    ax.scatter([0.017798], [-3.257], color=c_red, marker="*", s=140, zorder=8, edgecolors=bg, lw=0.7,
               label="Exceptional Point $T_{\\mathrm{EP}} \\approx 0.01780$")
    ax.axhline(0.0, color=fg, lw=0.8, ls="-", alpha=0.5)

    ax_r = ax.twinx()
    ax_r.plot(T_post, L_post_im, "-^", color=c_em, lw=2.0, ms=5.0, label="$|\\mathrm{Im}(\\lambda_\\pm)| \\propto \\sqrt{T_H - T_{\\mathrm{EP}}}$ (right)")
    ax_r.set_ylabel("Imaginary Split $|\\mathrm{Im}(\\lambda_\\pm)| L^2$", color=c_em)
    ax_r.set_ylim(-0.1, 2.75)
    ax_r.tick_params(axis="y", colors=c_em)
    for sp in ax_r.spines.values():
        sp.set_color(spine_c)

    ax.set_title("(d) Finite-$T_H$ Continuation & $\\mathcal{PT}$-Breaking Exceptional Point ($n_\\tau=1$)", fontweight="bold", pad=8)
    ax.set_xlabel("Hawking Temperature $T_H L$   ($r_+/L = 0.50$)")
    ax.set_ylabel("Real Part $\\mathrm{Re}(\\lambda) L^2$")
    ax.set_xlim(0.0, 0.0208)
    ax.set_ylim(-5.35, 0.35)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor=bg, edgecolor=spine_c, framealpha=0.92, fontsize=7.2)

    FIG_DIR.mkdir(exist_ok=True); PAPER_DIR.mkdir(exist_ok=True)
    out_path = FIG_DIR / out_name
    fig.savefig(out_path, dpi=220, facecolor=bg)
    plt.close(fig)
    print(f"Saved -> {out_path}")
    if not dark:
        shutil.copy2(out_path, PAPER_DIR / out_name)
        print(f"Copied -> {PAPER_DIR / out_name}")


if __name__ == "__main__":
    render_fig2(dark=True)
    render_fig2(dark=False)
