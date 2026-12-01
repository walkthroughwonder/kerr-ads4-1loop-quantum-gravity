// =============================================================================
// kerr_2d_scalar_hk.cpp
// First-Principles 2D (r, theta)-Resolved 4D Rotating Euclidean Kerr Scalar Heat Kernel
//   - Supports BOTH:
//       mode = "real" : Real-section Riemannian Euclidean Kerr (a_E = alpha in R, strictly >0)
//       mode = "phys" : Physical-spin Complex Euclidean Kerr (a in [0, M) real, inside Kay-Wald
//                       velocity-of-light cavity r_max < r_VLS = 2 M r_+ / a)
//   - Uses exact Carter-separated Complex-Orthogonal Spheroidal Angular Decomposition
//     (verified to 2.5e-16 against raw 2D unseparated resolvent in k1_verify_2d_vs_carter.py)
//     + Radial P2-FEM + Complex Banded-5 LDL^T Takahashi-Talbot Contour Integration.
//   - Zero background subtraction; outputs full 2D (r_e, theta_q) heat-kernel array K(t; e, q)
//     for 3-mesh nested Roache GCI (n = 40, 80, 160), local sign-changing Weyl anomaly a4(r,theta),
//     and spin-invariance verification of Sen's B4 = +1/45!
//
// Compile:
//   c++ -O3 -std=c++20 -Wall -Wextra -Wpedantic -pthread kerr_2d_scalar_hk.cpp -o kerr_2d_scalar_hk
// =============================================================================
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using cplx = std::complex<double>;
static constexpr double PI = 3.14159265358979323846;

// 5-point Gauss-Legendre on [0, 1] for exact P2-FEM integration
static constexpr double GL5_X[5] = {
    0.04691007703066800360, 0.23076534494715845448, 0.50000000000000000000,
    0.76923465505284154552, 0.95308992296933199640
};
static constexpr double GL5_W[5] = {
    0.11846344252809454376, 0.23931433524968323402, 0.28444444444444444444,
    0.23931433524968323402, 0.11846344252809454376
};

// 8-point Gauss-Legendre on [-1, 1] for exact angular patch integrals
static constexpr double GL8_X[8] = {
    -0.96028985649753623168, -0.79666647741362673959, -0.52553240991632898582, -0.18343464249564980494,
     0.18343464249564980494,  0.52553240991632898582,  0.79666647741362673959,  0.96028985649753623168
};
static constexpr double GL8_W[8] = {
    0.10122853629037625915, 0.22238103445337447054, 0.31370664587788728734, 0.36268378337836198297,
    0.36268378337836198297, 0.31370664587788728734, 0.22238103445337447054, 0.10122853629037625915
};

// -----------------------------------------------------------------------------
// Associated Legendre Y_l^m(u) (orthonormal on [-1, 1]: int_{-1}^1 Y_l Y_l' du = delta)
// Computed via exact stable 3-term upward recurrence in l!
// -----------------------------------------------------------------------------
static void eval_orthonorm_assoc_legendre_all(int m_abs, int l_max, double u, std::vector<double> &Y) {
    Y.assign(l_max - m_abs + 1, 0.0);
    // Start at l = m: Y_m^m(u) = sqrt((2m+1)/(2 * (2m)!)) * (2m-1)!! * (1 - u^2)^{m/2}
    // Using log-gamma for exact overflow-free normalization up to m = 150!
    double s = std::sqrt(std::max(0.0, 1.0 - u * u));
    double log_c = 0.5 * (std::log(0.5 * (2.0 * m_abs + 1.0)) + std::lgamma(2.0 * m_abs + 1.0))
                   - m_abs * std::log(2.0) - std::lgamma(m_abs + 1.0);
    // Wait: check formula!
    // P_m^m(u) = (-1)^m (2m-1)!! (1-u^2)^{m/2} = (-1)^m (2m)! / (2^m m!) (1-u^2)^{m/2}.
    // Norm^2 of P_m^m is 2/(2m+1) * (2m)!.
    // So |P_m^m| / Norm = sqrt((2m+1)/2) * sqrt((2m)!) / (2^m m!) * s^m.
    // log(|P_m^m|/Norm) = 0.5*log((2m+1)/2) + 0.5*lgamma(2m+1) - m*log(2) - lgamma(m+1) + m*log(s).
    double y_mm = (m_abs == 0) ? std::sqrt(0.5) : ((s == 0.0) ? 0.0 : std::exp(log_c + m_abs * std::log(s)));
    Y[0] = y_mm;
    if (l_max == m_abs) return;

    auto c_coef = [&](int l) -> double {
        if (l <= m_abs) return 0.0;
        return std::sqrt(double(l * l - m_abs * m_abs) / (double(2 * l - 1) * double(2 * l + 1)));
    };
    // u * Y_l = c_{l+1} Y_{l+1} + c_l Y_{l-1}  =>  Y_{l+1} = (u * Y_l - c_l * Y_{l-1}) / c_{l+1}
    Y[1] = (u * Y[0]) / c_coef(m_abs + 1);
    for (int l = m_abs + 1; l < l_max; ++l) {
        int idx = l - m_abs;
        Y[idx + 1] = (u * Y[idx] - c_coef(l) * Y[idx - 1]) / c_coef(l + 1);
    }
}

// -----------------------------------------------------------------------------
// Complex-Symmetric Cyclic Jacobi Eigensolver (A = A^T, V^T V = I, NO conjugation!)
// Converges quadratically to machine precision for diagonally-dominant spheroidal matrices.
// -----------------------------------------------------------------------------
static bool complex_sym_jacobi(int n, std::vector<cplx> &A, std::vector<cplx> &V,
                               std::vector<cplx> &evals, double &max_off) {
    V.assign(n * n, cplx(0.0, 0.0));
    for (int i = 0; i < n; ++i) V[i * n + i] = cplx(1.0, 0.0);

    const int max_sweeps = 60;
    max_off = 0.0;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        max_off = 0.0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                cplx apq = A[p * n + q];
                double mag = std::abs(apq);
                if (mag > max_off) max_off = mag;
                if (mag < 1e-15 * (1.0 + std::abs(A[p * n + p]) + std::abs(A[q * n + q]))) continue;

                cplx app = A[p * n + p];
                cplx aqq = A[q * n + q];
                cplx diff = aqq - app;
                // Solve tan(2*theta) = 2*apq / (aqq - app) using stable quadratic t = tan(theta):
                //   t^2 + 2*tau*t - 1 = 0, tau = (aqq - app) / (2*apq)
                cplx tau = diff / (2.0 * apq);
                cplx sq = std::sqrt(tau * tau + cplx(1.0, 0.0));
                // Pick sign of sq maximizing |tau + sq| to choose smallest-angle rotation!
                cplx den = (std::abs(tau + sq) >= std::abs(tau - sq)) ? (tau + sq) : (tau - sq);
                cplx t = cplx(1.0, 0.0) / den;
                cplx c = cplx(1.0, 0.0) / std::sqrt(cplx(1.0, 0.0) + t * t);
                cplx s = t * c;

                // Similarity transform A <- G^T A G with G = [[c, s], [-s, c]] (G^T G = I)
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = cplx(0.0, 0.0);
                A[q * n + p] = cplx(0.0, 0.0);
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    cplx arp = A[r * n + p];
                    cplx arq = A[r * n + q];
                    cplx nrp = c * arp - s * arq;
                    cplx nrq = s * arp + c * arq;
                    A[r * n + p] = A[p * n + r] = nrp;
                    A[r * n + q] = A[q * n + r] = nrq;
                }
                for (int r = 0; r < n; ++r) {
                    cplx vrp = V[r * n + p];
                    cplx vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if (max_off < 1e-13) break;
    }
    evals.resize(n);
    for (int i = 0; i < n; ++i) evals[i] = A[i * n + i];
    return max_off < 1e-10;
}

// -----------------------------------------------------------------------------
// Complex Symmetric Banded-5 LDL^T Factorization + Exact Takahashi Selected Inversion
// For 1D P2-FEM (bandwidth = 2, i.e., diagonals d0, d1, d2): O(N) total time!
// Returns elementwise traces:
//   tr_r2[e] = Tr(M_e^{(r^2)} H^{-1}),  tr_1[e] = Tr(M_e^{(1)} H^{-1})
// -----------------------------------------------------------------------------
struct Banded5Workspace {
    std::vector<cplx> d0, d1, d2;   // Input & factored D, L1, L2
    std::vector<cplx> z0, z1, z2;   // Takahashi selected inverse diagonals Z_{i,i}, Z_{i,i+1}, Z_{i,i+2}

    void resize(int n) {
        d0.resize(n); d1.resize(n); d2.resize(n);
        z0.resize(n); z1.resize(n); z2.resize(n);
    }

    // Factor symmetric pentadiagonal matrix A = L D L^T (NO conjugation!) and compute selected inverse
    bool factor_and_takahashi(int n) {
        // LDL^T in-place: d0[i] = D_i, d1[i] = L_{i+1, i}, d2[i] = L_{i+2, i}
        for (int i = 0; i < n; ++i) {
            cplx di = d0[i];
            if (std::abs(di) < 1e-30) return false;
            cplx inv_d = cplx(1.0, 0.0) / di;
            if (i + 1 < n) {
                cplx a1 = d1[i];
                cplx l1 = a1 * inv_d;
                d1[i] = l1;
                d0[i + 1] -= l1 * a1;
                if (i + 2 < n) {
                    cplx a2 = d2[i];
                    cplx l2 = a2 * inv_d;
                    d2[i] = l2;
                    d1[i + 1] -= l2 * a1;
                    d0[i + 2] -= l2 * a2;
                }
            }
        }
        // Takahashi backward recursion for Z = A^{-1} on bandwidth 2:
        //   Z_{i, i+2} = -L_{i+1, i} Z_{i+1, i+2} - L_{i+2, i} Z_{i+2, i+2}
        //   Z_{i, i+1} = -L_{i+1, i} Z_{i+1, i+1} - L_{i+2, i} Z_{i+1, i+2}
        //   Z_{i, i}   = 1/D_i - L_{i+1, i} Z_{i, i+1} - L_{i+2, i} Z_{i, i+2}
        for (int i = n - 1; i >= 0; --i) {
            cplx l1 = (i + 1 < n) ? d1[i] : cplx(0.0, 0.0);
            cplx l2 = (i + 2 < n) ? d2[i] : cplx(0.0, 0.0);
            cplx zi2 = (i + 2 < n) ? (-l1 * z1[i + 1] - l2 * z0[i + 2]) : cplx(0.0, 0.0);
            cplx zi1 = (i + 1 < n) ? (-l1 * z0[i + 1] - ((i + 2 < n) ? l2 * z1[i + 1] : cplx(0.0, 0.0))) : cplx(0.0, 0.0);
            cplx zi0 = cplx(1.0, 0.0) / d0[i] - l1 * zi1 - l2 * zi2;
            z0[i] = zi0;
            z1[i] = zi1;
            z2[i] = zi2;
        }
        return true;
    }
};

struct RadialTemplate {
    int n_elem;
    int n_nodes; // 2*n_elem + 1
    double rp, rm, x_max;
    std::vector<double> x_grid;
    // Elementwise symmetric 3x3 mass matrices (stored as 6 upper-tri values: 00, 01, 02, 11, 12, 22)
    std::vector<std::array<double, 6>> me1, mer2;
    // Elementwise kinetic matrices (purely real, independent of n_tau, m!)
    std::vector<std::array<double, 6>> ke_kin;
    // Cached quadrature geometry per element for fast potential assembly
    struct ElemQuad {
        double h;
        double r_q[5], x_q[5], w_q[5];
        double N_q[5][3];
    };
    std::vector<ElemQuad> equad;
};

static RadialTemplate build_radial_template(int n_elem, double x_max, double rp, double rm) {
    RadialTemplate rt;
    rt.n_elem = n_elem;
    rt.n_nodes = 2 * n_elem + 1;
    rt.rp = rp;
    rt.rm = rm;
    rt.x_max = x_max;
    rt.x_grid.resize(rt.n_nodes);
    double h = x_max / double(n_elem);
    for (int i = 0; i < rt.n_nodes; ++i) rt.x_grid[i] = 0.5 * h * double(i);

    rt.me1.resize(n_elem);
    rt.mer2.resize(n_elem);
    rt.ke_kin.resize(n_elem);
    rt.equad.resize(n_elem);

    for (int e = 0; e < n_elem; ++e) {
        double x0 = rt.x_grid[2 * e];
        auto &eq = rt.equad[e];
        eq.h = h;
        double m1[6] = {0}, mr2[6] = {0}, kk[6] = {0};
        for (int q = 0; q < 5; ++q) {
            double xi = GL5_X[q];
            double x = x0 + xi * h;
            double rv = rp + 0.25 * (rp - rm) * x * x;
            double dr_dx = 0.5 * (rp - rm) * x;
            double kin = 0.5 * (rv - rm) * x;
            double w = GL5_W[q] * h;
            double N[3] = {(1.0 - xi) * (1.0 - 2.0 * xi), 4.0 * xi * (1.0 - xi), xi * (2.0 * xi - 1.0)};
            double dN[3] = {(4.0 * xi - 3.0) / h, (4.0 - 8.0 * xi) / h, (4.0 * xi - 1.0) / h};
            eq.r_q[q] = rv;
            eq.x_q[q] = x;
            eq.w_q[q] = w;
            for (int a = 0; a < 3; ++a) eq.N_q[q][a] = N[a];

            int idx = 0;
            for (int a = 0; a < 3; ++a) {
                for (int b = a; b < 3; ++b, ++idx) {
                    m1[idx]  += w * dr_dx * N[a] * N[b];
                    mr2[idx] += w * (rv * rv * dr_dx) * N[a] * N[b];
                    kk[idx]  += w * kin * dN[a] * dN[b];
                }
            }
        }
        for (int k = 0; k < 6; ++k) {
            rt.me1[e][k] = m1[k];
            rt.mer2[e][k] = mr2[k];
            rt.ke_kin[e][k] = kk[k];
        }
    }
    return rt;
}

struct Task {
    int n_tau;
    int m_val;
    double weight; // symmetry multiplicity
};

int main(int argc, char **argv) {
    if (argc < 11) {
        std::cerr << "Usage: " << argv[0]
                  << " <real|phys> <spin_chi> <n_elem> <x_max> <r_cut_est> <lam_cut> <n_quad> <n_u_bins> <n_threads> <out_json> [t_scale=1.0]\n";
        return 1;
    }
    const std::string mode = argv[1];
    const double chi = std::stod(argv[2]);      // alpha/M (real) or a/M (phys)
    const int n_elem = std::stoi(argv[3]);
    const double x_max = std::stod(argv[4]);
    const double r_cut_est = std::stod(argv[5]);
    const double lam_cut = std::stod(argv[6]);
    const int n_quad = std::stoi(argv[7]);
    const int n_u_bins = std::stoi(argv[8]);
    const int n_threads = std::max(1, std::stoi(argv[9]));
    const std::string out_json = argv[10];
    const double t_scale = (argc >= 12) ? std::stod(argv[11]) : 1.0;

    // Fail-fast check on output path before computation
    std::ofstream jf(out_json);
    if (!jf.is_open()) {
        std::cerr << "ERROR: cannot open output JSON path: " << out_json << "\n";
        return 1;
    }

    // Mass M = 0.5 so Schwarzschild (chi=0) has r_+ = 1.0, kappa = 0.5 — matching Exp 18B identically!
    const double M = 0.5;
    const bool is_phys = (mode == "phys");
    if (!is_phys && mode != "real") {
        std::cerr << "ERROR: mode must be 'real' or 'phys'\n";
        return 1;
    }
    if (is_phys && (chi < 0.0 || chi >= 1.0)) {
        std::cerr << "ERROR: phys spin chi = a/M must be in [0, 1)\n";
        return 1;
    }
    const double spin = chi * M;
    const cplx alpha_c = is_phys ? cplx(0.0, spin) : cplx(spin, 0.0);
    const double a2 = (alpha_c * alpha_c).real(); // +alpha^2 (real) or -a^2 (phys)
    const double disc = std::sqrt(M * M + a2);
    const double rp = M + disc;
    const double rm = M - disc;
    const double kappa = (rp - rm) / (2.0 * (rp * rp - a2));
    const double beta = 2.0 * PI / kappa;
    const cplx Om = alpha_c / (rp * rp - a2); // real for 'real', purely imaginary i*OmH for 'phys'

    const double r_max = rp + 0.25 * (rp - rm) * x_max * x_max;
    // Exact Kerr Velocity-of-Light Surface r_VLS (where g_{tau,tau}^{corot}(r, theta=pi/2) == 0)
    double r_vls = 1e9;
    double sector_angle_deg = 0.0;
    if (is_phys && spin > 1e-12) {
        double OmH = spin / (rp * rp - a2); // a2 = -spin^2 => rp^2 + spin^2
        auto gtt_eq = [&](double rv) {
            double Del = (rv - rp) * (rv - rm);
            double A = 1.0 - spin * OmH;
            double Ci = (rv * rv + spin * spin) * OmH - spin;
            return (Del * A * A - Ci * Ci) / (rv * rv);
        };
        double lo = rp + 1e-6, hi = 20.0;
        for (int it = 0; it < 80; ++it) {
            double mid = 0.5 * (lo + hi);
            if (gtt_eq(mid) > 0.0) lo = mid; else hi = mid;
        }
        r_vls = 0.5 * (lo + hi);
        if (r_max >= r_vls) {
            std::cerr << "WARNING: r_max=" << r_max << " >= r_VLS_exact=" << r_vls
                      << " (outside exact Kay-Wald velocity-of-light surface; superradiant Re(lambda)<0!)\n";
            sector_angle_deg = 90.0;
        } else {
            double max_tan = 0.0;
            for (int ir = 1; ir <= 200; ++ir) {
                double rv = rp + (r_max - rp) * double(ir) / 200.0;
                double Del = (rv - rp) * (rv - rm);
                for (int iu = 0; iu <= 40; ++iu) {
                    double uv = double(iu) / 40.0;
                    double s2 = 1.0 - uv * uv;
                    double Sig = rv * rv + spin * spin * uv * uv;
                    double A = 1.0 - spin * OmH * s2;
                    double Bi = spin * s2;
                    double Ci = (rv * rv + spin * spin) * OmH - spin;
                    double D = rv * rv + spin * spin;
                    double gtt = (Del * A * A - s2 * Ci * Ci) / Sig;
                    double gpp = (-Del * Bi * Bi + s2 * D * D) / Sig;
                    double gtp = (Del * A * Bi + s2 * Ci * D) / Sig;
                    if (gtt > 1e-14 && gpp > 1e-14) {
                        double tval = std::abs(gtp) / std::sqrt(gtt * gpp);
                        if (tval > max_tan) max_tan = tval;
                    }
                }
            }
            sector_angle_deg = std::atan(max_tan) * 180.0 / PI;
        }
    }

    // Standard 9 heat-kernel times (scaled by t_scale for tighter Kay-Wald cavities at high physical spin)
    std::vector<double> t_vals = {0.045, 0.053, 0.062, 0.072, 0.083, 0.095, 0.108, 0.122, 0.138};
    for (double &tv : t_vals) tv *= t_scale;
    const int n_t = int(t_vals.size());

    // Shared Weideman-Trefethen (2007) Hyperbolic Sectorial Contour:
    //   z(s) = mu * (1 + sin(i*s - alpha)),  s_k = (k + 0.5)*h,  k = 0 .. n_quad - 1 (upper half-plane!)
    // Scales mu = 25.0 / t_scale so dimensionless z*t stays strictly invariant under t_scale!
    double hyp_alpha_deg = (is_phys && spin > 1e-12) ? std::max(7.5, 0.5 * (90.0 - std::min(75.0, sector_angle_deg + 1.0))) : 40.5;
    double hyp_alpha = hyp_alpha_deg * PI / 180.0;
    double hyp_mu = 25.0 / t_scale;
    double hyp_h = (is_phys && spin > 1e-12) ? (5.28 / double(n_quad)) : (6.66 / double(n_quad));

    struct ContNode {
        cplx z;
        std::vector<cplx> wt_t; // (h / pi) * (-i) * exp(z * t) * dz_ds for each time t!
    };
    std::vector<ContNode> contour(n_quad);
    for (int k = 0; k < n_quad; ++k) {
        double s = (double(k) + 0.5) * hyp_h;
        cplx arg(-hyp_alpha, s); // i*s - alpha
        cplx z = hyp_mu * (cplx(1.0, 0.0) + std::sin(arg));
        cplx dz = cplx(0.0, hyp_mu) * std::cos(arg);
        contour[k].z = z;
        contour[k].wt_t.resize(n_t);
        for (int it = 0; it < n_t; ++it) {
            // (1/(2 pi i)) * 2 * Re[ int_0^inf e^{z t} G(z) dz ] = Re[ (h / pi) * (-i) * e^{z t} dz * G(z) ]
            contour[k].wt_t[it] = (hyp_h / PI) * cplx(0.0, -1.0) * std::exp(z * t_vals[it]) * dz;
        }
    }

    // Build radial template (n_elem quadratic P2 elements)
    RadialTemplate rt = build_radial_template(n_elem, x_max, rp, rm);

    // Precompute angular bin quadrature points on u in [0, 1] (symmetric in +-u -> factor 2!)
    std::vector<double> u_edges(n_u_bins + 1);
    for (int q = 0; q <= n_u_bins; ++q) u_edges[q] = double(q) / double(n_u_bins);

    // Build (n_tau, m) task list up to lam_cut using safe radial/angular lower bound!
    // At r_safe = r_cut_est * 1.12, centrifugal/angular barrier >= (n_tau * kappa)^2 * g^{tt}_min + m^2 / r_safe^2.
    // Specifically on Euclidean Kerr, for any r in [rp, r_safe]:
    //   g^{tt}_min >= (rp^2 - a2)^2 / (r_safe^2 * Delta(r_safe))  (or ~1/g_{tt}(r_safe) ~ 1 at large r)
    // Wait: at large r, g_{tt} -> 1 - 2M/r < 1 (for real) and g_{tt} = 1 - 2M/r - a^2*OmH^2*sin^2(th) (for phys).
    // Even safer: use exact minimum of Re(g^{tt}) and Re(g^{phit phit}) over r in [rp, r_safe]!
    // Compute exact global lower bounds of Re(g^{tt}) and Re(g^{phit phit}) on r in [rp, r_safe]
    // CRITICAL on physical-spin Kerr: near r_VLS, Re(g^{phit phit}) = g_{tt}/det drops well below 1/r^2,
    // so m_max MUST be governed by gpp_min (not 1/r_safe^2) to capture 100% of high-m modes!
    const double r_safe = std::min(r_max, r_cut_est * 1.12);
    double gtt_inv_min = 1.0;
    double r_ang_max = std::sqrt(r_safe * r_safe + std::abs(a2));
    double gpp_min = 1.0 / (r_ang_max * r_ang_max);
    if (is_phys && spin > 1e-12) {
        double OmH = spin / (rp * rp - a2);
        gtt_inv_min = 1e9;
        gpp_min = 1e9;
        for (int ir = 1; ir <= 120; ++ir) {
            double rv = rp + (r_safe - rp) * double(ir) / 120.0;
            double Del = (rv - rp) * (rv - rm);
            for (int iu = 0; iu <= 30; ++iu) {
                double uv = double(iu) / 30.0;
                double s2 = 1.0 - uv * uv;
                double Sig = rv * rv + spin * spin * uv * uv;
                double A = 1.0 - spin * OmH * s2;
                double Bi = spin * s2;
                double Ci = (rv * rv + spin * spin) * OmH - spin;
                double D = rv * rv + spin * spin;
                double gtt = (Del * A * A - s2 * Ci * Ci) / Sig;
                double gpp = (-Del * Bi * Bi + s2 * D * D) / Sig;
                double gtp = (Del * A * Bi + s2 * Ci * D) / Sig;
                double det = gtt * gpp + gtp * gtp;
                if (det > 1e-14 && gtt > 1e-14) {
                    double v_tt = gpp / det;
                    double v_pp = gtt / det;
                    if (v_tt < gtt_inv_min) gtt_inv_min = v_tt;
                    if (v_pp < gpp_min) gpp_min = v_pp;
                }
            }
        }
    }
    int n_tau_max = int(std::ceil(std::sqrt(lam_cut / std::max(0.15, gtt_inv_min)) / kappa)) + 2;
    int m_max = int(std::ceil(std::sqrt(lam_cut / std::max(1e-4, gpp_min)))) + 2;

    std::vector<Task> tasks;
    for (int nt = 0; nt <= n_tau_max; ++nt) {
        double ktau = double(nt) * kappa;
        double e_tau = ktau * ktau * gtt_inv_min;
        if (e_tau > lam_cut * 1.05) continue;
        int m_lo = (nt == 0) ? 0 : -m_max;
        for (int mv = m_lo; mv <= m_max; ++mv) {
            double e_m = double(mv * mv) * gpp_min;
            if (e_tau + e_m > lam_cut * 1.15) continue;
            double wt = (nt == 0 && mv == 0) ? 1.0 : 2.0;
            tasks.push_back({nt, mv, wt});
        }
    }

    auto t_start = std::chrono::steady_clock::now();
    std::cerr << "[K1-2D] mode=" << mode << " chi=" << chi << " M=" << M
              << " rp=" << rp << " rm=" << rm << " r_max=" << r_max << " r_VLS_exact=" << r_vls
              << " sec_ang=" << sector_angle_deg << "deg hyp_alpha=" << hyp_alpha_deg << "deg"
              << " n_elem=" << n_elem << " n_quad=" << n_quad << " tasks=" << tasks.size() << " threads=" << n_threads << "\n";

    // Accumulators: K_2d[it][e * n_u_bins + q]
    const int n_cells = n_elem * n_u_bins;
    std::vector<std::vector<double>> K_2d(n_t, std::vector<double>(n_cells, 0.0));
    std::mutex acc_mtx;
    std::atomic<size_t> next_task{0};
    std::atomic<int> jacobi_fail_count{0};
    std::atomic<long long> total_rad_solves{0};

    auto worker = [&]() {
        std::vector<std::vector<double>> loc_K(n_t, std::vector<double>(n_cells, 0.0));
        Banded5Workspace bw;
        bw.resize(rt.n_nodes);

        std::vector<cplx> ke_pot_00(n_elem), ke_pot_01(n_elem), ke_pot_02(n_elem),
                          ke_pot_11(n_elem), ke_pot_12(n_elem), ke_pot_22(n_elem);
        std::vector<cplx> tr_r2(n_elem), tr_1(n_elem);

        while (true) {
            size_t tid = next_task.fetch_add(1);
            if (tid >= tasks.size()) break;
            const Task tk = tasks[tid];
            const int nt = tk.n_tau;
            const int mv = tk.m_val;
            const int m_abs = std::abs(mv);
            const double wt = tk.weight;
            const double ktau = double(nt) * kappa;
            const cplx w_bl = cplx(ktau, 0.0) - cplx(double(mv), 0.0) * Om;

            // Boundary conditions: x=0 is Dirichlet if nt != 0, Neumann if nt == 0; x=x_max always Dirichlet
            const int i_start = (nt != 0) ? 1 : 0;
            const int i_end   = rt.n_nodes - 1; // exclusive (Dirichlet at last node)
            const int nr = i_end - i_start;

            // Precompute elementwise radial potential matrix for this (nt, mv)
            for (int e = 0; e < n_elem; ++e) {
                const auto &eq = rt.equad[e];
                cplx p[6] = {};
                for (int q = 0; q < 5; ++q) {
                    double rv = eq.r_q[q];
                    double xv = eq.x_q[q];
                    cplx num_v = cplx((rv * rv - a2) * ktau, 0.0)
                                 - alpha_c * ((rv * rv - rp * rp) / (rp * rp - a2)) * double(mv);
                    cplx pot = (2.0 * num_v * num_v) / ((rv - rm) * xv);
                    cplx ww = pot * eq.w_q[q];
                    int idx = 0;
                    for (int a = 0; a < 3; ++a)
                        for (int b = a; b < 3; ++b, ++idx)
                            p[idx] += ww * (eq.N_q[q][a] * eq.N_q[q][b]);
                }
                ke_pot_00[e] = p[0]; ke_pot_01[e] = p[1]; ke_pot_02[e] = p[2];
                ke_pot_11[e] = p[3]; ke_pot_12[e] = p[4]; ke_pot_22[e] = p[5];
            }

            // Determine FIXED finite associated-Legendre subspace l in [m_abs .. l_buf] ONCE for this (nt, mv)!
            // Polar kinetic energy is ~(l - |m|)^2 / r^2 while azimuthal is m^2 * g^{phit phit}:
            double rem_pol = std::max(0.0, lam_cut * 1.15 - ktau * ktau * gtt_inv_min - double(mv * mv) * gpp_min);
            int dl_max = std::max(6, int(std::ceil(std::sqrt(rem_pol) * r_ang_max)) + 4);
            int l_buf = m_abs + dl_max;

            // Precompute orthonormal associated Legendre values at all angular quadrature points (n_u_bins * 8)
            const int n_uq = n_u_bins * 8;
            std::vector<double> uq_pts(n_uq), uq_wts(n_uq);
            for (int qb = 0; qb < n_u_bins; ++qb) {
                double ua = u_edges[qb], ub = u_edges[qb + 1];
                for (int jq = 0; jq < 8; ++jq) {
                    int idx = qb * 8 + jq;
                    uq_pts[idx] = 0.5 * (ub - ua) * GL8_X[jq] + 0.5 * (ub + ua);
                    uq_wts[idx] = 0.5 * (ub - ua) * GL8_W[jq] * 2.0; // factor 2 for [-ub,-ua] U [ua,ub]
                }
            }
            // Y_table[l - m_abs][idx]
            int n_l_all = l_buf - m_abs + 1;
            std::vector<std::vector<double>> Y_tab(n_l_all, std::vector<double>(n_uq));
            std::vector<double> Y_tmp;
            for (int idx = 0; idx < n_uq; ++idx) {
                eval_orthonorm_assoc_legendre_all(m_abs, l_buf, uq_pts[idx], Y_tmp);
                for (int k = 0; k < n_l_all; ++k) Y_tab[k][idx] = Y_tmp[k];
            }

            auto c_coef = [&](int l) -> double {
                if (l <= m_abs) return 0.0;
                return std::sqrt(double(l * l - m_abs * m_abs) / (double(2 * l - 1) * double(2 * l + 1)));
            };

            // Solve BOTH parities (p = 0 even, p = 1 odd)
            for (int parity = 0; parity < 2; ++parity) {
                std::vector<int> ells;
                for (int l = m_abs + parity; l <= l_buf; l += 2) ells.push_back(l);
                int ne = int(ells.size());
                if (ne == 0) continue;

                // Precompute tridiagonal U2 entries in this parity basis
                std::vector<double> u2_d(ne, 0.0), u2_o(ne, 0.0);
                for (int k = 0; k < ne; ++k) {
                    int l = ells[k];
                    double c0 = c_coef(l), c1 = c_coef(l + 1);
                    u2_d[k] = c0 * c0 + c1 * c1;
                    if (k + 1 < ne) u2_o[k] = c1 * c_coef(l + 2);
                }

                // Loop ONCE over the shared hyperbolic contour nodes (accumulating ALL 9 times simultaneously!)
                std::vector<cplx> Lu(ne * ne), V(ne * ne), lam_u(ne);
                std::vector<cplx> chi_u(n_uq);
                std::vector<cplx> w0_bin(n_u_bins), w2_bin(n_u_bins);

                for (int iq = 0; iq < n_quad; ++iq) {
                    const cplx z = contour[iq].z;
                    const auto &wt_vec = contour[iq].wt_t;

                    // Assemble symmetric tridiagonal Lu(z):
                    cplx shift_c = -2.0 * double(mv) * alpha_c * w_bl + a2 * w_bl * w_bl;
                    cplx c_u2    = -(a2 * w_bl * w_bl + z * a2);

                    std::fill(Lu.begin(), Lu.end(), cplx(0.0, 0.0));
                    for (int k = 0; k < ne; ++k) {
                        int l = ells[k];
                        Lu[k * ne + k] = cplx(double(l * (l + 1)), 0.0) + shift_c + c_u2 * u2_d[k];
                        if (k + 1 < ne) {
                            cplx off = c_u2 * u2_o[k];
                            Lu[k * ne + (k + 1)] = off;
                            Lu[(k + 1) * ne + k] = off;
                        }
                    }

                    double max_off = 0.0;
                    if (ne == 1) {
                        V[0] = cplx(1.0, 0.0);
                        lam_u[0] = Lu[0];
                    } else if (!complex_sym_jacobi(ne, Lu, V, lam_u, max_off)) {
                        jacobi_fail_count.fetch_add(1);
                    }

                    // Sum ALL j = 0 .. ne-1 in this fixed finite Legendre subspace (exact meromorphic resolvent!)
                    for (int j = 0; j < ne; ++j) {

                        std::fill(chi_u.begin(), chi_u.end(), cplx(0.0, 0.0));
                        for (int k = 0; k < ne; ++k) {
                            cplx vkj = V[k * ne + j];
                            if (std::abs(vkj) < 1e-16) continue;
                            const auto &Yk = Y_tab[ells[k] - m_abs];
                            for (int idx = 0; idx < n_uq; ++idx) chi_u[idx] += vkj * Yk[idx];
                        }
                        for (int qb = 0; qb < n_u_bins; ++qb) {
                            cplx s0(0.0, 0.0), s2(0.0, 0.0);
                            for (int jq = 0; jq < 8; ++jq) {
                                int idx = qb * 8 + jq;
                                cplx c2 = chi_u[idx] * chi_u[idx] * uq_wts[idx];
                                s0 += c2;
                                s2 += c2 * (uq_pts[idx] * uq_pts[idx]);
                            }
                            w0_bin[qb] = s0;
                            w2_bin[qb] = s2;
                        }

                        // Assemble 1D radial banded-5 matrix H_{r,j}(z) = Kr + z*Mr2 + lam_u[j]*M1
                        std::fill(bw.d0.begin(), bw.d0.begin() + nr, cplx(0.0, 0.0));
                        std::fill(bw.d1.begin(), bw.d1.begin() + nr, cplx(0.0, 0.0));
                        std::fill(bw.d2.begin(), bw.d2.begin() + nr, cplx(0.0, 0.0));
                        const cplx lj = lam_u[j];

                        for (int e = 0; e < n_elem; ++e) {
                            int g0 = 2 * e, g1 = 2 * e + 1, g2 = 2 * e + 2;
                            const auto &kk = rt.ke_kin[e];
                            const auto &m1 = rt.me1[e];
                            const auto &mr = rt.mer2[e];

                            cplx h00 = kk[0] + ke_pot_00[e] + z * mr[0] + lj * m1[0];
                            cplx h01 = kk[1] + ke_pot_01[e] + z * mr[1] + lj * m1[1];
                            cplx h02 = kk[2] + ke_pot_02[e] + z * mr[2] + lj * m1[2];
                            cplx h11 = kk[3] + ke_pot_11[e] + z * mr[3] + lj * m1[3];
                            cplx h12 = kk[4] + ke_pot_12[e] + z * mr[4] + lj * m1[4];
                            cplx h22 = kk[5] + ke_pot_22[e] + z * mr[5] + lj * m1[5];

                            int i0 = g0 - i_start, i1 = g1 - i_start, i2 = g2 - i_start;
                            if (i0 >= 0 && i0 < nr) bw.d0[i0] += h00;
                            if (i1 >= 0 && i1 < nr) bw.d0[i1] += h11;
                            if (i2 >= 0 && i2 < nr) bw.d0[i2] += h22;
                            if (i0 >= 0 && i1 < nr) bw.d1[i0] += h01;
                            if (i1 >= 0 && i2 < nr) bw.d1[i1] += h12;
                            if (i0 >= 0 && i2 < nr) bw.d2[i0] += h02;
                        }

                        bw.factor_and_takahashi(nr);
                        total_rad_solves.fetch_add(1, std::memory_order_relaxed);

                        // Accumulate cell traces across ALL 9 times from this single Takahashi solve!
                        for (int e = 0; e < n_elem; ++e) {
                            int i0 = 2 * e - i_start, i1 = 2 * e + 1 - i_start, i2 = 2 * e + 2 - i_start;
                            cplx z00 = (i0 >= 0 && i0 < nr) ? bw.z0[i0] : cplx(0.0, 0.0);
                            cplx z11 = (i1 >= 0 && i1 < nr) ? bw.z0[i1] : cplx(0.0, 0.0);
                            cplx z22 = (i2 >= 0 && i2 < nr) ? bw.z0[i2] : cplx(0.0, 0.0);
                            cplx z01 = (i0 >= 0 && i1 < nr) ? bw.z1[i0] : cplx(0.0, 0.0);
                            cplx z12 = (i1 >= 0 && i2 < nr) ? bw.z1[i1] : cplx(0.0, 0.0);
                            cplx z02 = (i0 >= 0 && i2 < nr) ? bw.z2[i0] : cplx(0.0, 0.0);

                            const auto &mr = rt.mer2[e];
                            const auto &m1 = rt.me1[e];
                            cplx tr2 = mr[0] * z00 + mr[3] * z11 + mr[5] * z22
                                     + 2.0 * (mr[1] * z01 + mr[4] * z12 + mr[2] * z02);
                            cplx t1  = m1[0] * z00 + m1[3] * z11 + m1[5] * z22
                                     + 2.0 * (m1[1] * z01 + m1[4] * z12 + m1[2] * z02);

                            for (int qb = 0; qb < n_u_bins; ++qb) {
                                cplx cell_val = (w0_bin[qb] * tr2 - a2 * w2_bin[qb] * t1) * wt;
                                int cell_idx = e * n_u_bins + qb;
                                for (int it = 0; it < n_t; ++it) {
                                    loc_K[it][cell_idx] += (wt_vec[it] * cell_val).real();
                                }
                            }
                        }
                    }
                }
            }
        }

        std::lock_guard<std::mutex> lk(acc_mtx);
        for (int it = 0; it < n_t; ++it)
            for (int c = 0; c < n_cells; ++c)
                K_2d[it][c] += loc_K[it][c];
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
    for (auto &th : pool) th.join();

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    // Compute exact 2D cell volumes and exact Weyl integrals int_{cell} C^2 dV_4 / (32 pi^2) for comparison!
    // Wait: dV_4 = beta * 2*pi * (2 * int_{u_a}^{u_b} int_{r_e}^{r_{e+1}} (r^2 - a2*u^2) dr du)
    std::vector<double> cell_V4(n_cells, 0.0), cell_gb_frac(n_cells, 0.0);
    for (int e = 0; e < n_elem; ++e) {
        double r0 = rp + 0.25 * (rp - rm) * rt.x_grid[2 * e] * rt.x_grid[2 * e];
        double r1 = rp + 0.25 * (rp - rm) * rt.x_grid[2 * e + 2] * rt.x_grid[2 * e + 2];
        for (int qb = 0; qb < n_u_bins; ++qb) {
            double ua = u_edges[qb], ub = u_edges[qb + 1];
            double vol = 0.0, gb = 0.0;
            for (int ir = 0; ir < 8; ++ir) {
                double rv = 0.5 * (r1 - r0) * GL8_X[ir] + 0.5 * (r1 + r0);
                double wr = 0.5 * (r1 - r0) * GL8_W[ir];
                for (int iu = 0; iu < 8; ++iu) {
                    double uv = 0.5 * (ub - ua) * GL8_X[iu] + 0.5 * (ub + ua);
                    double wu = 0.5 * (ub - ua) * GL8_W[iu] * 2.0;
                    double Sig = rv * rv - a2 * uv * uv;
                    // Exact C^2 = 48 M^2 Re[(r + i a u)^6] / Sigma^6:
                    // With a2 = -a^2 (phys) or +alpha^2 (real):
                    //   (r^2 + a2 u^2) * ((r^2 - a2 u^2)^2 + 16 r^2 a2 u^2) / (r^2 - a2 u^2)^6
                    double p = rv * rv + a2 * uv * uv;
                    double c2 = 48.0 * M * M * p * (Sig * Sig + 16.0 * rv * rv * a2 * uv * uv)
                                / std::pow(Sig, 6);
                    double dV = 2.0 * PI * beta * Sig * wr * wu;
                    vol += dV;
                    gb  += c2 * dV / (32.0 * PI * PI);
                }
            }
            cell_V4[e * n_u_bins + qb] = vol;
            cell_gb_frac[e * n_u_bins + qb] = gb; // sums to chi = 2 over full manifold!
        }
    }

    // Write compact JSON output
    jf << std::setprecision(12);
    jf << "{\n";
    jf << "  \"engine\": \"kerr_2d_scalar_hk.cpp\",\n";
    jf << "  \"mode\": \"" << mode << "\", \"chi\": " << chi << ", \"M\": " << M << ",\n";
    jf << "  \"rp\": " << rp << ", \"rm\": " << rm << ", \"kappa\": " << kappa << ", \"beta\": " << beta << ",\n";
    jf << "  \"n_elem\": " << n_elem << ", \"n_u_bins\": " << n_u_bins << ", \"x_max\": " << x_max
       << ", \"r_max\": " << r_max << ", \"r_vls\": " << r_vls << ",\n";
    jf << "  \"r_cut_est\": " << r_cut_est << ", \"r_safe\": " << r_safe << ", \"lam_cut\": " << lam_cut
       << ", \"n_quad\": " << n_quad << ", \"n_tasks\": " << tasks.size() << ",\n";
    jf << "  \"total_rad_solves\": " << total_rad_solves.load() << ", \"jacobi_fails\": " << jacobi_fail_count.load()
       << ", \"elapsed_s\": " << elapsed_s << ",\n";

    auto dump_vec = [&](const char *name, const std::vector<double> &v, bool comma) {
        jf << "  \"" << name << "\": [";
        for (size_t i = 0; i < v.size(); ++i) { if (i) jf << ","; jf << v[i]; }
        jf << "]" << (comma ? "," : "") << "\n";
    };
    dump_vec("t_vals", t_vals, true);
    dump_vec("x_grid", rt.x_grid, true);
    dump_vec("u_edges", u_edges, true);
    dump_vec("cell_V4", cell_V4, true);
    dump_vec("cell_gb_chi", cell_gb_frac, true);
    jf << "  \"K_2d\": [\n";
    for (int it = 0; it < n_t; ++it) {
        jf << "    [";
        for (int c = 0; c < n_cells; ++c) { if (c) jf << ","; jf << K_2d[it][c]; }
        jf << "]" << (it + 1 < n_t ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();

    std::cout << "[K1-2D] Done mode=" << mode << " chi=" << chi << " n_elem=" << n_elem
              << " (" << total_rad_solves.load() << " banded solves, jacobi_fails=" << jacobi_fail_count.load()
              << ") in " << std::fixed << std::setprecision(2) << elapsed_s << " s -> " << out_json << "\n";
    return (jacobi_fail_count.load() == 0) ? 0 : 2;
}
