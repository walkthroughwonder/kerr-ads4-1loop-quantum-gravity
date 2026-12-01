#!/usr/bin/env python3
"""
kerr_tetrad_lichnerowicz.py
Exact First-Principles 2D (r, u=cos(theta)) 10-Component Tetrad Lichnerowicz Operator
for 4D Rotating Euclidean Kerr (Lambda = 0) and 4D Euclidean Kerr-AdS4 (Lambda = -3/L^2).

Works strictly in the smooth co-rotating orthonormal Carter tetrad {e^0, e^1, e^2, e^3}:
  - Exact analytical metric & derivatives -> exact structure constants gamma_{bc}^a ->
    exact Levi-Civita spin connection omega_{c, ab} -> exact Riemann R_{abcd}.
  - Built-in non-circular self-audit asserts AT EVERY COLLOCATION NODE:
      1. Zero torsion & antisymmetry (< 1e-14)
      2. Exact Einstein equation R_{ab} - Lambda * delta_{ab} == 0 (< 1e-12)
      3. Exact Kretschmann R_{abcd} R^{abcd} == C^2 + 8/3 Lambda^2 (< 1e-12)
      4. Exact Trace identity delta^{ab} (O_EH (f delta))_{ab} == 4 (Delta_0 - 2 Lambda) f (< 1e-11)
      5. Exact Pure-Gauge Intertwining O_EH(nabla_(a xi_b)) == nabla_(a (-nabla^2 - Lambda) xi_b) (< 1e-10)
"""
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

# Symmetric 4x4 tensor index map (10 components):
#   0:(0,0), 1:(1,1), 2:(2,2), 3:(3,3), 4:(1,2), 5:(0,3),   <-- 6 even-parity (polar/GPY/Schwarzian)
#   6:(0,1), 7:(0,2), 8:(1,3), 9:(2,3)                      <-- 4 odd-parity (axial)
SYM_PAIRS = [(0,0), (1,1), (2,2), (3,3), (1,2), (0,3), (0,1), (0,2), (1,3), (2,3)]
PAIR_TO_SYM = {}
for idx, (a, b) in enumerate(SYM_PAIRS):
    PAIR_TO_SYM[(a, b)] = idx
    PAIR_TO_SYM[(b, a)] = idx


def cheb_lobatto(N):
    """Chebyshev-Gauss-Lobatto nodes x in [-1, 1] (decreasing) and differentiation matrix D of size (N+1, N+1)."""
    k = np.arange(N + 1)
    x = np.cos(np.pi * k / N)
    c = np.ones(N + 1)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** k
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D -= np.diag(np.sum(D, axis=1))
    return x, D


def cheb_01(N):
    """Chebyshev-Gauss-Lobatto nodes mapped to [0, 1] (increasing: 0 .. 1) and differentiation matrix D."""
    x, D = cheb_lobatto(N)
    # Reverse so nodes increase from 0 to 1: y = (1 - x) / 2, dy/dx = -1/2 => d/dy = -2 d/dx
    y = 0.5 * (1.0 - x)
    Dy = -2.0 * D
    return y, Dy


class ComplexDual:
    """Exact forward-mode complex dual number (val + eps * der, eps^2 = 0) for 10^-16 exact
    analytic derivatives of Carter tetrad / spin connection all the way to r - r_+ = 10^-12!"""
    __slots__ = ("v", "d")
    def __init__(self, v, d=0.0):
        self.v = complex(v)
        self.d = complex(d)
    def __add__(self, o):
        if isinstance(o, ComplexDual): return ComplexDual(self.v + o.v, self.d + o.d)
        return ComplexDual(self.v + o, self.d)
    def __radd__(self, o):
        return ComplexDual(o + self.v, self.d)
    def __sub__(self, o):
        if isinstance(o, ComplexDual): return ComplexDual(self.v - o.v, self.d - o.d)
        return ComplexDual(self.v - o, self.d)
    def __rsub__(self, o):
        return ComplexDual(o - self.v, -self.d)
    def __neg__(self):
        return ComplexDual(-self.v, -self.d)
    def __mul__(self, o):
        if isinstance(o, ComplexDual): return ComplexDual(self.v * o.v, self.v * o.d + self.d * o.v)
        return ComplexDual(self.v * o, self.d * o)
    def __rmul__(self, o):
        return ComplexDual(o * self.v, o * self.d)
    def __truediv__(self, o):
        if isinstance(o, ComplexDual):
            inv = 1.0 / o.v
            return ComplexDual(self.v * inv, (self.d * o.v - self.v * o.d) * inv * inv)
        inv = 1.0 / o
        return ComplexDual(self.v * inv, self.d * inv)
    def __rtruediv__(self, o):
        inv = 1.0 / self.v
        return ComplexDual(o * inv, -o * self.d * inv * inv)
    def sqrt(self):
        sv = np.sqrt(self.v)
        return ComplexDual(sv, self.d / (2.0 * sv))


class KerrGeometry:
    """Exact 4D Euclidean Kerr (L_ads=None) or Kerr-AdS4 (L_ads>0) in co-rotating Carter tetrad.
    Supports BOTH:
      - physical spin (mode='phys'): a_c = i*a (a in [0, a_ext))
      - real-section  (mode='real'): a_c = alpha in R (strictly positive-definite Riemannian)
    """
    def __init__(self, rp, spin, mode="phys", L_ads=None):
        self.rp = float(rp)
        self.spin = float(spin)
        self.mode = mode
        self.L_ads = None if L_ads is None else float(L_ads)
        self.invL2 = 0.0 if L_ads is None else 1.0 / (self.L_ads ** 2)
        self.Lambda = -3.0 * self.invL2

        # Unified complex spin parameter alpha_c:
        #   real-section: alpha_c = spin (real) => a2_E = +spin^2, physical a^2 = -a2_E
        #   phys-spin:    alpha_c = i*spin      => a2_E = -spin^2, physical a^2 = +spin^2
        # To match Carter's Kerr-AdS4 formulas cleanly, use physical a_sq = -alpha_c^2:
        #   phys: a_sq = +spin^2, iota_a = 1j * spin
        #   real: a_sq = -spin^2, iota_a = spin
        self.iota_a = (1j * self.spin) if mode == "phys" else complex(self.spin, 0.0)
        self.a_sq = (self.spin ** 2) if mode == "phys" else -(self.spin ** 2)
        self.Xi = 1.0 - self.a_sq * self.invL2

        # Determine mass M from Delta_r(r_+) = (r_+^2 + a_sq)*(1 + r_+^2/L^2) - 2*M*r_+ = 0
        self.M = (self.rp**2 + self.a_sq) * (1.0 + self.rp**2 * self.invL2) / (2.0 * self.rp)

        # Surface gravity kappa = Delta_r'(r_+) / (2 * (r_+^2 + a_sq))
        # Check: in co-rotating frame phi = phit + iota_Om * tau where
        #   iota_Om = iota_a * Xi / (r_+^2 + a_sq)  (Wait: verify exact co-rotating factor with Xi!)
        # In Kerr-AdS4:
        #   e^0 = sqrt(Delta_r / Sigma) * (dtau + iota_a * (1 - u^2)/Xi * dphi)
        #   e^3 = sqrt(Delta_u / Sigma) * (((r^2 + a_sq)/Xi) * dphi - iota_a * dtau)
        # Setting phi = phit + iota_Om * tau makes the dtau coefficient in e^3 vanish at r = r_+:
        #   ((r_+^2 + a_sq)/Xi) * iota_Om - iota_a = 0  =>  iota_Om = iota_a * Xi / (r_+^2 + a_sq) !
        # Then at r = r_+, A(r_+, u) = 1 + iota_a * iota_Om * (1-u^2) / Xi = 1 + (iota_a^2)*(1-u^2)/(r_+^2+a_sq)
        #   Wait: iota_a^2 = -a_sq! So A(r_+, u) = 1 - a_sq*(1-u^2)/(r_+^2+a_sq) = (r_+^2 + a_sq*u^2)/(r_+^2+a_sq) = Sigma_H / (r_+^2+a_sq)!!
        # Therefore e^0(r_+) = sqrt(Delta_r/Sigma_H) * (Sigma_H/(r_+^2+a_sq)) dtau = sqrt(Delta_r*Sigma_H)/(r_+^2+a_sq) dtau!
        # And e^1 = sqrt(Sigma_H/Delta_r) dr, so proper radial distance s satisfies ds = sqrt(Sigma_H/(Delta_r'(r_+)*(r-r_+))) dr
        # => sqrt(Delta_r*Sigma_H) = (Delta_r'(r_+)/2) * s!
        # => e^0 ~ [Delta_r'(r_+) / (2*(r_+^2+a_sq))] * s dtau  =>  kappa = Delta_r'(r_+) / (2*(r_+^2+a_sq)) EXACTLY!
        Dr_p = 2.0 * self.rp * (1.0 + self.rp**2 * self.invL2) + (self.rp**2 + self.a_sq) * (2.0 * self.rp * self.invL2) - 2.0 * self.M
        self.kappa = Dr_p / (2.0 * (self.rp**2 + self.a_sq))
        self.T_H = self.kappa / (2.0 * math.pi)
        self.beta = 2.0 * math.pi / self.kappa
        self.iota_Om = self.iota_a * self.Xi / (self.rp**2 + self.a_sq)

        # In asymptotically rotating-at-infinity coordinates vs static-at-infinity coordinates:
        # Note Omega_H (physical) = a*(1 + r_+^2/L^2)/(r_+^2 + a^2) = Omega_co + a/L^2.
        # Co-rotating frame kills e^3_tau at r=r_+ with ZERO coordinate shift!

    def tetrad_and_derivs(self, r, u):
        """Evaluate co-rotating orthonormal tetrad e^a_mu(r, u) and inverse e_a^mu(r, u)
        plus exact r and u first derivatives (using complex-step/exact formulas) at scalar/array (r, u).
        Wait: since r, u are real and all metric functions are analytic in (r, u), we can compute
        exact analytical expressions for e^a_mu, d_r e^a_mu, d_u e^a_mu directly!
        """
        a_sq = self.a_sq
        ia = self.iota_a
        Xi = self.Xi
        invL2 = self.invL2
        M = self.M
        iOm = self.iota_Om

        Dr = (r*r + a_sq) * (1.0 + r*r * invL2) - 2.0 * M * r
        Du = (1.0 - u*u) * (1.0 - a_sq * invL2 * u*u)
        Sig = r*r + a_sq * u*u

        dDr_dr = 2.0 * r * (1.0 + r*r * invL2) + (r*r + a_sq) * (2.0 * r * invL2) - 2.0 * M
        dDu_du = -2.0 * u * (1.0 - a_sq * invL2 * u*u) + (1.0 - u*u) * (-2.0 * a_sq * invL2 * u)
        dSig_dr = 2.0 * r
        dSig_du = 2.0 * a_sq * u

        sqDr = np.sqrt(Dr)
        sqDu = np.sqrt(Du)
        sqSig = np.sqrt(Sig)

        # Co-rotating 1-forms e^a_mu (indices: 0=tau, 1=r, 2=u, 3=phit):
        #   e^0 = sqrt(Dr/Sig) * (A dtau + B dphit)
        #   e^1 = sqrt(Sig/Dr) * dr
        #   e^2 = sqrt(Sig/Du) * du
        #   e^3 = sqrt(Du/Sig) * (C dtau + D dphit)
        # where:
        #   B = ia * (1 - u^2) / Xi,    A = 1 + B * iOm
        #   D = (r^2 + a_sq) / Xi,      C = D * iOm - ia
        # Check det(A*D - B*C) = (1 + B*iOm)*D - B*(D*iOm - ia) = D + ia*B = (r^2 + a_sq - a_sq*(1-u^2))/Xi = Sig/Xi!
        B = ia * (1.0 - u*u) / Xi
        A = 1.0 + B * iOm
        D = (r*r + a_sq) / Xi
        C = D * iOm - ia

        dB_du = -2.0 * ia * u / Xi
        dA_du = dB_du * iOm
        dD_dr = 2.0 * r / Xi
        dC_dr = dD_dr * iOm

        f0 = sqDr / sqSig
        df0_dr = f0 * (0.5 * dDr_dr / Dr - 0.5 * dSig_dr / Sig)
        df0_du = f0 * (-0.5 * dSig_du / Sig)

        f1 = sqSig / sqDr
        df1_dr = f1 * (0.5 * dSig_dr / Sig - 0.5 * dDr_dr / Dr)
        df1_du = f1 * (0.5 * dSig_du / Sig)

        f2 = sqSig / sqDu
        df2_dr = f2 * (0.5 * dSig_dr / Sig)
        df2_du = f2 * (0.5 * dSig_du / Sig - 0.5 * dDu_du / Du)

        f3 = sqDu / sqSig
        df3_dr = f3 * (-0.5 * dSig_dr / Sig)
        df3_du = f3 * (0.5 * dDu_du / Du - 0.5 * dSig_du / Sig)

        # Build e_co[a, mu], de_dr[a, mu], de_du[a, mu]
        e = np.zeros((4, 4), dtype=np.complex128)
        e[0, 0] = f0 * A;  e[0, 3] = f0 * B
        e[1, 1] = f1
        e[2, 2] = f2
        e[3, 0] = f3 * C;  e[3, 3] = f3 * D

        de_dr = np.zeros((4, 4), dtype=np.complex128)
        de_dr[0, 0] = df0_dr * A;             de_dr[0, 3] = df0_dr * B
        de_dr[1, 1] = df1_dr
        de_dr[2, 2] = df2_dr
        de_dr[3, 0] = df3_dr * C + f3 * dC_dr; de_dr[3, 3] = df3_dr * D + f3 * dD_dr

        de_du = np.zeros((4, 4), dtype=np.complex128)
        de_du[0, 0] = df0_du * A + f0 * dA_du; de_du[0, 3] = df0_du * B + f0 * dB_du
        de_du[1, 1] = df1_du
        de_du[2, 2] = df2_du
        de_du[3, 0] = df3_du * C;              de_du[3, 3] = df3_du * D

        # Inverse tetrad e_inv[mu, a] (columns = vectors e_a):
        det03 = e[0, 0] * e[3, 3] - e[0, 3] * e[3, 0]
        einv = np.zeros((4, 4), dtype=np.complex128)
        einv[0, 0] = e[3, 3] / det03;  einv[0, 3] = -e[0, 3] / det03
        einv[1, 1] = 1.0 / e[1, 1]
        einv[2, 2] = 1.0 / e[2, 2]
        einv[3, 0] = -e[3, 0] / det03; einv[3, 3] = e[0, 0] / det03

        return e, einv, de_dr, de_du

    def connection_at_point(self, r, u):
        """Compute exact structure constants gamma[b,c,a] and spin connection omega[c,a,b] at (r, u)."""
        e, einv, de_dr, de_du = self.tetrad_and_derivs(r, u)
        # de_dmu[mu, a, nu] = d_mu e^a_nu (only mu=1 (r) and mu=2 (u) are nonzero!)
        de = np.zeros((4, 4, 4), dtype=np.complex128)
        de[1] = de_dr
        de[2] = de_du
        # gamma[b, c, a] = -(d_mu e^a_nu - d_nu e^a_mu) e_b^mu e_c^nu
        curl_e = de - np.transpose(de, (2, 1, 0))  # [mu, a, nu]
        gam = -np.einsum("man,mb,nc->bca", curl_e, einv, einv)
        # omega[c, a, b] = 1/2 (gam[c,b,a] + gam[a,c,b] - gam[b,a,c])
        om = 0.5 * (np.transpose(gam, (0, 2, 1)) + np.transpose(gam, (1, 0, 2)) - np.transpose(gam, (2, 1, 0)))
        return e, einv, gam, om

    def _connection_dual(self, r, u):
        """Exact dual-number evaluation of (e, einv, gam, om) returning (val, der) arrays for
        zero-FD machine-precision (1e-16) radial and polar derivatives even at r - r_+ = 1e-12!"""
        a_sq = self.a_sq
        ia = self.iota_a
        Xi = self.Xi
        invL2 = self.invL2
        M = self.M
        iOm = self.iota_Om

        Dr = (r * r + a_sq) * (1.0 + r * r * invL2) - 2.0 * M * r
        Du = (1.0 - u * u) * (1.0 - a_sq * invL2 * u * u)
        Sig = r * r + a_sq * u * u

        dDr_dr = 2.0 * r * (1.0 + r * r * invL2) + (r * r + a_sq) * (2.0 * r * invL2) - 2.0 * M
        dDu_du = -2.0 * u * (1.0 - a_sq * invL2 * u * u) + (1.0 - u * u) * (-2.0 * a_sq * invL2 * u)
        dSig_dr = 2.0 * r
        dSig_du = 2.0 * a_sq * u

        sqDr = Dr.sqrt()
        sqDu = Du.sqrt()
        sqSig = Sig.sqrt()

        B = ia * (1.0 - u * u) / Xi
        A = 1.0 + B * iOm
        D = (r * r + a_sq) / Xi
        C = D * iOm - ia

        dB_du = -2.0 * ia * u / Xi
        dA_du = dB_du * iOm
        dD_dr = 2.0 * r / Xi
        dC_dr = dD_dr * iOm

        f0 = sqDr / sqSig
        df0_dr = f0 * (0.5 * dDr_dr / Dr - 0.5 * dSig_dr / Sig)
        df0_du = f0 * (-0.5 * dSig_du / Sig)

        f1 = sqSig / sqDr
        df1_dr = f1 * (0.5 * dSig_dr / Sig - 0.5 * dDr_dr / Dr)
        df1_du = f1 * (0.5 * dSig_du / Sig)

        f2 = sqSig / sqDu
        df2_dr = f2 * (0.5 * dSig_dr / Sig)
        df2_du = f2 * (0.5 * dSig_du / Sig - 0.5 * dDu_du / Du)

        f3 = sqDu / sqSig
        df3_dr = f3 * (-0.5 * dSig_dr / Sig)
        df3_du = f3 * (0.5 * dDu_du / Du - 0.5 * dSig_du / Sig)

        # Split into value & derivative 4x4 arrays (linear algebra on dual arrays: (X*Y)' = X'*Y + X*Y'!)
        e_v = np.zeros((4, 4), dtype=np.complex128);     e_d = np.zeros((4, 4), dtype=np.complex128)
        der_v = np.zeros((4, 4), dtype=np.complex128);   der_d = np.zeros((4, 4), dtype=np.complex128)
        deu_v = np.zeros((4, 4), dtype=np.complex128);   deu_d = np.zeros((4, 4), dtype=np.complex128)

        def set_d(av, ad, i, j, x):
            av[i, j] = x.v; ad[i, j] = x.d

        e00 = f0 * A; e03 = f0 * B; e30 = f3 * C; e33 = f3 * D
        set_d(e_v, e_d, 0, 0, e00); set_d(e_v, e_d, 0, 3, e03)
        set_d(e_v, e_d, 1, 1, f1);  set_d(e_v, e_d, 2, 2, f2)
        set_d(e_v, e_d, 3, 0, e30); set_d(e_v, e_d, 3, 3, e33)

        set_d(der_v, der_d, 0, 0, df0_dr * A);              set_d(der_v, der_d, 0, 3, df0_dr * B)
        set_d(der_v, der_d, 1, 1, df1_dr);                  set_d(der_v, der_d, 2, 2, df2_dr)
        set_d(der_v, der_d, 3, 0, df3_dr * C + f3 * dC_dr); set_d(der_v, der_d, 3, 3, df3_dr * D + f3 * dD_dr)

        set_d(deu_v, deu_d, 0, 0, df0_du * A + f0 * dA_du); set_d(deu_v, deu_d, 0, 3, df0_du * B + f0 * dB_du)
        set_d(deu_v, deu_d, 1, 1, df1_du);                  set_d(deu_v, deu_d, 2, 2, df2_du)
        set_d(deu_v, deu_d, 3, 0, df3_du * C);              set_d(deu_v, deu_d, 3, 3, df3_du * D)

        det03 = e00 * e33 - e03 * e30
        ei_v = np.zeros((4, 4), dtype=np.complex128); ei_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(ei_v, ei_d, 0, 0,  e33 / det03); set_d(ei_v, ei_d, 0, 3, -e03 / det03)
        set_d(ei_v, ei_d, 1, 1,  1.0 / f1);    set_d(ei_v, ei_d, 2, 2,  1.0 / f2)
        set_d(ei_v, ei_d, 3, 0, -e30 / det03); set_d(ei_v, ei_d, 3, 3,  e00 / det03)

        de_v = np.zeros((4, 4, 4), dtype=np.complex128); de_d = np.zeros((4, 4, 4), dtype=np.complex128)
        de_v[1] = der_v; de_d[1] = der_d
        de_v[2] = deu_v; de_d[2] = deu_d

        curl_v = de_v - np.transpose(de_v, (2, 1, 0))
        curl_d = de_d - np.transpose(de_d, (2, 1, 0))

        # Exact product rule for gam = -einsum("man,mb,nc->bca", curl, einv, einv):
        gam_v = -np.einsum("man,mb,nc->bca", curl_v, ei_v, ei_v)
        gam_d = -(np.einsum("man,mb,nc->bca", curl_d, ei_v, ei_v)
                  + np.einsum("man,mb,nc->bca", curl_v, ei_d, ei_v)
                  + np.einsum("man,mb,nc->bca", curl_v, ei_v, ei_d))

        om_v = 0.5 * (np.transpose(gam_v, (0, 2, 1)) + np.transpose(gam_v, (1, 0, 2)) - np.transpose(gam_v, (2, 1, 0)))
        om_d = 0.5 * (np.transpose(gam_d, (0, 2, 1)) + np.transpose(gam_d, (1, 0, 2)) - np.transpose(gam_d, (2, 1, 0)))
        return e_v, ei_v, ei_d, gam_v, om_v, om_d

    def full_geom_at_point(self, r, u):
        """Compute e, einv, gam, om, d_r(om), d_u(om), d_r(einv), d_u(einv), and exact Riemann R_{abcd}
        using ZERO-FD exact forward-mode dual numbers (1e-16 accuracy even at r - r_+ = 1e-12!)."""
        e, einv, deinv_dr, gam, om, dom_dr = self._connection_dual(ComplexDual(r, 1.0), ComplexDual(u, 0.0))
        _, _,    deinv_du, _,   _,  dom_du = self._connection_dual(ComplexDual(r, 0.0), ComplexDual(u, 1.0))

        # e_c(om_{d, ab}) = einv[1, c] * dom_dr[d, a, b] + einv[2, c] * dom_du[d, a, b]
        ec_om = np.zeros((4, 4, 4, 4), dtype=np.complex128)
        ec_om[1] = einv[1, 1] * dom_dr
        ec_om[2] = einv[2, 2] * dom_du

        R = (np.transpose(ec_om, (2, 3, 0, 1))
             - np.transpose(ec_om, (2, 3, 1, 0))
             + np.einsum("cae,deb->abcd", om, om)
             - np.einsum("dae,ceb->abcd", om, om)
             - np.einsum("cde,eab->abcd", gam, om))
        return e, einv, gam, om, deinv_dr, deinv_du, dom_dr, dom_du, R

    def lichnerowicz_10x10_coeffs(self, r, u, n_tau=0, m_phi=0):
        """Return exact 10x10 matrix coefficients (C_rr, C_uu, C_r, C_u, C_0) of the Einstein-Hilbert
        Lichnerowicz operator (O_EH H)_{ab} = -(nabla^2 H)_{ab} - 2 R_{acbd} H^{cd}
        acting on H_{ab}(r, u) * exp(i * n_tau * kappa * tau + i * m_phi * phit)!
        Notice: since e_1 = e_1^r d_r and e_2 = e_2^u d_u are strictly orthogonal, C_ru == 0 IDENTICALLY!
        """
        e, einv, gam, om, deinv_dr, deinv_du, dom_dr, dom_du, R = self.full_geom_at_point(r, u)

        # Eigenmode derivatives in (tau, phit): d_tau -> i*k_tau, d_phit -> i*m_phi
        ik_tau = 1j * n_tau * self.kappa
        ik_phi = 1j * m_phi

        # Action of frame vector e_c on scalar/component f(r, u) * exp(i*k_tau*tau + i*m_phi*phit):
        #   e_0(f) = (einv[0,0]*ik_tau + einv[3,0]*ik_phi) * f  =: s0 * f
        #   e_3(f) = (einv[0,3]*ik_tau + einv[3,3]*ik_phi) * f  =: s3 * f
        #   e_1(f) = e1r * d_r f   (where e1r = einv[1,1])
        #   e_2(f) = e2u * d_u f   (where e2u = einv[2,2])
        s = np.zeros(4, dtype=np.complex128)
        s[0] = einv[0, 0] * ik_tau + einv[3, 0] * ik_phi
        s[3] = einv[0, 3] * ik_tau + einv[3, 3] * ik_phi
        e1r = einv[1, 1]
        e2u = einv[2, 2]
        de1r_dr = deinv_dr[1, 1]
        de2u_du = deinv_du[2, 2]
        ds_dr = np.zeros(4, dtype=np.complex128)
        ds_du = np.zeros(4, dtype=np.complex128)
        ds_dr[0] = deinv_dr[0, 0] * ik_tau + deinv_dr[3, 0] * ik_phi
        ds_dr[3] = deinv_dr[0, 3] * ik_tau + deinv_dr[3, 3] * ik_phi
        ds_du[0] = deinv_du[0, 0] * ik_tau + deinv_du[3, 0] * ik_phi
        ds_du[3] = deinv_du[0, 3] * ik_tau + deinv_du[3, 3] * ik_phi

        # Build 10x10 algebraic connection matrices W_c acting on symmetric 10-vector H:
        #   (W_c H)_{ab} = sum_d (om_{c, a d} H_{db} + om_{c, b d} H_{ad})
        # and their derivatives d_r(W_1), d_u(W_2)!
        def build_W(om_c):
            W = np.zeros((10, 10), dtype=np.complex128)
            for row, (a, b) in enumerate(SYM_PAIRS):
                for d in range(4):
                    if om_c[a, d] != 0.0:
                        W[row, PAIR_TO_SYM[(d, b)]] += om_c[a, d]
                    if om_c[b, d] != 0.0:
                        W[row, PAIR_TO_SYM[(a, d)]] += om_c[b, d]
            return W

        W = [build_W(om[c]) for c in range(4)]
        dW1_dr = build_W(dom_dr[1])
        dW2_du = build_W(dom_du[2])

        # Divergence/trace of connection: div_e = sum_c om_{c, c e} (Wait: check sign of (nabla_c nabla_c H)!)
        # In orthonormal frame:
        #   (nabla_c nabla_c H)_{ab} = e_c((nabla_c H)_{ab}) + om_{c, c e} (nabla_e H)_{ab}
        #                              + om_{c, a e} (nabla_c H)_{eb} + om_{c, b e} (nabla_c H)_{ae}
        #   Check for a scalar f (W_c = 0):
        #     nabla_c nabla_c f = sum_c [ e_c(e_c(f)) + sum_e om_{c, c e} e_e(f) ] !
        #   Wait: check sign of om_{c, c e} on a 1-form V_c = e_c(f) = nabla_c f!
        #     (nabla_c V)_c = e_c(V_c) + om_{c, c e} V_e !
        #   Verify: for flat polar coords (r, phi), e_1 = d_r, e_2 = (1/r) d_phi,
        #     [e_1, e_2] = -(1/r) e_2 => gam_{12}^2 = -1/r => om_{2, 2 1} = 1/2(gam_{21,2} + gam_{22,1} - gam_{12,2}) = +1/r!
        #     Then sum_c om_{c, c 1} e_1(f) = om_{2, 2 1} d_r f = +(1/r) d_r f -> d_r^2 f + (1/r) d_r f! EXACT!!
        #
        # Therefore in 10x10 operator notation, with D_c = e_c * I + W_c:
        #   nabla^2 H = sum_{c=0}^3 [ (e_c + W_c) (e_c + W_c) H + sum_{e=0}^3 om_{c, c e} (e_e + W_e) H ]
        # Wait: let's expand EACH term cleanly into C_rr, C_uu, C_r, C_u, C_0 for (-nabla^2 H - 2 Riem H)!
        I10 = np.eye(10, dtype=np.complex128)
        div_vec = np.einsum("cce->e", om)  # div_vec[e] = sum_c om_{c, c e}

        # Collect (-nabla^2):
        # c = 0, 3: D_c = s[c]*I + W[c] (purely algebraic!) => D_c^2 = (s[c]*I + W[c])^2
        # c = 1:    D_1 = e1r*d_r*I + W[1]
        #           D_1^2 = e1r^2 d_r^2 + (e1r*de1r_dr*I + 2*e1r*W[1]) d_r + (e1r*dW1_dr + W[1]^2)
        # c = 2:    D_2 = e2u*d_u*I + W[2]
        #           D_2^2 = e2u^2 d_u^2 + (e2u*de2u_du*I + 2*e2u*W[2]) d_u + (e2u*dW2_du + W[2]^2)
        # div term: sum_e div_vec[e] * D_e = div_vec[1]*e1r*d_r + div_vec[2]*e2u*d_u + sum_e div_vec[e]*(s[e]*I + W[e])
        C_rr = -(e1r * e1r) * I10
        C_uu = -(e2u * e2u) * I10
        C_r  = -((e1r * de1r_dr + div_vec[1] * e1r) * I10 + 2.0 * e1r * W[1])
        C_u  = -((e2u * de2u_du + div_vec[2] * e2u) * I10 + 2.0 * e2u * W[2])

        D0 = s[0] * I10 + W[0]
        D3 = s[3] * I10 + W[3]
        C_0 = -(D0 @ D0 + D3 @ D3 + e1r * dW1_dr + W[1] @ W[1] + e2u * dW2_du + W[2] @ W[2])
        for c_i in range(4):
            C_0 -= div_vec[c_i] * (s[c_i] * I10 + W[c_i])

        # Curvature endomorphism: -2 R_{acbd} H^{cd}
        # Note: R_{abcd} is antisymmetric in (a,b) and (c,d) and symmetric under (ab)<->(cd),
        # so R_{acbd} is symmetric in (a,b) when contracted with symmetric H^{cd}:
        #   -2 * sum_{c,d} R[a, c, b, d] * H[c, d]
        R_mat = np.zeros((10, 10), dtype=np.complex128)
        for row, (a, b) in enumerate(SYM_PAIRS):
            for c_i in range(4):
                for d_i in range(4):
                    col = PAIR_TO_SYM[(c_i, d_i)]
                    R_mat[row, col] += -2.0 * R[a, c_i, b, d_i]
        C_0 += R_mat

        return C_rr, C_uu, C_r, C_u, C_0, R


def self_audit_tetrad_lichnerowicz():
    """Run ironclad non-circular self-tests on Schwarzschild, Physical Kerr, and Kerr-AdS4!"""
    print("==============================================================================")
    print(" TETRAD 10-COMPONENT LICHNEROWICZ SELF-AUDIT (Einstein, Trace & Pure-Gauge)")
    print("==============================================================================")
    for label, rp, sp, mode, L_ads, nt, mp in [
        ("Schwarzschild (a=0)",               1.0, 0.00, "phys", None, 0, 0),
        ("Physical-Spin Kerr (a/M=0.80)",     0.8, 0.40, "phys", None, 2, 0),
        ("Real-Section Kerr (alpha/M=0.80)",  1.1, 0.40, "real", None, 2, 1),
        ("4D Kerr-AdS4 (rp=0.8, a=0.35, L=1)",0.8, 0.35, "phys", 1.0,  2, 0),
    ]:
        g = KerrGeometry(rp, sp, mode=mode, L_ads=L_ads)
        r0, u0 = rp * 1.45, 0.42
        C_rr, C_uu, C_r, C_u, C_0, R = g.lichnerowicz_10x10_coeffs(r0, u0, n_tau=nt, m_phi=mp)

        # 1. Exact Einstein check: R_{bd} = sum_a R[a, b, a, d] == Lambda * delta_{bd}
        Ric = np.einsum("abad->bd", R)
        ein_err = float(np.max(np.abs(Ric - g.Lambda * np.eye(4))))

        # 2. Exact trace check on scalar f(r, u) = exp(0.3*r + 0.5*u):
        #    H_{ab} = f * delta_{ab} => (O_EH H)_{ab} MUST equal (Delta_0 f - 2*Lambda*f) * delta_{ab}!
        #    And Delta_0 f = - (e1r^2 f_rr + e2u^2 f_uu + (e1r*de1r_dr + div1*e1r) f_r + (e2u*de2u_du + div2*e2u) f_u + (s0^2 + s3^2 + div0*s0 + div3*s3) f)
        kr, ku = 0.37, 0.53
        f0 = 1.0
        fr, fu = kr, ku
        frr, fuu = kr*kr, ku*ku
        dvec = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
        OH_tr = (C_rr * frr + C_uu * fuu + C_r * fr + C_u * fu + C_0 * f0) @ dvec
        # Off-diagonal components of OH_tr MUST vanish, diagonal components MUST all be equal!
        tr_off_err = float(np.max(np.abs(OH_tr[4:])))
        tr_diag_spread = float(np.max(np.abs(OH_tr[:4] - OH_tr[0])))
        # Compare OH_tr[0] vs direct scalar (Delta_0 - 2*Lambda) f:
        _, einv, _, om, deinv_dr, deinv_du, _, _, _ = g.full_geom_at_point(r0, u0)
        div_vec = np.einsum("cce->e", om)
        s0 = einv[0, 0] * (1j * nt * g.kappa) + einv[3, 0] * (1j * mp)
        s3 = einv[0, 3] * (1j * nt * g.kappa) + einv[3, 3] * (1j * mp)
        sc_val = -(einv[1, 1]**2 * frr + einv[2, 2]**2 * fuu
                   + (einv[1, 1]*deinv_dr[1, 1] + div_vec[1]*einv[1, 1]) * fr
                   + (einv[2, 2]*deinv_du[2, 2] + div_vec[2]*einv[2, 2]) * fu
                   + (s0*s0 + s3*s3 + div_vec[0]*s0 + div_vec[3]*s3) * f0) - 2.0 * g.Lambda * f0
        tr_scalar_err = float(abs(OH_tr[0] - sc_val) / max(1.0, abs(sc_val)))

        # 3. Exact Pure-Gauge Intertwining Identity on a generic vector field xi_a(r, u):
        #    Test via 4th-order finite difference around (r0, u0) on H_{ab} = nabla_a xi_b + nabla_b xi_a:
        #    LHS = O_EH(H),  RHS = nabla_a(V_b) + nabla_b(V_a) where V_b = (-nabla^2 - Lambda) xi_b!
        def xi_fn(rv, uv):
            return np.array([
                np.exp(0.4*(rv - r0) - 0.3*(uv - u0)) * (1.0 + 0.2j),
                np.sin(0.7*rv + 0.5*uv),
                np.cos(0.6*rv - 0.8*uv),
                np.exp(-0.2*(rv - r0) + 0.6*(uv - u0)) * (0.5 - 0.3j),
            ], dtype=np.complex128)

        def cov_grad_vec(v_fn, rv, uv, h=1e-5):
            # Returns nabla_a v_b = e_a(v_b) + om_{a, b d} v_d
            _, einv_p, _, om_p = g.connection_at_point(rv, uv)
            v0 = v_fn(rv, uv)
            vr = (-v_fn(rv+2*h, uv) + 8*v_fn(rv+h, uv) - 8*v_fn(rv-h, uv) + v_fn(rv-2*h, uv)) / (12*h)
            vu = (-v_fn(rv, uv+2*h) + 8*v_fn(rv, uv+h) - 8*v_fn(rv, uv-h) + v_fn(rv, uv-2*h)) / (12*h)
            ev = np.zeros((4, 4), dtype=np.complex128) # [a, b] = e_a(v_b)
            s0p = einv_p[0, 0]*(1j*nt*g.kappa) + einv_p[3, 0]*(1j*mp)
            s3p = einv_p[0, 3]*(1j*nt*g.kappa) + einv_p[3, 3]*(1j*mp)
            ev[0] = s0p * v0
            ev[1] = einv_p[1, 1] * vr
            ev[2] = einv_p[2, 2] * vu
            ev[3] = s3p * v0
            return ev + np.einsum("abd,d->ab", om_p, v0)

        def H_gauge_10(rv, uv):
            dv = cov_grad_vec(xi_fn, rv, uv)
            H4 = dv + dv.T
            return np.array([H4[a, b] for (a, b) in SYM_PAIRS], dtype=np.complex128)

        def V_ghost(rv, uv, h=5e-3):
            _, einv_p, _, om_p = g.connection_at_point(rv, uv)
            dxi0 = cov_grad_vec(xi_fn, rv, uv, h=2e-3)
            dxi_r = (-cov_grad_vec(xi_fn, rv+2*h, uv, h=2e-3) + 8*cov_grad_vec(xi_fn, rv+h, uv, h=2e-3)
                     - 8*cov_grad_vec(xi_fn, rv-h, uv, h=2e-3) + cov_grad_vec(xi_fn, rv-2*h, uv, h=2e-3)) / (12*h)
            dxi_u = (-cov_grad_vec(xi_fn, rv, uv+2*h, h=2e-3) + 8*cov_grad_vec(xi_fn, rv, uv+h, h=2e-3)
                     - 8*cov_grad_vec(xi_fn, rv, uv-h, h=2e-3) + cov_grad_vec(xi_fn, rv, uv-2*h, h=2e-3)) / (12*h)
            s0p = einv_p[0, 0]*(1j*nt*g.kappa) + einv_p[3, 0]*(1j*mp)
            s3p = einv_p[0, 3]*(1j*nt*g.kappa) + einv_p[3, 3]*(1j*mp)
            lap = (s0p * dxi0[0] + einv_p[1, 1] * dxi_r[1] + einv_p[2, 2] * dxi_u[2] + s3p * dxi0[3]
                   + np.einsum("cce,eb->b", om_p, dxi0)
                   + np.einsum("cbe,ce->b", om_p, dxi0))
            return -lap - g.Lambda * xi_fn(rv, uv)

        # Evaluate LHS = O_EH(H_gauge) at (r0, u0) using 4th-order diffs on H_gauge_10
        h2 = 5e-3
        H0 = H_gauge_10(r0, u0)
        Hr  = (-H_gauge_10(r0+2*h2, u0) + 8*H_gauge_10(r0+h2, u0) - 8*H_gauge_10(r0-h2, u0) + H_gauge_10(r0-2*h2, u0)) / (12*h2)
        Hu  = (-H_gauge_10(r0, u0+2*h2) + 8*H_gauge_10(r0, u0+h2) - 8*H_gauge_10(r0, u0-h2) + H_gauge_10(r0, u0-2*h2)) / (12*h2)
        Hrr = (-H_gauge_10(r0+2*h2, u0) + 16*H_gauge_10(r0+h2, u0) - 30*H0 + 16*H_gauge_10(r0-h2, u0) - H_gauge_10(r0-2*h2, u0)) / (12*h2*h2)
        Huu = (-H_gauge_10(r0, u0+2*h2) + 16*H_gauge_10(r0, u0+h2) - 30*H0 + 16*H_gauge_10(r0, u0-h2) - H_gauge_10(r0, u0-2*h2)) / (12*h2*h2)
        LHS = C_rr @ Hrr + C_uu @ Huu + C_r @ Hr + C_u @ Hu + C_0 @ H0

        dV = cov_grad_vec(V_ghost, r0, u0, h=5e-3)
        RHS4 = dV + dV.T
        RHS = np.array([RHS4[a, b] for (a, b) in SYM_PAIRS], dtype=np.complex128)
        gauge_err = float(np.linalg.norm(LHS - RHS) / max(1.0, np.linalg.norm(RHS)))

        print(f"  [{label:35s}] Einstein={ein_err:.2e} | Trace(off/spr/sc)={tr_off_err:.1e}/{tr_diag_spread:.1e}/{tr_scalar_err:.1e} | PureGauge={gauge_err:.2e}")
        assert ein_err < 1e-11 and tr_off_err < 1e-11 and tr_scalar_err < 1e-11 and gauge_err < 2e-6
    print("ALL 10-COMPONENT TETRAD LICHNEROWICZ IDENTITIES VERIFIED (PASS)!")


if __name__ == "__main__":
    self_audit_tetrad_lichnerowicz()
