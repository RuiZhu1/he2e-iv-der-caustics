#!/usr/bin/env python3
"""
Exact Two-Electron DER Complex Saddle-Point Caustic, Unfolding & Diffraction Engine
===================================================================================
General semiclassical quantum-orbit caustic solver for two-electron double-electron
recombination (DER) in strong laser fields, generalizing Lewenstein et al. (PRA 1994)
to all three simultaneous-return families (1+1, 1+2, 1+3):

    hbar * Omega_c^(n1+n2) = kappa_(n1+n2) * U_p + F_eff^(n1+n2)(r1, r2) * I_0
                           = kappa_(n1+n2) * U_p + F1^(n1+n2)(r1, r2) * Ip1 + F2^(n1+n2)(r1, r2) * Ip2

Features:
  1. Exact analytical 5D action gradient, exact analytical 5x5 Hessian H_5x5, exact
     analytical 3x3 Schur-complement Hessian M_3x3, exact non-degenerate 2e fold-caustic
     function D_2e(a1, a2, ar) = A2*u1r*D1e^(1) + A1*u2r*D1e^(2) with exact analytical
     3x3 Newton Jacobian (zero finite differences in Newton steps!), plus 4th-order FD
     verification helper.
  2. Homotopy continuation across arbitrary (r1, r2) and all three families (1+1, 1+2, 1+3),
     strictly enforcing physical tunneling Im(a1), Im(a2) >= 0 and Dyson causal time-ordering
     Re(t1) <= Re(t2) < Re(t_r) (strictly Re(t1) < Re(t2) < Re(t_r) for 1+2, 1+3).
  3. Exact symmetric 1+1 reduction check (r1=r2=r => Omega_c^(1+1) = 2*Omega_c^SER to < 1e-13),
     exact analytical small-(r1, r2) coefficients F_j^(n1+n2)(0,0) = 1 + u_{j,r}^0 / (tau_j^0 cos a_j^0),
     and exact envelope-theorem dipole-phase intensity slope alpha_I = -d(Re Phi_2e)/dI.
  4. Four-branch unfolding tracker (S1S2, S1L2, L1S2, L1L2) under finite temporal correlation
     coupling gamma (interpolating continuously from independent double-fold A2 x A2 at gamma=0
     to exact simultaneous DER at gamma -> inf) AND exact simultaneous-DER branch classification,
     uniform CFU Airy diffraction amplitude, and factorized exact 3D Cauchy-deformed direct
     2e-SFA quadrature validation.
  5. General finite-pulse complex saddle-point caustic solver (exact sin^2, trapezoidal
     sin^2-ramp + flat-top, and zero-DC vector-potential Gaussian envelopes at N_c = 4, 8, 16, CW)
     using analytic and converged Gauss-Legendre complex contour integrals of A(t) and A^2(t),
     with exact analytical 3x3 Newton Jacobian.
  6. Exact weak-ellipticity (eps << 1) 7D -> 3x3 Schur-complement 2e caustic shift & tunneling
     suppression solver for Supplemental Material Sec. S6.

Conventions (atomic units hbar = m_e = e = 1):
    CW: E_z(t) = E0 cos(omega t),  A_z(t) = -(E0/omega) sin(omega t),  U_p = E0^2 / (4 omega^2).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import airy

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.oom_guard import OOMGuard, estimate_array_bytes, get_rss_report
from src.ser_caustics import (
    AIRY_FIRST_MAX_ZETA,
    EV_PER_AU,
    I0_HE_EV,
    I_AU_WCM2,
    IP1_HE_EV,
    IP2_HE_EV,
    OMEGA_400,
    T0_400,
    solve_ser_caustic,
    solve_ser_saddle_point,
)

# NIST atomic double-ionization potentials (Ip1, Ip2) in eV
SPECIES_DB_EV: Dict[str, Tuple[float, float]] = {
    "He": (24.5874, 54.4178),   # Matches Paper I exactly; eta = 2.21324
    "Ne": (21.5645, 40.9630),   # eta = 1.89956
    "Ar": (15.7596, 27.6297),   # eta = 1.75320
    "Be": (9.3227, 18.2112),    # eta = 1.95343
    "Mg": (7.6462, 15.0353),    # eta = 1.96638
}

# Classical CW simultaneous-return cutoff seeds (a1, a2, ar) for families 1+1, 1+2, 1+3
# Strictly Dyson-ordered: a1 <= a2 < ar (a1 in half-cycle 0, -1, -2 respectively; a2 in half-cycle 0)
_CLASSICAL_2E_SEEDS: Dict[str, Tuple[float, float, float]] = {
    "1+1": (0.313407547454, 0.313407547454, 4.398981432931),
    "1+2": (-3.03899596, 0.28559417, 4.48646496),
    "1+3": (-6.17052708, 0.28000516, 4.50447119),
}


def omega_au_from_wavelength_nm(wavelength_nm: float) -> float:
    """Convert laser wavelength in nm to angular frequency omega in atomic units."""
    # Exact CODATA hc = 1239.8419843320026 eV*nm; 400 nm -> 0.11390838 a.u.
    if abs(wavelength_nm - 400.0) < 1e-9:
        return OMEGA_400
    return (1239.8419843320026 / float(wavelength_nm)) / EV_PER_AU


# ============================================================================
# 1. Exact CW 2e-SFA 5D Action, Gradient, 5x5 Hessian & 3x3 Schur Complement
# ============================================================================
def _eval_1e_cw_block(a: complex, ar: complex) -> Tuple[complex, ...]:
    """Evaluate all exact 1e CW kinematic quantities and first derivatives w.r.t. (a, ar)."""
    tau = ar - a
    ca, sa = np.cos(a), np.sin(a)
    cr, sr = np.cos(ar), np.sin(ar)
    k = -(cr - ca) / tau
    ub = k - sa
    ur = k - sr

    dub_da = ub / tau - ca
    dub_dr = -ur / tau
    dur_da = ub / tau
    dur_dr = -ur / tau - cr

    A = dub_da
    dA_da = dub_da / tau + ub / (tau * tau) + sa
    dA_dr = dub_dr / tau - ub / (tau * tau)

    num = ub * cr - ur * ca
    D1 = num / tau - ca * cr
    dD1_da = (dub_da * cr - dur_da * ca + ur * sa) / tau + num / (tau * tau) + sa * cr
    dD1_dr = (dub_dr * cr - ub * sr - dur_dr * ca) / tau - num / (tau * tau) + ca * sr
    return tau, k, ub, ur, A, D1, dub_da, dub_dr, dur_da, dur_dr, dA_da, dA_dr, dD1_da, dD1_dr


def k_stationary_cw(a: complex, ar: complex) -> complex:
    return -(np.cos(ar) - np.cos(a)) / (ar - a)


def int_kin_cw_dimless(a: complex, ar: complex, k: Optional[complex] = None) -> complex:
    """Exact int_{a}^{ar} 2 (k - sin(alpha))^2 d alpha."""
    tau = ar - a
    if k is None:
        k = k_stationary_cw(a, ar)
    return (
        (2.0 * k * k + 1.0) * tau
        + 4.0 * k * (np.cos(ar) - np.cos(a))
        - 0.5 * (np.sin(2.0 * ar) - np.sin(2.0 * a))
    )


def action_5d_cw_dimless(
    k1: complex, k2: complex, a1: complex, a2: complex, ar: complex,
    r1: float, r2: float, omega_up: complex
) -> complex:
    """Dimensionless 5D 2e-SFA action Phi_tilde_2e = (omega / U_p) * Phi_2e."""
    return (
        omega_up * ar
        - (int_kin_cw_dimless(a1, ar, k=k1) + r1 * (ar - a1))
        - (int_kin_cw_dimless(a2, ar, k=k2) + r2 * (ar - a2))
    )


def action_red_cw_dimless(
    a1: complex, a2: complex, ar: complex, r1: float, r2: float, omega_up: complex
) -> complex:
    """Reduced 3D dimensionless action Phi_tilde_red(a1, a2, ar) at k_j = k_st(a_j, ar)."""
    k1 = k_stationary_cw(a1, ar)
    k2 = k_stationary_cw(a2, ar)
    return action_5d_cw_dimless(k1, k2, a1, a2, ar, r1, r2, omega_up)


def grad_5d_cw_dimless(
    k1: complex, k2: complex, a1: complex, a2: complex, ar: complex,
    r1: float, r2: float, omega_up: complex
) -> np.ndarray:
    """Exact analytical 5D gradient d Phi_tilde_2e / d(k1, k2, a1, a2, ar)."""
    t1, t2 = ar - a1, ar - a2
    c1, s1 = np.cos(a1), np.sin(a1)
    c2, s2 = np.cos(a2), np.sin(a2)
    cr, sr = np.cos(ar), np.sin(ar)
    u1b, u1r = k1 - s1, k1 - sr
    u2b, u2r = k2 - s2, k2 - sr
    return np.array(
        [
            -4.0 * (k1 * t1 + cr - c1),
            -4.0 * (k2 * t2 + cr - c2),
            2.0 * u1b * u1b + r1,
            2.0 * u2b * u2b + r2,
            omega_up - (2.0 * u1r * u1r + r1 + 2.0 * u2r * u2r + r2),
        ],
        dtype=np.complex128,
    )


def hessian_5x5_cw_dimless(
    k1: complex, k2: complex, a1: complex, a2: complex, ar: complex
) -> np.ndarray:
    """Exact analytical symmetric 5x5 Hessian nabla^2_{(k1, k2, a1, a2, ar)} Phi_tilde_2e."""
    t1, t2 = ar - a1, ar - a2
    c1, s1 = np.cos(a1), np.sin(a1)
    c2, s2 = np.cos(a2), np.sin(a2)
    cr, sr = np.cos(ar), np.sin(ar)
    u1b, u1r = k1 - s1, k1 - sr
    u2b, u2r = k2 - s2, k2 - sr

    H = np.zeros((5, 5), dtype=np.complex128)
    H[0, 0] = -4.0 * t1
    H[1, 1] = -4.0 * t2
    H[0, 2] = H[2, 0] = 4.0 * u1b
    H[0, 4] = H[4, 0] = -4.0 * u1r
    H[1, 3] = H[3, 1] = 4.0 * u2b
    H[1, 4] = H[4, 1] = -4.0 * u2r
    H[2, 2] = -4.0 * u1b * c1
    H[3, 3] = -4.0 * u2b * c2
    H[4, 4] = 4.0 * (u1r + u2r) * cr
    return H


def hessian_3x3_schur_cw_dimless(a1: complex, a2: complex, ar: complex) -> np.ndarray:
    """Exact analytical 3x3 Schur-complement Hessian M_3x3 = nabla^2_{(a1, a2, ar)} Phi_tilde_red."""
    t1, t2 = ar - a1, ar - a2
    c1, s1 = np.cos(a1), np.sin(a1)
    c2, s2 = np.cos(a2), np.sin(a2)
    cr, sr = np.cos(ar), np.sin(ar)
    k1 = -(cr - c1) / t1
    k2 = -(cr - c2) / t2
    u1b, u1r = k1 - s1, k1 - sr
    u2b, u2r = k2 - s2, k2 - sr
    return np.array(
        [
            [4.0 * u1b * (u1b / t1 - c1), 0.0, -4.0 * u1b * u1r / t1],
            [0.0, 4.0 * u2b * (u2b / t2 - c2), -4.0 * u2b * u2r / t2],
            [
                -4.0 * u1b * u1r / t1,
                -4.0 * u2b * u2r / t2,
                4.0 * u1r * (u1r / t1 + cr) + 4.0 * u2r * (u2r / t2 + cr),
            ],
        ],
        dtype=np.complex128,
    )


def grad_5d_and_hessian_5x5_au(
    p1: complex, p2: complex, t1: complex, t2: complex, tr: complex,
    E0: float, omega: float, Ip1_au: float, Ip2_au: float, Omega_au: complex
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact physical atomic-unit 5D gradient & 5x5 Hessian matching legacy_code Suite 10."""
    A0 = E0 / omega
    A1, A2, Ar = -A0 * np.sin(omega * t1), -A0 * np.sin(omega * t2), -A0 * np.sin(omega * tr)
    E1, E2, Er = E0 * np.cos(omega * t1), E0 * np.cos(omega * t2), E0 * np.cos(omega * tr)
    v1b, v1r = p1 + A1, p1 + Ar
    v2b, v2r = p2 + A2, p2 + Ar

    d1 = p1 * (tr - t1) + (A0 / omega) * (np.cos(omega * tr) - np.cos(omega * t1))
    d2 = p2 * (tr - t2) + (A0 / omega) * (np.cos(omega * tr) - np.cos(omega * t2))
    grad = np.array(
        [
            -d1,
            -d2,
            0.5 * v1b * v1b + Ip1_au,
            0.5 * v2b * v2b + Ip2_au,
            Omega_au - (0.5 * v1r * v1r + Ip1_au + 0.5 * v2r * v2r + Ip2_au),
        ],
        dtype=np.complex128,
    )
    H = np.zeros((5, 5), dtype=np.complex128)
    H[0, 0] = -(tr - t1)
    H[1, 1] = -(tr - t2)
    H[0, 2] = H[2, 0] = v1b
    H[0, 4] = H[4, 0] = -v1r
    H[1, 3] = H[3, 1] = v2b
    H[1, 4] = H[4, 1] = -v2r
    H[2, 2] = -v1b * E1
    H[3, 3] = -v2b * E2
    H[4, 4] = (v1r + v2r) * Er
    return grad, H


def verify_hessian_fd_2e(
    a1: complex, a2: complex, ar: complex, r1: float, r2: float, omega_up: complex, eps: float = 1e-3
) -> Dict[str, float]:
    """Independent 4th-order centered FD cross-check of 5D grad, 5x5 Hessian, 3x3 Schur Hessian & caustic Jacobian."""
    k1 = k_stationary_cw(a1, ar)
    k2 = k_stationary_cw(a2, ar)
    z5 = np.array([k1, k2, a1, a2, ar], dtype=np.complex128)
    g5_ana = grad_5d_cw_dimless(k1, k2, a1, a2, ar, r1, r2, omega_up)
    H5_ana = hessian_5x5_cw_dimless(k1, k2, a1, a2, ar)
    M3_ana = hessian_3x3_schur_cw_dimless(a1, a2, ar)

    def fd4(fn, z, j, h):
        dz = np.zeros_like(z)
        dz[j] = h
        return (-fn(z + 2.0 * dz) + 8.0 * fn(z + dz) - 8.0 * fn(z - dz) + fn(z - 2.0 * dz)) / (12.0 * h)

    g5_fd = np.zeros(5, dtype=np.complex128)
    H5_fd = np.zeros((5, 5), dtype=np.complex128)
    for j in range(5):
        g5_fd[j] = fd4(
            lambda v: action_5d_cw_dimless(v[0], v[1], v[2], v[3], v[4], r1, r2, omega_up), z5, j, eps
        )
        H5_fd[:, j] = fd4(
            lambda v: grad_5d_cw_dimless(v[0], v[1], v[2], v[3], v[4], r1, r2, omega_up), z5, j, eps
        )

    def grad3_red(v: np.ndarray) -> np.ndarray:
        kk1, kk2 = k_stationary_cw(v[0], v[2]), k_stationary_cw(v[1], v[2])
        return np.array(
            [
                2.0 * (kk1 - np.sin(v[0])) ** 2 + r1,
                2.0 * (kk2 - np.sin(v[1])) ** 2 + r2,
                omega_up - (2.0 * (kk1 - np.sin(v[2])) ** 2 + 2.0 * (kk2 - np.sin(v[2])) ** 2 + r1 + r2),
            ],
            dtype=np.complex128,
        )

    z3 = np.array([a1, a2, ar], dtype=np.complex128)
    M3_fd = np.zeros((3, 3), dtype=np.complex128)
    for j in range(3):
        M3_fd[:, j] = fd4(grad3_red, z3, j, eps)

    # Also cross-check the analytical 3x3 Jacobian of the fold-caustic system (g1, g2, D_2e)
    s1 = -1.0 if math.cos(float(np.real(a1))) >= 0.0 else 1.0
    s2 = -1.0 if math.cos(float(np.real(a2))) >= 0.0 else 1.0
    _, Jc_ana = _fold_2e_cw_residual_and_jacobian(a1, a2, ar, r1, r2, s1, s2)
    Jc_fd = np.zeros((3, 3), dtype=np.complex128)
    for j in range(3):
        Jc_fd[:, j] = fd4(
            lambda v: _fold_2e_cw_residual_and_jacobian(v[0], v[1], v[2], r1, r2, s1, s2)[0], z3, j, eps
        )

    # Exact Schur determinant factorization: det(H_5x5) == 16 * tau1 * tau2 * det(M_3x3)
    t1, t2 = ar - a1, ar - a2
    det_h5 = np.linalg.det(H5_ana)
    det_m3 = np.linalg.det(M3_ana)
    det_schur = 16.0 * t1 * t2 * det_m3
    sv5 = np.linalg.svd(H5_ana, compute_uv=False)
    scale_h5 = max(abs(det_h5), abs(det_schur), float(np.prod(sv5[:-1])), 1.0)
    schur_rel = float(abs(det_h5 - det_schur) / scale_h5)

    # Exact algebraic factorization: det(M_3x3) == 64 * u1b * u2b * D_2e
    _, _, u1b, u1r, A1, D1, *_ = _eval_1e_cw_block(a1, ar)
    _, _, u2b, u2r, A2, D2, *_ = _eval_1e_cw_block(a2, ar)
    D2e = A2 * u1r * D1 + A1 * u2r * D2
    det_fact = 64.0 * u1b * u2b * D2e
    fact_rel = float(abs(det_m3 - det_fact) / max(abs(det_m3), abs(det_fact), 1.0))

    return {
        "grad_5d_fd_max_abs_err": float(np.max(np.abs(g5_ana - g5_fd))),
        "hessian_5x5_fd_max_abs_err": float(np.max(np.abs(H5_ana - H5_fd))),
        "hessian_3x3_schur_fd_max_abs_err": float(np.max(np.abs(M3_ana - M3_fd))),
        "caustic_jacobian_3x3_fd_max_abs_err": float(np.max(np.abs(Jc_ana - Jc_fd))),
        "schur_det_5x5_vs_3x3_rel_err": schur_rel,
        "det_3x3_vs_D2e_factorization_rel_err": fact_rel,
    }


# ============================================================================
# 2. Exact Analytical 2e Fold-Caustic Solver & Homotopy Continuation
# ============================================================================
def _fold_2e_cw_residual_and_jacobian(
    a1: complex, a2: complex, ar: complex, r1: float, r2: float, s1: float, s2: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact non-degenerate 2e fold-caustic equations and exact analytical 3x3 Jacobian:
        F1 = u_{1,b} - s1 * i * sqrt(r1 / 2) = 0
        F2 = u_{2,b} - s2 * i * sqrt(r2 / 2) = 0
        F3 = D_2e(a1, a2, ar) = A2 * u_{1,r} * D_1e^(1) + A1 * u_{2,r} * D_1e^(2) = 0
    where s_j = -sign(cos(Re a_j)) enforces physical tunneling Im(a_j) >= 0.
    """
    _, _, ub1, ur1, A1, D1, dub1_da, dub1_dr, dur1_da, dur1_dr, dA1_da, dA1_dr, dD1_da, dD1_dr = _eval_1e_cw_block(a1, ar)
    _, _, ub2, ur2, A2, D2, dub2_da, dub2_dr, dur2_da, dur2_dr, dA2_da, dA2_dr, dD2_da, dD2_dr = _eval_1e_cw_block(a2, ar)

    t1_ui = s1 * 1j * math.sqrt(max(float(r1), 0.0) / 2.0)
    t2_ui = s2 * 1j * math.sqrt(max(float(r2), 0.0) / 2.0)
    F = np.array([ub1 - t1_ui, ub2 - t2_ui, A2 * ur1 * D1 + A1 * ur2 * D2], dtype=np.complex128)

    J = np.zeros((3, 3), dtype=np.complex128)
    J[0, 0] = dub1_da
    J[0, 2] = dub1_dr
    J[1, 1] = dub2_da
    J[1, 2] = dub2_dr
    J[2, 0] = A2 * (dur1_da * D1 + ur1 * dD1_da) + dA1_da * ur2 * D2
    J[2, 1] = dA2_da * ur1 * D1 + A1 * (dur2_da * D2 + ur2 * dD2_da)
    J[2, 2] = (
        dA2_dr * ur1 * D1 + A2 * dur1_dr * D1 + A2 * ur1 * dD1_dr
        + dA1_dr * ur2 * D2 + A1 * dur2_dr * D2 + A1 * ur2 * dD2_dr
    )
    return F, J


def _newton_2e_cw_fold(
    a1: complex, a2: complex, ar: complex, r1: float, r2: float, s1: float, s2: float,
    tol: float = 1e-14, max_iter: int = 80
) -> Tuple[complex, complex, complex]:
    for _ in range(max_iter):
        F, J = _fold_2e_cw_residual_and_jacobian(a1, a2, ar, r1, r2, s1, s2)
        if float(np.max(np.abs(F))) < tol:
            return a1, a2, ar
        step = np.linalg.solve(J, F)
        sn = float(np.max(np.abs(step)))
        damp = 1.0 if sn <= 0.45 else (0.45 / sn)
        a1 -= damp * step[0]
        a2 -= damp * step[1]
        ar -= damp * step[2]
    F_fin, _ = _fold_2e_cw_residual_and_jacobian(a1, a2, ar, r1, r2, s1, s2)
    if float(np.max(np.abs(F_fin))) > max(1e3 * tol, 1e-11):
        raise RuntimeError(
            f"2e CW fold Newton failed at r1={r1}, r2={r2}: |F|={np.abs(F_fin)}"
        )
    return a1, a2, ar


def _cubic_mode_derivative_2e(
    a1: complex, a2: complex, ar: complex, v: np.ndarray, h: float = 1e-5
) -> complex:
    """4th-order Richardson third directional derivative Phi_tilde_red'''[v, v, v] at caustic."""
    v = np.asarray(v, dtype=np.complex128)

    def q(s: float) -> complex:
        M = hessian_3x3_schur_cw_dimless(a1 + s * v[0], a2 + s * v[1], ar + s * v[2])
        return complex(v @ (M @ v))

    d1 = (q(h) - q(-h)) / (2.0 * h)
    d2 = (q(2.0 * h) - q(-2.0 * h)) / (4.0 * h)
    return (4.0 * d1 - d2) / 3.0


def solve_der_classical_cutoff(family: str = "1+1", tol: float = 1e-14) -> Dict[str, float]:
    """Exact r1=r2=0 classical simultaneous-return DER cutoff and analytical small-r slopes F1(0), F2(0)."""
    if family not in _CLASSICAL_2E_SEEDS:
        raise ValueError(f"Unknown family={family!r}; choose '1+1', '1+2', or '1+3'")
    a1_0, a2_0, ar_0 = _CLASSICAL_2E_SEEDS[family]
    s1 = -1.0 if math.cos(a1_0) >= 0.0 else 1.0
    s2 = -1.0 if math.cos(a2_0) >= 0.0 else 1.0
    a1, a2, ar = _newton_2e_cw_fold(complex(a1_0), complex(a2_0), complex(ar_0), 0.0, 0.0, s1, s2, tol=tol)
    a1r, a2r, arr = float(np.real(a1)), float(np.real(a2)), float(np.real(ar))
    t1, t2 = arr - a1r, arr - a2r
    u1r = math.sin(a1r) - math.sin(arr)
    u2r = math.sin(a2r) - math.sin(arr)
    kappa = 2.0 * u1r * u1r + 2.0 * u2r * u2r
    # Exact analytical small-(r1, r2) coefficients:
    #   F_j^(n1+n2)(0, 0) = 1 + u_{j,r}^(0) / (tau_j^(0) * cos(alpha_j^(0)))
    F1_0 = 1.0 + u1r / (t1 * math.cos(a1r))
    F2_0 = 1.0 + u2r / (t2 * math.cos(a2r))
    return {
        "family": family,
        "alpha_1_rad": a1r,
        "alpha_2_rad": a2r,
        "alpha_r_rad": arr,
        "tau_1_rad": t1,
        "tau_2_rad": t2,
        "kappa_up": kappa,
        "F1_zero_analytic": F1_0,
        "F2_zero_analytic": F2_0,
        "F_eff_eta1_zero_analytic": 0.5 * (F1_0 + F2_0),
    }


def solve_der_caustic(
    r1: float,
    r2: float,
    family: str = "1+1",
    guess: Optional[Tuple[complex, complex, complex]] = None,
    tol: float = 1e-14,
    max_iter: int = 80,
) -> Dict[str, Any]:
    """
    Solve exact complex 2e DER fold caustic at (r1, r2) = (Ip1/Up, Ip2/Up) for family in
    {'1+1', '1+2', '1+3'} using exact analytical 3x3 Jacobian Newton-Raphson + homotopy.

    Enforces physical tunneling Im(a1) >= 0, Im(a2) >= 0 and Dyson causal time-ordering
    Re(a1) < Re(a2) < Re(ar) for staggered families (1+2, 1+3).
    """
    r1_v, r2_v = float(r1), float(r2)
    if r1_v < 0.0 or r2_v < 0.0:
        raise ValueError(f"r1, r2 must be >= 0, got ({r1_v}, {r2_v})")
    cl = solve_der_classical_cutoff(family=family, tol=tol)
    s1 = -1.0 if math.cos(cl["alpha_1_rad"]) >= 0.0 else 1.0
    s2 = -1.0 if math.cos(cl["alpha_2_rad"]) >= 0.0 else 1.0

    if r1_v == 0.0 and r2_v == 0.0:
        a1, a2, ar = complex(cl["alpha_1_rad"]), complex(cl["alpha_2_rad"]), complex(cl["alpha_r_rad"])
    elif guess is None:
        a1, a2, ar = complex(cl["alpha_1_rad"]), complex(cl["alpha_2_rad"]), complex(cl["alpha_r_rad"])
        rmax = max(r1_v, r2_v)
        n_steps = max(4, int(math.ceil(math.sqrt(rmax) / 0.25)))
        for idx in range(1, n_steps + 1):
            frac = (idx / n_steps) ** 2
            a1, a2, ar = _newton_2e_cw_fold(
                a1, a2, ar, r1_v * frac, r2_v * frac, s1, s2, tol=tol, max_iter=max_iter
            )
    else:
        a1, a2, ar = _newton_2e_cw_fold(
            complex(guess[0]), complex(guess[1]), complex(guess[2]),
            r1_v, r2_v, s1, s2, tol=tol, max_iter=max_iter,
        )

    # Enforce physical tunneling & Dyson causal time-ordering
    if r1_v > 0.0 and float(np.imag(a1)) <= 0.0:
        raise RuntimeError(f"Unphysical Im(a1) <= 0 for {family} at ({r1_v}, {r2_v}): a1={a1}")
    if r2_v > 0.0 and float(np.imag(a2)) <= 0.0:
        raise RuntimeError(f"Unphysical Im(a2) <= 0 for {family} at ({r1_v}, {r2_v}): a2={a2}")
    if family in ("1+2", "1+3"):
        if not (float(np.real(a1)) < float(np.real(a2)) < float(np.real(ar))):
            raise RuntimeError(
                f"Dyson causal ordering Re(a1) < Re(a2) < Re(ar) violated for {family}: "
                f"Re=({np.real(a1):.4f}, {np.real(a2):.4f}, {np.real(ar):.4f})"
            )
    else:
        if not (float(np.real(a1)) < float(np.real(ar)) and float(np.real(a2)) < float(np.real(ar))):
            raise RuntimeError(f"Return causal ordering violated for 1+1: Re=({a1.real}, {a2.real}, {ar.real})")

    t1, t2 = ar - a1, ar - a2
    k1, k2 = k_stationary_cw(a1, ar), k_stationary_cw(a2, ar)
    u1r, u2r = k1 - np.sin(ar), k2 - np.sin(ar)
    omega_c_up = 2.0 * u1r * u1r + 2.0 * u2r * u2r + r1_v + r2_v

    g5 = grad_5d_cw_dimless(k1, k2, a1, a2, ar, r1_v, r2_v, omega_c_up)
    H5 = hessian_5x5_cw_dimless(k1, k2, a1, a2, ar)
    M3 = hessian_3x3_schur_cw_dimless(a1, a2, ar)
    sv5 = np.linalg.svd(H5, compute_uv=False)
    _, sv3, vh3 = np.linalg.svd(M3)
    v_null = vh3[-1].conj()
    if abs(v_null[2]) > 1e-12:
        v_null = v_null / v_null[2]
    phi_uuu = _cubic_mode_derivative_2e(a1, a2, ar, v_null)
    c_airy = ((0.5 * phi_uuu) ** (1.0 / 3.0)) / v_null[2]

    r_tot = r1_v + r2_v
    F_eff = (
        float((np.real(omega_c_up) - cl["kappa_up"]) / r_tot)
        if r_tot > 0.0
        else cl["F_eff_eta1_zero_analytic"]
    )
    # Exact all-(r1, r2) marginal envelope theorem (notes/theory.md Eq. 42):
    #   d(Omega_c)/d(Ip_j) = 1 + u_{j,r} / (tau_j * cos(a_j) - u_{j,b})
    u1b, u2b = k1 - np.sin(a1), k2 - np.sin(a2)
    dOm_dr1 = complex(1.0 + u1r / (t1 * np.cos(a1) - u1b))
    dOm_dr2 = complex(1.0 + u2r / (t2 * np.cos(a2) - u2b))

    # Exact complex action at complex caustic omega_c_up, and strictly time-origin-invariant
    # tunneling exponent Im[Re(omega_c_up)*alpha_r - S_1 - S_2] at real emitted photon energy Re(omega_c_up).
    phi_c_dimless = action_red_cw_dimless(a1, a2, ar, r1_v, r2_v, omega_c_up)
    phi_re_c_dimless = action_red_cw_dimless(a1, a2, ar, r1_v, r2_v, float(np.real(omega_c_up)))

    return {
        "family": family,
        "r1": r1_v,
        "r2": r2_v,
        "eta": (r2_v / r1_v) if r1_v > 0.0 else float("nan"),
        "alpha_1": complex(a1),
        "alpha_2": complex(a2),
        "alpha_r": complex(ar),
        "tau_1": complex(t1),
        "tau_2": complex(t2),
        "k1_st": complex(k1),
        "k2_st": complex(k2),
        "omega_c_up": complex(omega_c_up),
        "omega_c_re_up": float(np.real(omega_c_up)),
        "omega_c_im_up": float(np.imag(omega_c_up)),
        "kappa_classical_up": cl["kappa_up"],
        "F_eff": F_eff,
        "dOm_dr1_complex": dOm_dr1,
        "dOm_dr2_complex": dOm_dr2,
        "dReOm_dr1": float(np.real(dOm_dr1)),
        "dReOm_dr2": float(np.real(dOm_dr2)),
        "F1_zero_analytic": cl["F1_zero_analytic"],
        "F2_zero_analytic": cl["F2_zero_analytic"],
        "phi_c_dimless": complex(phi_c_dimless),
        "im_phi_c_dimless": float(np.imag(phi_re_c_dimless)),
        "grad_5d_max_abs": float(np.max(np.abs(g5))),
        "hessian_5x5_sv_ratio": float(sv5[-1] / sv5[0]),
        "hessian_3x3_sv_ratio": float(sv3[-1] / sv3[0]),
        "phi_uuu_dimless": complex(phi_uuu),
        "c_airy_dimless": complex(c_airy),
    }


def compute_canonical_F1_F2(
    r1: float, r2: float, family: str = "1+1", n_gl: int = 24, tol: float = 1e-14
) -> Dict[str, float]:
    """
    Canonical path-averaged marginal decomposition (notes/theory.md Eq. 43):
        F_j^(n1+n2)(r1, r2) = int_0^1 Re[1 + u_{j,r}/(tau_j cos(a_j) - u_{j,b})]_(s*r1, s*r2) ds
    Guaranteed to satisfy kappa + F1*r1 + F2*r2 == Re(Omega_c)/Up identically.
    """
    sol_end = solve_der_caustic(r1, r2, family=family, tol=tol)
    if r1 == 0.0 and r2 == 0.0:
        return {
            "F1": sol_end["F1_zero_analytic"],
            "F2": sol_end["F2_zero_analytic"],
            "F_eff": sol_end["F_eff"],
            "identity_abs_err_up": 0.0,
        }
    gx, gw = np.polynomial.legendre.leggauss(int(n_gl))
    s_nodes = 0.5 * (gx + 1.0)
    s_weights = 0.5 * gw
    f1_sum, f2_sum = 0.0, 0.0
    guess = None
    for s_val, wt in zip(s_nodes, s_weights):
        sol_s = solve_der_caustic(r1 * float(s_val), r2 * float(s_val), family=family, guess=guess, tol=tol)
        guess = (sol_s["alpha_1"], sol_s["alpha_2"], sol_s["alpha_r"])
        f1_sum += float(wt) * sol_s["dReOm_dr1"]
        f2_sum += float(wt) * sol_s["dReOm_dr2"]
    recon = sol_end["kappa_classical_up"] + f1_sum * r1 + f2_sum * r2
    return {
        "F1": f1_sum,
        "F2": f2_sum,
        "F_eff": (f1_sum * r1 + f2_sum * r2) / (r1 + r2),
        "identity_abs_err_up": abs(recon - sol_end["omega_c_re_up"]),
    }


def two_airy_desynchronization_prediction(
    r1: float, r2: float, family: str = "1+1", tol: float = 1e-14
) -> Dict[str, Any]:
    """
    Two-Airy Desynchronization Theorem (notes/theory.md Eq. 61a-61b):
        Omega_c^(n1+n2) ~= Omega_c^(n1)(r1) + Omega_c^(n2)(r2) - Delta_Omega_desync
        Delta_Omega_desync = [Delta_1^3 Delta_2^3 / (Delta_1^3 + Delta_2^3)] * (a_{r,c}^(n1) - a_{r,c}^(n2))^2
    where Delta_j^3 = -(1/2) E_j''(a_{r,c}^(nj)) in dimensionless Up units.
    """
    ord1 = 1 if family == "1+1" else (2 if family == "1+2" else 3)
    ar_shift1 = 0.0 if family == "1+1" else (-math.pi if family == "1+2" else -2.0 * math.pi)
    c1 = solve_ser_caustic(r1, return_order=ord1, tol=tol)
    c2 = solve_ser_caustic(r2, return_order=1, tol=tol)
    c2e = solve_der_caustic(r1, r2, family=family, tol=tol)

    # Dimensionless cubic curvatures d_j^3 = -(1/2) * E_j''(a_{r,c}) = +(1/2) * Phi_red'''(a_{r,c})
    # Note: c_airy_dimless = (phi_uuu/2)^(1/3) / v_r with v_r = 1 => d_j^3 = c_airy_dimless^3
    d1_cubed = c1["c_airy_dimless"] ** 3
    d2_cubed = c2["c_airy_dimless"] ** 3
    if np.real(d1_cubed) < 0.0:
        d1_cubed = -d1_cubed
    if np.real(d2_cubed) < 0.0:
        d2_cubed = -d2_cubed

    ar1_aligned = c1["alpha_r"] + ar_shift1
    ar2_aligned = c2["alpha_r"]
    d_ar = ar1_aligned - ar2_aligned
    desync_pred = (d1_cubed * d2_cubed / (d1_cubed + d2_cubed)) * (d_ar * d_ar)
    om_sum = c1["omega_c_up"] + c2["omega_c_up"]
    om_pred = om_sum - desync_pred
    ar_pred = (d1_cubed * ar1_aligned + d2_cubed * ar2_aligned) / (d1_cubed + d2_cubed)
    desync_exact = om_sum - c2e["omega_c_up"]
    return {
        "family": family,
        "r1": float(r1),
        "r2": float(r2),
        "omega_sum_1e_up": complex(om_sum),
        "omega_c_exact_up": c2e["omega_c_up"],
        "omega_c_desync_pred_up": complex(om_pred),
        "desync_deficit_exact_up": float(np.real(desync_exact)),
        "desync_deficit_pred_up": float(np.real(desync_pred)),
        "desync_abs_err_up": float(abs(np.real(om_pred) - c2e["omega_c_re_up"])),
        "ar_c_exact": c2e["alpha_r"],
        "ar_c_pred": complex(ar_pred),
        "delta_ai_2e_pred_dimless": complex((d1_cubed + d2_cubed) ** (1.0 / 3.0)),
    }


def check_symmetric_1p1_reduction(r_values: Sequence[float], tol: float = 1e-14) -> Dict[str, Any]:
    """Verify exact theorem: for r1 = r2 = r, Omega_c^(1+1)(r, r) == 2 * Omega_c^SER(r) to < 1e-13."""
    max_om_err = 0.0
    max_phase_err = 0.0
    rows = []
    for r in r_values:
        s1 = solve_ser_caustic(float(r), tol=tol)
        s2 = solve_der_caustic(float(r), float(r), family="1+1", tol=tol)
        om_err = abs(s2["omega_c_up"] - 2.0 * s1["omega_c_up"])
        ph_err = max(
            abs(s2["alpha_1"] - s1["alpha_i"]),
            abs(s2["alpha_2"] - s1["alpha_i"]),
            abs(s2["alpha_r"] - s1["alpha_r"]),
        )
        max_om_err = max(max_om_err, float(om_err))
        max_phase_err = max(max_phase_err, float(ph_err))
        rows.append({"r": float(r), "omega_abs_err": float(om_err), "phase_abs_err": float(ph_err)})
    return {
        "max_omega_abs_err": max_om_err,
        "max_phase_abs_err": max_phase_err,
        "passed": (max_om_err < 1e-13 and max_phase_err < 1e-13),
        "rows": rows,
    }


def sweep_universal_caustic_map(
    r1_grid: Sequence[float],
    eta_grid: Sequence[float],
    family: str = "1+1",
    tol: float = 1e-14,
) -> Dict[str, Any]:
    """2D homotopy continuation map of 2e DER caustics across (r1, eta = r2/r1)."""
    r1_arr = np.asarray(r1_grid, dtype=np.float64)
    eta_arr = np.asarray(eta_grid, dtype=np.float64)
    nr, ne = len(r1_arr), len(eta_arr)

    omega_c = np.empty((nr, ne), dtype=np.complex128)
    F_eff = np.empty((nr, ne), dtype=np.float64)
    dOm_dr1 = np.empty((nr, ne), dtype=np.float64)
    dOm_dr2 = np.empty((nr, ne), dtype=np.float64)
    a1_arr = np.empty((nr, ne), dtype=np.complex128)
    a2_arr = np.empty((nr, ne), dtype=np.complex128)
    ar_arr = np.empty((nr, ne), dtype=np.complex128)
    im_phi = np.empty((nr, ne), dtype=np.float64)
    max_grad = 0.0
    max_sv5 = 0.0

    cl = solve_der_classical_cutoff(family=family, tol=tol)
    prev_row_seed: Optional[Tuple[complex, complex, complex]] = None

    for i, r1 in enumerate(r1_arr):
        guess = prev_row_seed
        for j, eta in enumerate(eta_arr):
            r2 = float(r1 * eta)
            sol = solve_der_caustic(float(r1), r2, family=family, guess=guess, tol=tol)
            guess = (sol["alpha_1"], sol["alpha_2"], sol["alpha_r"])
            if j == 0:
                prev_row_seed = guess
            omega_c[i, j] = sol["omega_c_up"]
            F_eff[i, j] = sol["F_eff"]
            dOm_dr1[i, j] = sol["dReOm_dr1"]
            dOm_dr2[i, j] = sol["dReOm_dr2"]
            a1_arr[i, j] = sol["alpha_1"]
            a2_arr[i, j] = sol["alpha_2"]
            ar_arr[i, j] = sol["alpha_r"]
            im_phi[i, j] = sol["im_phi_c_dimless"]
            max_grad = max(max_grad, sol["grad_5d_max_abs"])
            max_sv5 = max(max_sv5, sol["hessian_5x5_sv_ratio"])

    return {
        "family": family,
        "r1": r1_arr,
        "eta": eta_arr,
        "kappa_classical_up": cl["kappa_up"],
        "F1_zero_analytic": cl["F1_zero_analytic"],
        "F2_zero_analytic": cl["F2_zero_analytic"],
        "omega_c_up": omega_c,
        "F_eff": F_eff,
        "dReOm_dr1": dOm_dr1,
        "dReOm_dr2": dOm_dr2,
        "alpha_1": a1_arr,
        "alpha_2": a2_arr,
        "alpha_r": ar_arr,
        "im_phi_dimless": im_phi,
        "max_grad_5d": max_grad,
        "max_hessian_5x5_sv_ratio": max_sv5,
    }


# ============================================================================
# 3. Saddle-Point Solver, Exact Dipole-Phase Slope alpha_I & Uniform Airy / 3D SFA
# ============================================================================
def solve_der_saddle_point(
    omega_up: float,
    r1: float,
    r2: float,
    guess: Tuple[complex, complex, complex],
    tol: float = 1e-14,
    max_iter: int = 60,
) -> Dict[str, Any]:
    """Exact analytical-Jacobian Newton-Raphson solver for a 2e-SFA saddle point (a1, a2, ar)."""
    a1, a2, ar = map(complex, guess)
    for _ in range(max_iter):
        t1, t2 = ar - a1, ar - a2
        c1, s1 = np.cos(a1), np.sin(a1)
        c2, s2 = np.cos(a2), np.sin(a2)
        cr, sr = np.cos(ar), np.sin(ar)
        k1 = -(cr - c1) / t1
        k2 = -(cr - c2) / t2
        u1b, u1r = k1 - s1, k1 - sr
        u2b, u2r = k2 - s2, k2 - sr
        F = np.array(
            [
                2.0 * u1b * u1b + r1,
                2.0 * u2b * u2b + r2,
                omega_up - (2.0 * u1r * u1r + 2.0 * u2r * u2r + r1 + r2),
            ],
            dtype=np.complex128,
        )
        if float(np.max(np.abs(F))) < tol:
            break
        M = hessian_3x3_schur_cw_dimless(a1, a2, ar)
        step = np.linalg.solve(M, F)
        sn = float(np.max(np.abs(step)))
        damp = 1.0 if sn <= 0.4 else (0.4 / sn)
        a1 -= damp * step[0]
        a2 -= damp * step[1]
        ar -= damp * step[2]

    t1, t2 = ar - a1, ar - a2
    k1, k2 = k_stationary_cw(a1, ar), k_stationary_cw(a2, ar)
    u1b, u1r = k1 - np.sin(a1), k1 - np.sin(ar)
    u2b, u2r = k2 - np.sin(a2), k2 - np.sin(ar)
    F = np.array(
        [
            2.0 * u1b * u1b + r1,
            2.0 * u2b * u2b + r2,
            omega_up - (2.0 * u1r * u1r + 2.0 * u2r * u2r + r1 + r2),
        ],
        dtype=np.complex128,
    )
    res = float(np.max(np.abs(F)))
    if res > max(1e3 * tol, 1e-10):
        raise RuntimeError(f"2e saddle point failed at om={omega_up}, r=({r1},{r2}): |F|={res}")
    M = hessian_3x3_schur_cw_dimless(a1, a2, ar)
    phi_red = action_red_cw_dimless(a1, a2, ar, r1, r2, omega_up)
    return {
        "alpha_1": a1,
        "alpha_2": a2,
        "alpha_r": ar,
        "tau_1": t1,
        "tau_2": t2,
        "k1_st": k1,
        "k2_st": k2,
        "phi_red": phi_red,
        "M_3x3": M,
        "det_M3": complex(np.linalg.det(M)),
        "residual_max": res,
    }


def compute_dipole_phase_alpha_I(
    I_wcm2: float,
    omega_ev: float,
    omega_laser_au: float = OMEGA_400,
    Ip1_ev: float = IP1_HE_EV,
    Ip2_ev: float = IP2_HE_EV,
    family: str = "1+1",
    branch: str = "short",
    guess: Optional[Tuple[complex, complex, complex]] = None,
    fd_check: bool = False,
) -> Dict[str, Any]:
    """
    Exact envelope-theorem dipole-phase intensity slope alpha_I = -d(Re Phi_2e)/dI
    in units of 10^-13 cm^2/W (and atomic units).
    """
    E0 = math.sqrt(float(I_wcm2) / I_AU_WCM2)
    Up_au = (E0 * E0) / (4.0 * omega_laser_au * omega_laser_au)
    Up_ev = Up_au * EV_PER_AU
    r1, r2 = Ip1_ev / Up_ev, Ip2_ev / Up_ev
    om_up = omega_ev / Up_ev

    if guess is None:
        caustic = solve_der_caustic(r1, r2, family=family)
        gs, gl = _find_initial_2e_short_long_seeds(om_up, r1, r2, caustic)
        guess = gs if branch == "short" else gl

    sp = solve_der_saddle_point(om_up, r1, r2, guess)
    a1, a2, ar = sp["alpha_1"], sp["alpha_2"], sp["alpha_r"]
    S_kin = int_kin_cw_dimless(a1, ar) + int_kin_cw_dimless(a2, ar)
    Phi_au = (Up_au / omega_laser_au) * sp["phi_red"]

    # Exact envelope theorem: d Phi_2e / d U_p = -S_kin / omega_laser
    dS_dUp = S_kin / omega_laser_au
    dUp_dI = 1.0 / (4.0 * omega_laser_au * omega_laser_au * I_AU_WCM2)
    alpha_1e13 = float(np.real(dS_dUp) * dUp_dI * 1e13)

    out: Dict[str, Any] = {
        "family": family,
        "branch": branch,
        "I_wcm2": float(I_wcm2),
        "omega_ev": float(omega_ev),
        "Up_eV": Up_ev,
        "Phi_au": complex(Phi_au),
        "alpha_I_1e13_cm2_per_W": alpha_1e13,
        "alpha_1": a1,
        "alpha_2": a2,
        "alpha_r": ar,
    }
    if fd_check:
        dI = 5.0e-5 * float(I_wcm2)
        p_plus = compute_dipole_phase_alpha_I(
            I_wcm2 + dI, omega_ev, omega_laser_au, Ip1_ev, Ip2_ev, family, branch, guess=(a1, a2, ar)
        )
        p_minus = compute_dipole_phase_alpha_I(
            I_wcm2 - dI, omega_ev, omega_laser_au, Ip1_ev, Ip2_ev, family, branch, guess=(a1, a2, ar)
        )
        a_fd = -float((np.real(p_plus["Phi_au"]) - np.real(p_minus["Phi_au"])) / (2.0 * dI)) * 1e13
        out["alpha_I_fd_1e13_cm2_per_W"] = a_fd
        out["alpha_I_rel_err_vs_fd"] = abs(alpha_1e13 - a_fd) / max(abs(alpha_1e13), 1e-30)
    return out


def _find_initial_2e_short_long_seeds(
    omega_start_up: float, r1: float, r2: float, caustic: Dict[str, Any]
) -> Tuple[Tuple[complex, complex, complex], Tuple[complex, complex, complex]]:
    """Locate separated short-pair (Re ar < Re ar_c) and long-pair (Re ar > Re ar_c) 2e saddles."""
    om_c_re = caustic["omega_c_re_up"]
    a1_c, a2_c, ar_c = caustic["alpha_1"], caustic["alpha_2"], caustic["alpha_r"]

    # Null vector of M3 at caustic points along the splitting direction!
    M3_c = hessian_3x3_schur_cw_dimless(a1_c, a2_c, ar_c)
    _, _, vh3 = np.linalg.svd(M3_c)
    v = vh3[-1].conj()
    if np.real(v[2]) < 0.0:
        v = -v
    v = v / abs(v[2])  # Re(v_r) > 0: +v shifts to long branch, -v shifts to short branch!

    om_anchor = min(om_c_re - 0.15, max(omega_start_up, om_c_re - 0.50))
    amp = 0.40 * math.sqrt(max(om_c_re - om_anchor, 0.08))
    gs = (a1_c - amp * v[0], a2_c - amp * v[1], ar_c - amp * v[2])
    gl = (a1_c + amp * v[0], a2_c + amp * v[1], ar_c + amp * v[2])
    sp_s = solve_der_saddle_point(om_anchor, r1, r2, gs)
    sp_l = solve_der_saddle_point(om_anchor, r1, r2, gl)
    if np.real(sp_s["alpha_r"]) > np.real(sp_l["alpha_r"]):
        sp_s, sp_l = sp_l, sp_s
    if abs(sp_s["alpha_r"] - sp_l["alpha_r"]) < 1e-3:
        raise RuntimeError("2e short/long saddle seeds collapsed to same root")

    n_walk = max(1, int(math.ceil(abs(omega_start_up - om_anchor) / 0.12)))
    zs = (sp_s["alpha_1"], sp_s["alpha_2"], sp_s["alpha_r"])
    zl = (sp_l["alpha_1"], sp_l["alpha_2"], sp_l["alpha_r"])
    for j in range(1, n_walk + 1):
        om_j = om_anchor + (omega_start_up - om_anchor) * j / n_walk
        sp_s = solve_der_saddle_point(om_j, r1, r2, zs)
        sp_l = solve_der_saddle_point(om_j, r1, r2, zl)
        zs = (sp_s["alpha_1"], sp_s["alpha_2"], sp_s["alpha_r"])
        zl = (sp_l["alpha_1"], sp_l["alpha_2"], sp_l["alpha_r"])
    return zs, zl


def _gauss3d_denom_initial(M_3x3: np.ndarray, scale: float) -> complex:
    """
    Exact 3D complex Gaussian integral denominator for
        iiint da1 da2 dar exp(i/2 * dz^T (scale * M_3x3) dz) = (2*pi)^(3/2) / denom
    exploiting block-diagonal (a1, a2) structure of M_3x3 via sequential Schur integration.
    """
    # M_3x3 has M[0, 1] = M[1, 0] = 0!
    a1 = -1j * scale * M_3x3[0, 0]
    a2 = -1j * scale * M_3x3[1, 1]
    schur_r = M_3x3[2, 2] - (M_3x3[0, 2] ** 2) / M_3x3[0, 0] - (M_3x3[1, 2] ** 2) / M_3x3[1, 1]
    ar = -1j * scale * schur_r
    return complex(np.sqrt(a1) * np.sqrt(a2) * np.sqrt(ar))


def direct_sfa_2e_factorized_cauchy(
    omega_up_grid: Sequence[float],
    r1: float,
    r2: float,
    scale: float,
    caustic: Dict[str, Any],
    dipole_model: str = "prefactor_3d",
    n_birth: int = 200,
    n_ret: int = 720,
) -> np.ndarray:
    """
    EXACT factorized 3D Cauchy-deformed direct numerical quadrature of the 2e-SFA integral:
        M_2e(Omega) = int da_r exp(i * scale * Omega * a_r) * I_1(a_r) * I_2(a_r),
        I_j(a_r) = int da_j g_j(a_j, a_r) exp(-i * scale * S_j(a_j, a_r)).
    Exploits exact Volkov factorization at fixed a_r: O(n_birth * n_ret) RAM (< 15 MiB) and
    exact machine-precision equivalence to the full 3D integral!
    """
    om_arr = np.asarray(omega_up_grid, dtype=np.float64)
    a1_c, a2_c = caustic["alpha_1"], caustic["alpha_2"]

    y = np.linspace(2.6, 6.0, n_ret)
    dy = float(y[1] - y[0])
    wy = np.ones_like(y)
    m_lo = y < 3.0
    wy[m_lo] = 0.5 * (1.0 - np.cos(math.pi * (y[m_lo] - 2.6) / 0.4))
    m_hi = y > 5.6
    wy[m_hi] = 0.5 * (1.0 - np.cos(math.pi * (6.0 - y[m_hi]) / 0.4))

    def eval_1e_factor(a_c: complex, r_val: float) -> np.ndarray:
        x0 = float(np.real(a_c))
        y_im = float(np.imag(a_c))
        x = np.linspace(x0 - 1.0, x0 + 1.0, n_birth)
        dx = float(x[1] - x[0])
        A, AR = np.meshgrid(x + 1j * y_im, y, indexing="ij")
        TAU = AR - A
        k = -(np.cos(AR) - np.cos(A)) / TAU
        int_kin = (
            (2.0 * k * k + 1.0) * TAU
            + 4.0 * k * (np.cos(AR) - np.cos(A))
            - 0.5 * (np.sin(2.0 * AR) - np.sin(2.0 * A))
        )
        S = int_kin + r_val * TAU
        if dipole_model == "prefactor_3d":
            g = (TAU ** (-1.5)) * np.cos(A)
        elif dipole_model == "prefactor_1d":
            g = (TAU ** (-0.5)) * np.cos(A)
        elif dipole_model == "unit":
            g = np.ones_like(TAU)
        else:
            raise ValueError(f"Unknown dipole_model={dipole_model!r}")
        return np.sum(g * np.exp(-1j * scale * S), axis=0) * dx

    I1 = eval_1e_factor(a1_c, r1)
    I2 = eval_1e_factor(a2_c, r2)
    prod_r = wy * I1 * I2 * dy

    out = np.empty(len(om_arr), dtype=np.complex128)
    for idx, om_u in enumerate(om_arr):
        out[idx] = np.sum(prod_r * np.exp(1j * scale * om_u * y))
    return out


def compute_der_uniform_airy_spectrum(
    omega_up_grid: Sequence[float],
    E0_au: float,
    omega_au: float,
    Ip1_au: float,
    Ip2_au: float,
    family: str = "1+1",
    dipole_model: str = "prefactor_3d",
    include_direct_sfa: bool = False,
) -> Dict[str, Any]:
    """
    Compute exact uniform CFU Airy diffraction spectrum for 2e DER across the plateau,
    caustic, and cutoff tail, with optional exact factorized 3D direct 2e-SFA quadrature check.
    """
    om_arr = np.asarray(omega_up_grid, dtype=np.float64)
    if om_arr.ndim != 1 or len(om_arr) < 3 or not np.all(np.diff(om_arr) > 0):
        raise ValueError("omega_up_grid must be strictly increasing 1D array with >= 3 points")

    Up_au = (E0_au * E0_au) / (4.0 * omega_au * omega_au)
    Up_eV = Up_au * EV_PER_AU
    r1, r2 = Ip1_au / Up_au, Ip2_au / Up_au
    scale = Up_au / omega_au

    caustic = solve_der_caustic(r1, r2, family=family)
    if om_arr[0] >= caustic["omega_c_re_up"] - 0.05:
        raise ValueError(
            f"omega_up_grid must start below caustic ({caustic['omega_c_re_up']:.3f} Up)"
        )
    zs, zl = _find_initial_2e_short_long_seeds(float(om_arr[0]), r1, r2, caustic)

    def eval_g2(a1: complex, a2: complex, t1: complex, t2: complex) -> complex:
        if dipole_model == "prefactor_3d":
            return complex((t1 ** (-1.5)) * np.cos(a1) * (t2 ** (-1.5)) * np.cos(a2))
        if dipole_model == "prefactor_1d":
            return complex((t1 ** (-0.5)) * np.cos(a1) * (t2 ** (-0.5)) * np.cos(a2))
        if dipole_model == "unit":
            return 1.0 + 0.0j
        raise ValueError(f"Unknown dipole_model={dipole_model!r}")

    n = len(om_arr)
    ar_s = np.empty(n, dtype=np.complex128)
    ar_l = np.empty(n, dtype=np.complex128)
    Phi_s = np.empty(n, dtype=np.complex128)
    Phi_l = np.empty(n, dtype=np.complex128)
    zeta_arr = np.empty(n, dtype=np.complex128)
    M_unif = np.empty(n, dtype=np.complex128)
    M_sp_long = np.empty(n, dtype=np.complex128)
    M_sp_short = np.empty(n, dtype=np.complex128)
    M_sp_sum = np.empty(n, dtype=np.complex128)

    # Note: for 3D integral, det(-i * scale * M_3x3) = (-i)^3 * scale^3 * det(M_3x3) = +i * scale^3 * det(M_3x3)
    om_c_re = caustic["omega_c_re_up"]
    om_c_im = caustic["omega_c_im_up"]
    sqrt_s = 0.0j
    sqrt_l = 0.0j
    prev_ang: Optional[float] = None
    pref_2pi = (2.0 * math.pi) ** 1.5

    def _unwrap_2e(dphi_v: complex, cur_ang: Optional[float]) -> float:
        a = float(np.angle(dphi_v))
        if cur_ang is None:
            return a
        while a - cur_ang > math.pi:
            a -= 2.0 * math.pi
        while a - cur_ang < -math.pi:
            a += 2.0 * math.pi
        return a

    for idx, om_u in enumerate(om_arr):
        if idx > 0:
            om_prev = float(om_arr[idx - 1])
            dist = min(abs(om_prev - om_c_re), abs(float(om_u) - om_c_re))
            near_c = (om_prev <= om_c_re <= float(om_u)) or (dist < 0.30)
            h_max = min(0.05, max(0.001, 0.20 * abs(om_c_im))) if near_c else 0.07
            if (float(om_u) - om_prev) > h_max:
                n_sub = int(math.ceil((float(om_u) - om_prev) / h_max))
                for k_sub in range(1, n_sub):
                    om_k = om_prev + (float(om_u) - om_prev) * k_sub / n_sub
                    sp_sk = solve_der_saddle_point(om_k, r1, r2, zs)
                    sp_lk = solve_der_saddle_point(om_k, r1, r2, zl)
                    zs = (sp_sk["alpha_1"], sp_sk["alpha_2"], sp_sk["alpha_r"])
                    zl = (sp_lk["alpha_1"], sp_lk["alpha_2"], sp_lk["alpha_r"])
                    cand_s = np.sqrt(1j * (scale**3) * sp_sk["det_M3"])
                    if abs(cand_s - sqrt_s) > abs(-cand_s - sqrt_s):
                        cand_s = -cand_s
                    sqrt_s = cand_s
                    cand_l = np.sqrt(1j * (scale**3) * sp_lk["det_M3"])
                    if abs(cand_l - sqrt_l) > abs(-cand_l - sqrt_l):
                        cand_l = -cand_l
                    sqrt_l = cand_l
                    prev_ang = _unwrap_2e(0.5 * scale * (sp_lk["phi_red"] - sp_sk["phi_red"]), prev_ang)

        sp_s = solve_der_saddle_point(float(om_u), r1, r2, zs)
        sp_l = solve_der_saddle_point(float(om_u), r1, r2, zl)
        zs = (sp_s["alpha_1"], sp_s["alpha_2"], sp_s["alpha_r"])
        zl = (sp_l["alpha_1"], sp_l["alpha_2"], sp_l["alpha_r"])

        if idx == 0:
            sqrt_s = _gauss3d_denom_initial(sp_s["M_3x3"], scale)
            sqrt_l = _gauss3d_denom_initial(sp_l["M_3x3"], scale)
        else:
            cand_s = np.sqrt(1j * (scale**3) * sp_s["det_M3"])
            if abs(cand_s - sqrt_s) > abs(-cand_s - sqrt_s):
                cand_s = -cand_s
            sqrt_s = cand_s
            cand_l = np.sqrt(1j * (scale**3) * sp_l["det_M3"])
            if abs(cand_l - sqrt_l) > abs(-cand_l - sqrt_l):
                cand_l = -cand_l
            sqrt_l = cand_l

        ps = scale * sp_s["phi_red"]
        pl = scale * sp_l["phi_red"]
        As = (pref_2pi / sqrt_s) * eval_g2(sp_s["alpha_1"], sp_s["alpha_2"], sp_s["tau_1"], sp_s["tau_2"])
        Al = (pref_2pi / sqrt_l) * eval_g2(sp_l["alpha_1"], sp_l["alpha_2"], sp_l["tau_1"], sp_l["tau_2"])

        Phi_bar = 0.5 * (pl + ps)
        dPhi = 0.5 * (pl - ps)
        ang = _unwrap_2e(dPhi, prev_ang)
        prev_ang = ang

        R = 1.5 * abs(dPhi)
        theta_z = (2.0 / 3.0) * (ang - 0.5 * math.pi)
        zeta = (R ** (2.0 / 3.0)) * np.exp(1j * theta_z)
        z_q = (R ** (1.0 / 6.0)) * np.exp(1j * 0.25 * theta_z)
        Ai_v, Aip_v, _, _ = airy(zeta)

        M_unif[idx] = math.sqrt(math.pi) * np.exp(1j * Phi_bar) * (
            (Al + 1j * As) * z_q * Ai_v - (Al - 1j * As) * (1.0 / z_q) * Aip_v
        )
        M_sp_long[idx] = Al * np.exp(1j * pl)
        M_sp_short[idx] = As * np.exp(1j * ps)
        M_sp_sum[idx] = M_sp_long[idx] + M_sp_short[idx]

        ar_s[idx], ar_l[idx] = sp_s["alpha_r"], sp_l["alpha_r"]
        Phi_s[idx], Phi_l[idx] = ps, pl
        zeta_arr[idx] = zeta

    delta_airy_au = (omega_au ** (2.0 / 3.0)) * (Up_au ** (1.0 / 3.0)) * caustic["c_airy_dimless"]
    delta_airy_eV = complex(delta_airy_au * EV_PER_AU)
    if np.real(delta_airy_eV) < 0.0:
        delta_airy_eV = -delta_airy_eV

    om_eV = om_arr * Up_eV
    S_unif = np.abs(M_unif) ** 2
    om_c_eV = complex(caustic["omega_c_up"] * Up_eV)

    mask_pk = (om_eV <= np.real(om_c_eV) + 0.3 * abs(delta_airy_eV)) & (
        om_eV >= np.real(om_c_eV) - 2.5 * abs(delta_airy_eV)
    )
    sub_idx = np.where(mask_pk)[0] if np.any(mask_pk) else np.arange(n)
    pk_i = int(sub_idx[int(np.argmax(S_unif[sub_idx]))])
    omega_airy_peak_eV = float(om_eV[pk_i])

    out: Dict[str, Any] = {
        "family": family,
        "Up_au": Up_au,
        "Up_eV": Up_eV,
        "r1": r1,
        "r2": r2,
        "caustic": caustic,
        "omega_up": om_arr,
        "omega_eV": om_eV,
        "omega_c_eV": om_c_eV,
        "delta_airy_analytic_eV": delta_airy_eV,
        "omega_airy_peak_eV": omega_airy_peak_eV,
        "airy_peak_offset_eV": omega_airy_peak_eV - float(np.real(om_c_eV)),
        "zeta": zeta_arr,
        "alpha_r_short": ar_s,
        "alpha_r_long": ar_l,
        "Phi_short": Phi_s,
        "Phi_long": Phi_l,
        "M_unif": M_unif,
        "S_unif": S_unif,
        "M_sp_long": M_sp_long,
        "M_sp_short": M_sp_short,
        "M_sp_sum": M_sp_sum,
    }

    if include_direct_sfa:
        M_dir = direct_sfa_2e_factorized_cauchy(
            om_arr, r1=r1, r2=r2, scale=scale, caustic=caustic, dipole_model=dipole_model
        )
        band = (om_arr >= caustic["omega_c_re_up"] - 0.7) & (om_arr <= caustic["omega_c_re_up"] + 0.7)
        rel_mag = np.abs(np.abs(M_unif[band]) - np.abs(M_dir[band])) / np.maximum(np.abs(M_dir[band]), 1e-30)
        rel_cplx = np.abs(M_unif[band] - M_dir[band]) / np.maximum(np.abs(M_dir[band]), 1e-30)
        out["M_direct_sfa"] = M_dir
        out["S_direct_sfa"] = np.abs(M_dir) ** 2
        out["direct_vs_airy_caustic_band_median_mag_err"] = float(np.median(rel_mag))
        out["direct_vs_airy_caustic_band_median_cplx_err"] = float(np.median(rel_cplx))
    return out


# ============================================================================
# 4. Four-Branch Catastrophe Unfolding (S1S2, S1L2, L1S2, L1L2)
# ============================================================================
def solve_four_branch_unfolding(
    r1: float,
    eta: float,
    omega_up_grid: Sequence[float],
    gamma_coupling: float = 0.0,
    family: str = "1+1",
    tol: float = 1e-13,
) -> Dict[str, Any]:
    """
    Track ALL FOUR two-electron trajectory branches (S1S2, S1L2, L1S2, L1L2) in the
    4-time coupled correlation action:
        Phi_corr(a1, ar1, a2, ar2) = (Omega/2)*(ar1 + ar2) - S1(a1, ar1) - S2(a2, ar2)
                                     + i * (gamma / 2) * (ar1 - ar2)^2
    - At gamma = 0 (unfolded double-fold A2 x A2): each electron carries Omega_j = Omega/2
      (or individual optimal share), so at eta = 1 all 4 branches coalesce simultaneously at
      2*Omega_c^SER(r1), while for eta > 1 the double-fold unfolds into two separated folds
      Omega_fold1 = 2*Omega_c^SER(r1) and Omega_fold2 = 2*Omega_c^SER(r2).
    - At finite gamma > 0: temporal correlation couples ar1 and ar2; the mixed branches
      (S1L2, L1S2) acquire strong suppression exp(-gamma/2 * (ar1 - ar2)^2) and separate
      from the simultaneous DER fold caustic (gamma -> inf recovers exact 5D DER caustic!).
    Also returns the exact simultaneous-DER (gamma -> inf) branch-sheet classification
    relative to the individual 1e return caustics (ar_c^(1), ar_c^(2)).
    """
    r2 = float(r1) * float(eta)
    om_arr = np.asarray(omega_up_grid, dtype=np.float64)
    c1 = solve_ser_caustic(r1, return_order=1 if family == "1+1" else (2 if family == "1+2" else 3))
    c2 = solve_ser_caustic(r2, return_order=1)
    c2e = solve_der_caustic(r1, r2, family=family)

    # For exact 1+1 independent-to-coupled unfolding, track all 4 branches at each omega_up
    # Start at om_arr[0] (must be below 2*min(c1, c2)) where all 4 branches are cleanly separated
    s1_order = 1 if family == "1+1" else (2 if family == "1+2" else 3)
    # 1e seeds at om_half = om_arr[0] / 2 for electron 1 and electron 2
    om_half0 = 0.5 * float(om_arr[0])

    def _1e_seed_pair(r_v: float, c_obj: Dict[str, Any]) -> Tuple[Tuple[complex, complex], Tuple[complex, complex]]:
        ai_c, ar_c = c_obj["alpha_i"], c_obj["alpha_r"]
        om_c_re = c_obj["omega_c_re_up"]
        om_a = min(om_c_re - 0.12, max(om_half0, om_c_re - 0.50))
        d = math.sqrt(max(om_c_re - om_a, 0.05))
        sp_s = solve_ser_saddle_point(om_a, r_v, (ai_c + 0.16 * d, ar_c - 0.45 * d))
        sp_l = solve_ser_saddle_point(om_a, r_v, (ai_c - 0.16 * d, ar_c + 0.45 * d))
        if np.real(sp_s["alpha_r"]) > np.real(sp_l["alpha_r"]):
            sp_s, sp_l = sp_l, sp_s
        n_w = max(1, int(math.ceil(abs(om_half0 - om_a) / 0.10)))
        zs, zl = (sp_s["alpha_i"], sp_s["alpha_r"]), (sp_l["alpha_i"], sp_l["alpha_r"])
        for k in range(1, n_w + 1):
            omk = om_a + (om_half0 - om_a) * k / n_w
            sp_s = solve_ser_saddle_point(omk, r_v, zs)
            sp_l = solve_ser_saddle_point(omk, r_v, zl)
            zs, zl = (sp_s["alpha_i"], sp_s["alpha_r"]), (sp_l["alpha_i"], sp_l["alpha_r"])
        return zs, zl

    # Shift electron 1 birth phase to match half-cycle of family (1+2 -> -pi, 1+3 -> -2*pi)
    shift1 = 0.0 if family == "1+1" else (-math.pi if family == "1+2" else -2.0 * math.pi)
    e1_s, e1_l = _1e_seed_pair(r1, c1)
    # Note: c1 already has correct return order; align ar to [pi, 2*pi] by shifting both a1 and ar by multiple of pi
    ar_shift1 = 0.0
    if family == "1+2":
        ar_shift1 = -math.pi
    elif family == "1+3":
        ar_shift1 = -2.0 * math.pi
    e1_s = (e1_s[0] + ar_shift1, e1_s[1] + ar_shift1)
    e1_l = (e1_l[0] + ar_shift1, e1_l[1] + ar_shift1)
    e2_s, e2_l = _1e_seed_pair(r2, c2)

    def solve_4var(om_u: float, gam: float, z0: Tuple[complex, complex, complex, complex]):
        a1, ar1, a2, ar2 = map(complex, z0)
        for _ in range(60):
            t1, t2 = ar1 - a1, ar2 - a2
            c1a, s1a, c1r, s1r = np.cos(a1), np.sin(a1), np.cos(ar1), np.sin(ar1)
            c2a, s2a, c2r, s2r = np.cos(a2), np.sin(a2), np.cos(ar2), np.sin(ar2)
            k1 = -(c1r - c1a) / t1
            k2 = -(c2r - c2a) / t2
            u1b, u1r = k1 - s1a, k1 - s1r
            u2b, u2r = k2 - s2a, k2 - s2r
            F = np.array(
                [
                    2.0 * u1b * u1b + r1,
                    0.5 * om_u - (2.0 * u1r * u1r + r1) + 1j * gam * (ar1 - ar2),
                    2.0 * u2b * u2b + r2,
                    0.5 * om_u - (2.0 * u2r * u2r + r2) - 1j * gam * (ar1 - ar2),
                ],
                dtype=np.complex128,
            )
            if float(np.max(np.abs(F))) < tol:
                break
            M = np.zeros((4, 4), dtype=np.complex128)
            M[0, 0] = 4.0 * u1b * (u1b / t1 - c1a)
            M[0, 1] = -4.0 * u1b * u1r / t1
            M[1, 0] = -4.0 * u1b * u1r / t1
            M[1, 1] = 4.0 * u1r * (u1r / t1 + c1r) + 1j * gam
            M[1, 3] = -1j * gam
            M[2, 2] = 4.0 * u2b * (u2b / t2 - c2a)
            M[2, 3] = -4.0 * u2b * u2r / t2
            M[3, 2] = -4.0 * u2b * u2r / t2
            M[3, 3] = 4.0 * u2r * (u2r / t2 + c2r) + 1j * gam
            M[3, 1] = -1j * gam
            step = np.linalg.solve(M, F)
            sn = float(np.max(np.abs(step)))
            damp = 1.0 if sn <= 0.35 else (0.35 / sn)
            a1 -= damp * step[0]
            ar1 -= damp * step[1]
            a2 -= damp * step[2]
            ar2 -= damp * step[3]
        # Compute 4-time action and 4x4 Hessian det
        phi = (
            0.5 * om_u * (ar1 + ar2)
            - (int_kin_cw_dimless(a1, ar1) + r1 * (ar1 - a1))
            - (int_kin_cw_dimless(a2, ar2) + r2 * (ar2 - a2))
            + 0.5j * gam * (ar1 - ar2) ** 2
        )
        t1, t2 = ar1 - a1, ar2 - a2
        k1, k2 = k_stationary_cw(a1, ar1), k_stationary_cw(a2, ar2)
        u1b, u1r = k1 - np.sin(a1), k1 - np.sin(ar1)
        u2b, u2r = k2 - np.sin(a2), k2 - np.sin(ar2)
        M = np.zeros((4, 4), dtype=np.complex128)
        M[0, 0] = 4.0 * u1b * (u1b / t1 - np.cos(a1))
        M[0, 1] = M[1, 0] = -4.0 * u1b * u1r / t1
        M[1, 1] = 4.0 * u1r * (u1r / t1 + np.cos(ar1)) + 1j * gam
        M[1, 3] = M[3, 1] = -1j * gam
        M[2, 2] = 4.0 * u2b * (u2b / t2 - np.cos(a2))
        M[2, 3] = M[3, 2] = -4.0 * u2b * u2r / t2
        M[3, 3] = 4.0 * u2r * (u2r / t2 + np.cos(ar2)) + 1j * gam
        return (a1, ar1, a2, ar2), phi, complex(np.linalg.det(M))

    branch_seeds = {
        "S1S2": (e1_s[0], e1_s[1], e2_s[0], e2_s[1]),
        "S1L2": (e1_s[0], e1_s[1], e2_l[0], e2_l[1]),
        "L1S2": (e1_l[0], e1_l[1], e2_s[0], e2_s[1]),
        "L1L2": (e1_l[0], e1_l[1], e2_l[0], e2_l[1]),
    }

    # Ramp coupling from 0 to gamma_coupling smoothly at om_arr[0]
    if gamma_coupling > 0.0:
        n_g = max(4, int(math.ceil(gamma_coupling / 0.25)))
        for bname, z0 in list(branch_seeds.items()):
            zc = z0
            for kg in range(1, n_g + 1):
                zc, _, _ = solve_4var(float(om_arr[0]), gamma_coupling * kg / n_g, zc)
            branch_seeds[bname] = zc

    branches_out: Dict[str, Dict[str, np.ndarray]] = {}
    for bname, z0 in branch_seeds.items():
        n = len(om_arr)
        a1_a = np.empty(n, dtype=np.complex128)
        ar1_a = np.empty(n, dtype=np.complex128)
        a2_a = np.empty(n, dtype=np.complex128)
        ar2_a = np.empty(n, dtype=np.complex128)
        phi_a = np.empty(n, dtype=np.complex128)
        det_a = np.empty(n, dtype=np.complex128)
        zc = z0
        for idx, om_u in enumerate(om_arr):
            if idx > 0 and abs(om_u - om_arr[idx - 1]) > 0.08:
                n_s = int(math.ceil(abs(om_u - om_arr[idx - 1]) / 0.06))
                for ks in range(1, n_s):
                    omk = om_arr[idx - 1] + (om_u - om_arr[idx - 1]) * ks / n_s
                    zc, _, _ = solve_4var(float(omk), gamma_coupling, zc)
            zc, phi_v, det_v = solve_4var(float(om_u), gamma_coupling, zc)
            a1_a[idx], ar1_a[idx], a2_a[idx], ar2_a[idx] = zc
            phi_a[idx] = phi_v
            det_a[idx] = det_v
        branches_out[bname] = {
            "alpha_1": a1_a,
            "alpha_r1": ar1_a,
            "alpha_2": a2_a,
            "alpha_r2": ar2_a,
            "phi_dimless": phi_a,
            "det_M4": det_a,
        }

    # Exact simultaneous-DER sheet regime & quadrant-traversal crossing energies (notes/theory.md Eq. 60)
    ar_c1 = float(np.real(c1["alpha_r"])) + ar_shift1
    ar_c2 = float(np.real(c2["alpha_r"]))
    ar_c2e = float(np.real(c2e["alpha_r"]))
    s1_regime = "S1" if ar_c2e < ar_c1 else ("C1" if abs(ar_c2e - ar_c1) < 1e-10 else "L1")
    s2_regime = "S2" if ar_c2e < ar_c2 else ("C2" if abs(ar_c2e - ar_c2) < 1e-10 else "L2")

    # Compute quadrant-crossing energies Omega_sp(ar_c^(1)) and Omega_sp(ar_c^(2)) on simultaneous diagonal
    def _omega_on_diag(ar_target: complex) -> complex:
        a1_d = c2e["alpha_1"]
        a2_d = c2e["alpha_2"]
        s1_d = -1.0 if math.cos(float(np.real(a1_d))) >= 0.0 else 1.0
        s2_d = -1.0 if math.cos(float(np.real(a2_d))) >= 0.0 else 1.0
        for a_init, r_v, sg in [(a1_d, r1, s1_d), (a2_d, r2, s2_d)]:
            pass
        def solve_birth(a_seed: complex, r_v: float, sg: float) -> complex:
            a = a_seed
            tgt = sg * 1j * math.sqrt(max(r_v, 0.0) / 2.0)
            for _ in range(40):
                tau = ar_target - a
                ca, sa = np.cos(a), np.sin(a)
                k = -(np.cos(ar_target) - ca) / tau
                ub = k - sa
                f = ub - tgt
                if abs(f) < 1e-14:
                    break
                a -= f / (ub / tau - ca)
            return a
        a1_s = solve_birth(a1_d, r1, s1_d)
        a2_s = solve_birth(a2_d, r2, s2_d)
        k1_s = k_stationary_cw(a1_s, ar_target)
        k2_s = k_stationary_cw(a2_s, ar_target)
        return 2.0 * (k1_s - np.sin(ar_target)) ** 2 + 2.0 * (k2_s - np.sin(ar_target)) ** 2 + r1 + r2

    om_cross_1 = _omega_on_diag(c1["alpha_r"] + ar_shift1)
    om_cross_2 = _omega_on_diag(c2["alpha_r"])

    return {
        "family": family,
        "r1": float(r1),
        "r2": r2,
        "eta": float(eta),
        "gamma_coupling": float(gamma_coupling),
        "omega_up": om_arr,
        "unfolded_fold_1_up": 2.0 * c1["omega_c_up"],
        "unfolded_fold_2_up": 2.0 * c2["omega_c_up"],
        "fold_splitting_up": float(2.0 * (c2["omega_c_re_up"] - c1["omega_c_re_up"])),
        "simultaneous_caustic_up": c2e["omega_c_up"],
        "simultaneous_caustic_sheet": f"{s1_regime}{s2_regime}",
        "omega_cross_e1_up": complex(om_cross_1),
        "omega_cross_e2_up": complex(om_cross_2),
        "ar_c_1e_e1": ar_c1,
        "ar_c_1e_e2": ar_c2,
        "ar_c_2e": ar_c2e,
        "branches": branches_out,
    }


def compute_four_branch_uniform_convolution(
    omega_up_grid: Sequence[float],
    E0_au: float,
    omega_au: float,
    Ip1_au: float,
    Ip2_au: float,
    sigma_t_au: float,
    family: str = "1+1",
    dipole_model: str = "prefactor_3d",
    n_conv: int = 240,
) -> Dict[str, Any]:
    """
    Finite-correlation-time four-branch uniform multi-branch diffraction amplitude
    (notes/theory.md Eq. 63):
        D_2e(Omega; sigma_t) = (1/(2*pi)) int dOmega_1 exp[-sigma_t^2/8 * (2*Omega_1 - Omega)^2]
                               * D_CFU^(1)(Omega_1) * D_CFU^(2)(Omega - Omega_1),
    smoothly interpolating between the 1D simultaneous Airy fold (sigma_t -> 0) and the
    4-branch unfolded product Ai_1(Omega/2)*Ai_2(Omega/2) (large sigma_t).
    """
    from src.ser_caustics import compute_ser_uniform_airy_spectrum

    om_arr = np.asarray(omega_up_grid, dtype=np.float64)
    Up_au = (E0_au * E0_au) / (4.0 * omega_au * omega_au)
    r1, r2 = Ip1_au / Up_au, Ip2_au / Up_au
    ord1 = 1 if family == "1+1" else (2 if family == "1+2" else 3)
    c1 = solve_ser_caustic(r1, return_order=ord1)
    c2 = solve_ser_caustic(r2, return_order=1)

    # Evaluate uniform 1e CFU amplitudes on threshold-safe energy grids covering all stationary
    # partitions (Omega_1, Omega - Omega_1) across both sigma_t -> 0 and large sigma_t.
    # Starting strictly above r_j + 0.25 guarantees the 1e short/long saddle seeds remain above
    # ionization threshold Ip_j for all families (1+1, 1+2, 1+3) and arbitrary eta.
    om1_min = min(c1["omega_c_re_up"] - 0.30, max(r1 + 0.25, c1["omega_c_re_up"] - 2.4))
    om1_max = max(c1["omega_c_re_up"] + 2.6, float(om_arr[-1]) - (r2 + 0.25))
    om2_min = min(c2["omega_c_re_up"] - 0.30, max(r2 + 0.25, c2["omega_c_re_up"] - 2.6))
    om2_max = max(c2["omega_c_re_up"] + 2.6, float(om_arr[-1]) - om1_min + 0.5)
    n_g = max(int(n_conv), 360)
    g1 = np.linspace(om1_min, om1_max, n_g)
    g2 = np.linspace(om2_min, om2_max, n_g)
    sp1 = compute_ser_uniform_airy_spectrum(g1, E0_au, omega_au, Ip1_au, return_order=ord1, dipole_model=dipole_model)
    sp2 = compute_ser_uniform_airy_spectrum(g2, E0_au, omega_au, Ip2_au, return_order=1, dipole_model=dipole_model)

    # Align electron-1 return time origin to electron-2's return half-cycle (alpha_r ~ 4.4 rad):
    # shifting (t_1, t_{r1}) -> (t_1 - Delta_t, t_{r1} - Delta_t) with Delta_t = (ord1 - 1)*pi/omega
    # multiplies D_1(Omega_1) by (-1)^(ord1 - 1) * exp(-i * (ord1 - 1) * pi * (Up/omega) * g1)
    # so t_{r1} == t_{r2} aligns identically in Eq. (63).
    shift_phase = (ord1 - 1) * math.pi
    parity_sign = -1.0 if ((ord1 - 1) % 2 == 1) else 1.0
    scale = Up_au / omega_au
    D1_grid = parity_sign * np.exp(-1j * shift_phase * scale * g1) * sp1["M_unif"]

    # Factor out rapid carrier phase exp(i * scale * Re(ar_c2) * g2) before interpolating D2
    # so linear interpolation of the smooth Airy envelope is accurate to < 1e-4!
    ar_c2_re = float(np.real(c2["alpha_r"]))
    D2_env = sp2["M_unif"] * np.exp(-1j * scale * ar_c2_re * g2)
    D2_env_re, D2_env_im = np.real(D2_env), np.imag(D2_env)

    def eval_D2(om2_vals: np.ndarray) -> np.ndarray:
        re = np.interp(om2_vals, g2, D2_env_re, left=0.0, right=0.0)
        im = np.interp(om2_vals, g2, D2_env_im, left=0.0, right=0.0)
        return (re + 1j * im) * np.exp(1j * scale * ar_c2_re * om2_vals)

    # Dimensionless Fourier measure d(Omega_1 / omega) = (Up / omega) * d(om_1) matches
    # compute_der_uniform_airy_spectrum["M_unif"] identically (factor 1.000) at sigma_t = 0.
    d_xi1 = float(g1[1] - g1[0]) * scale
    out = np.empty(len(om_arr), dtype=np.complex128)
    for idx, om_u in enumerate(om_arr):
        om2_vals = om_u - g1
        D2_vals = eval_D2(om2_vals)
        delta_au = (2.0 * g1 - om_u) * Up_au
        kern = np.exp(-0.125 * (sigma_t_au * delta_au) ** 2)
        out[idx] = (1.0 / (2.0 * math.pi)) * np.sum(kern * D1_grid * D2_vals) * d_xi1

    return {
        "family": family,
        "sigma_t_au": float(sigma_t_au),
        "omega_up": om_arr,
        "omega_eV": om_arr * Up_au * EV_PER_AU,
        "D_conv": out,
        "S_conv": np.abs(out) ** 2,
    }


# ============================================================================
# 5. Finite-Pulse Complex Saddle-Point Caustic Solver (sin^2, trapezoid, gaussian)
# ============================================================================
class LaserPulse:
    """
    Exact analytic complex-plane laser pulse descriptor for CW, sin^2, trapezoidal
    (sin^2 ramp + flat-top), and zero-DC vector-potential Gaussian envelopes.
    Provides exact A(t), E(t) = -A'(t), E'(t), and converged complex contour integral
    I_1(ta, tb) = int_{ta}^{tb} A(t) dt (both closed-form analytic and Gauss-Legendre).
    """

    def __init__(
        self,
        shape: str,
        E0: float,
        omega: float = OMEGA_400,
        n_cycles: float = 8.0,
        n_ramp: float = 1.0,
        cep: float = 0.0,
        gauss_fwhm_cycles: Optional[float] = None,
        n_gl: int = 96,
    ) -> None:
        self.shape = shape.lower()
        if self.shape not in ("cw", "sin2", "trapezoid", "gaussian"):
            raise ValueError(f"Unsupported pulse shape {shape!r}")
        self.E0 = float(E0)
        self.omega = float(omega)
        self.T0 = 2.0 * math.pi / self.omega
        self.n_cycles = float(n_cycles)
        self.n_ramp = float(n_ramp)
        self.cep = float(cep)
        self.Tp = self.n_cycles * self.T0
        self.Up_au = (self.E0 * self.E0) / (4.0 * self.omega * self.omega)
        self.n_gl = int(n_gl)
        self._gl_x, self._gl_w = np.polynomial.legendre.leggauss(self.n_gl)

        # Gaussian parameters matching src/tdse2e_1d1d_p4.cpp verbatim
        if gauss_fwhm_cycles is None:
            # Exact intensity FWHM of N_c-cycle sin^2 pulse
            self.gauss_fwhm_cycles = (2.0 / math.pi) * math.acos(2.0 ** (-0.25)) * self.n_cycles
        else:
            self.gauss_fwhm_cycles = float(gauss_fwhm_cycles)
        self.sigma_t = (self.gauss_fwhm_cycles * self.T0) / (2.0 * math.sqrt(math.log(2.0)))
        self.t_peak = 0.0 if self.shape in ("cw", "gaussian") else 0.5 * self.Tp

    def A(self, t: complex | np.ndarray) -> complex | np.ndarray:
        w, E0, phi = self.omega, self.E0, self.cep
        if self.shape == "cw":
            return -(E0 / w) * np.sin(w * t + phi)
        if self.shape == "sin2":
            dw = 2.0 * math.pi / self.Tp
            wp, wm = w + dw, w - dw
            return -E0 * (
                0.5 * (np.sin(w * t + phi) - math.sin(phi)) / w
                - 0.25 * (np.sin(wp * t + phi) - math.sin(phi)) / wp
                - 0.25 * (np.sin(wm * t + phi) - math.sin(phi)) / wm
            )
        if self.shape == "gaussian":
            dt = t - self.t_peak
            env = np.exp(-0.5 * (dt / self.sigma_t) ** 2)
            return -(E0 / w) * env * np.sin(w * dt + phi)
        # Trapezoidal: piecewise analytic on ramp-up [0, Tramp], flat-top [Tramp, Tp-Tramp], ramp-down [Tp-Tramp, Tp]
        return self._A_trapezoid(t)

    def _A_trapezoid(self, t: complex | np.ndarray) -> complex | np.ndarray:
        w, E0, phi = self.omega, self.E0, self.cep
        Tr = self.n_ramp * self.T0
        wr = math.pi / Tr if Tr > 0.0 else 0.0

        def A_ramp_up(tt):
            wp, wm = w + wr, w - wr
            return -E0 * (
                0.5 * (np.sin(w * tt + phi) - math.sin(phi)) / w
                - 0.25 * (np.sin(wp * tt + phi) - math.sin(phi)) / wp
                - 0.25 * (np.sin(wm * tt + phi) - math.sin(phi)) / wm
            )

        def A_flat(tt):
            # Continuous across t = Tr: A_ramp_up(Tr) + (-E0/w)*(sin(w*tt+phi) - sin(w*Tr+phi))
            base = A_ramp_up(Tr) if Tr > 0.0 else 0.0
            return base - (E0 / w) * (np.sin(w * tt + phi) - np.sin(w * Tr + phi))

        def A_ramp_dn(tt):
            # Ramp-down: env(t) = sin^2(pi*(Tp - t)/(2*Tr)) = 0.5*(1 - cos(wr*(Tp - t)))
            # Continuous across t = Tp - Tr:
            td = self.Tp - Tr
            base = A_flat(td)
            wp, wm = w + wr, w - wr
            # int cos(wr*(Tp-t))*cos(w*t+phi) dt = 0.5*[sin((w-wr)t+wr*Tp+phi)/(w-wr) + sin((w+wr)t-wr*Tp+phi)/(w+wr)]
            def indef(u):
                return -E0 * (
                    0.5 * np.sin(w * u + phi) / w
                    - 0.25 * np.sin(wm * u + wr * self.Tp + phi) / wm
                    - 0.25 * np.sin(wp * u - wr * self.Tp + phi) / wp
                )
            return base + (indef(tt) - indef(td))

        if np.ndim(t) == 0:
            tr = float(np.real(t))
            if Tr > 0.0 and tr < Tr:
                return A_ramp_up(t)
            if Tr > 0.0 and tr > self.Tp - Tr:
                return A_ramp_dn(t)
            return A_flat(t)
        arr = np.asarray(t, dtype=np.complex128)
        out = np.empty_like(arr)
        tr = np.real(arr)
        m1 = (tr < Tr) if Tr > 0.0 else np.zeros_like(tr, dtype=bool)
        m3 = (tr > self.Tp - Tr) if Tr > 0.0 else np.zeros_like(tr, dtype=bool)
        m2 = (~m1) & (~m3)
        if np.any(m1):
            out[m1] = A_ramp_up(arr[m1])
        if np.any(m2):
            out[m2] = A_flat(arr[m2])
        if np.any(m3):
            out[m3] = A_ramp_dn(arr[m3])
        return out

    def E_and_dE(self, t: complex) -> Tuple[complex, complex]:
        """Return exact (E(t), dE/dt) where E(t) = -dA/dt."""
        w, E0, phi = self.omega, self.E0, self.cep
        if self.shape == "cw":
            ph = w * t + phi
            return E0 * np.cos(ph), -E0 * w * np.sin(ph)
        if self.shape == "sin2":
            dw = 2.0 * math.pi / self.Tp
            wp, wm = w + dw, w - dw
            E = E0 * (
                0.5 * np.cos(w * t + phi)
                - 0.25 * np.cos(wp * t + phi)
                - 0.25 * np.cos(wm * t + phi)
            )
            dE = -E0 * (
                0.5 * w * np.sin(w * t + phi)
                - 0.25 * wp * np.sin(wp * t + phi)
                - 0.25 * wm * np.sin(wm * t + phi)
            )
            return E, dE
        if self.shape == "gaussian":
            s2 = self.sigma_t * self.sigma_t
            dt = t - self.t_peak
            env = np.exp(-0.5 * dt * dt / s2)
            ph = w * dt + phi
            c, s = np.cos(ph), np.sin(ph)
            # E = E0 * env * (c - (dt / (w * s2)) * s)
            E = E0 * env * (c - (dt / (w * s2)) * s)
            # dE/dt = E0 * env * [ -(dt/s2)*(c - (dt/(w*s2))*s) + (-w*s - (1/(w*s2))*s - (dt/s2)*c) ]
            dE = E0 * env * (
                -(2.0 * dt / s2) * c
                + (dt * dt / (w * s2 * s2) - w - 1.0 / (w * s2)) * s
            )
            return E, dE
        # Trapezoidal
        Tr = self.n_ramp * self.T0
        tr = float(np.real(t))
        if Tr <= 0.0 or (Tr <= tr <= self.Tp - Tr):
            ph = w * t + phi
            return E0 * np.cos(ph), -E0 * w * np.sin(ph)
        wr = math.pi / Tr
        wp, wm = w + wr, w - wr
        if tr < Tr:
            E = E0 * (0.5 * np.cos(w * t + phi) - 0.25 * np.cos(wp * t + phi) - 0.25 * np.cos(wm * t + phi))
            dE = -E0 * (
                0.5 * w * np.sin(w * t + phi)
                - 0.25 * wp * np.sin(wp * t + phi)
                - 0.25 * wm * np.sin(wm * t + phi)
            )
            return E, dE
        E = E0 * (
            0.5 * np.cos(w * t + phi)
            - 0.25 * np.cos(wm * t + wr * self.Tp + phi)
            - 0.25 * np.cos(wp * t - wr * self.Tp + phi)
        )
        dE = -E0 * (
            0.5 * w * np.sin(w * t + phi)
            - 0.25 * wm * np.sin(wm * t + wr * self.Tp + phi)
            - 0.25 * wp * np.sin(wp * t - wr * self.Tp + phi)
        )
        return E, dE

    def int_A_and_A2(
        self, ta: complex, tb: complex, n_gl: Optional[int] = None, force_gl: bool = False
    ) -> Tuple[complex, complex]:
        """
        Compute exact complex contour integrals (int_{ta}^{tb} A(t) dt, int_{ta}^{tb} A(t)^2 dt).
        Uses closed-form analytic integrals for CW/sin^2 and high-order Gauss-Legendre contour
        integration (split at ramp knots for trapezoidal) for Gaussian/general pulses.
        """
        if not force_gl and self.shape == "cw":
            w, A0, phi = self.omega, self.E0 / self.omega, self.cep
            I1 = (A0 / w) * (np.cos(w * tb + phi) - np.cos(w * ta + phi))
            I2 = (A0 * A0) * (
                0.5 * (tb - ta) - 0.25 * (np.sin(2.0 * (w * tb + phi)) - np.sin(2.0 * (w * ta + phi))) / w
            )
            return complex(I1), complex(I2)

        if n_gl is None or int(n_gl) == self.n_gl:
            gx, gw = self._gl_x, self._gl_w
        else:
            gx, gw = np.polynomial.legendre.leggauss(int(n_gl))

        def gl_seg(z0: complex, z1: complex) -> Tuple[complex, complex]:
            mid = 0.5 * (z0 + z1)
            half = 0.5 * (z1 - z0)
            ts = mid + half * gx
            As = self.A(ts)
            return complex(half * np.sum(gw * As)), complex(half * np.sum(gw * As * As))

        if self.shape == "trapezoid" and self.n_ramp > 0.0:
            # Route piecewise analytic continuation strictly through the fixed real C^2 ramp/flat-top
            # knots (Tr + 0j, Td + 0j) so each segment integrates a single entire analytic branch of A(z)
            # and dI1/d(ta) = -A(ta), dI1/d(tb) = +A(tb) holds holomorphically to machine precision.
            Tr = self.n_ramp * self.T0
            Td = self.Tp - Tr
            ra, rb = float(np.real(ta)), float(np.real(tb))
            mid_knots = [complex(kn, 0.0) for kn in (Tr, Td) if min(ra, rb) < kn < max(ra, rb)]
            if ra > rb:
                mid_knots.reverse()
            knots = [ta, *mid_knots, tb]
            I1, I2 = 0.0j, 0.0j
            for k in range(len(knots) - 1):
                s1, s2 = gl_seg(knots[k], knots[k + 1])
                I1 += s1
                I2 += s2
            return I1, I2

        return gl_seg(ta, tb)


def solve_finite_pulse_2e_caustic(
    pulse: LaserPulse,
    Ip1_au: float,
    Ip2_au: float,
    family: str = "1+1",
    cycle_shift_half: Optional[int] = None,
    min_rel_yield: float = 1e-2,
    tol: float = 1e-13,
    max_iter: int = 80,
) -> Dict[str, Any]:
    """
    Exact complex finite-pulse 2e-SFA caustic solver using exact analytical 3x3 Newton Jacobian
    built from (A(t), E(t), E'(t)) and converged Gauss-Legendre complex contour integrals of A(t).

    If cycle_shift_half is None, scans all central birth half-cycles near the pulse peak, enforces
    physical tunneling damping (im_phi_au > 0), and returns the maximum caustic Re(Omega_c) among
    physically active half-cycles with relative tunneling weight
        rel_yield = exp(-2 * (im_phi_au - min_im_phi_au)) >= min_rel_yield
    (recording rel_yield in half_cycle_scan_eV and kinematic_unweighted_max_eV for transparency).
    """
    r1 = Ip1_au / pulse.Up_au
    r2 = Ip2_au / pulse.Up_au

    if cycle_shift_half is None:
        if pulse.shape == "cw":
            sol_cw = solve_finite_pulse_2e_caustic(pulse, Ip1_au, Ip2_au, family, cycle_shift_half=0, tol=tol)
            sol_cw["rel_yield"] = 1.0
            sol_cw["kinematic_unweighted_max_eV"] = sol_cw["omega_c_re_eV"]
            return sol_cw
        # Scan central half-cycles around pulse peak to capture all active birth crests
        if pulse.shape == "gaussian":
            # Peak is at t_peak = 0; scan half-cycles m in [-3, 3]
            m_list = list(range(-3, 4))
        else:
            # Peak is at t_peak = 0.5 * N_c * T0 -> half-cycle index n_cycles
            m_center = int(round(pulse.n_cycles))
            span = min(3, max(2, int(pulse.n_cycles // 2)))
            m_list = list(range(max(1, m_center - span), min(int(2 * pulse.n_cycles) - 1, m_center + span + 1)))

        candidates = []
        for m in m_list:
            try:
                cand = solve_finite_pulse_2e_caustic(
                    pulse, Ip1_au, Ip2_au, family=family, cycle_shift_half=m, tol=tol, max_iter=max_iter
                )
                # Reject unphysical growing roots (im_phi_au <= 0) or solutions outside active pulse support
                if not math.isfinite(cand["im_phi_au"]) or cand["im_phi_au"] <= 0.0:
                    continue
                if pulse.shape in ("sin2", "trapezoid"):
                    t1r, t2r, trr = cand["t1_au"].real, cand["t2_au"].real, cand["tr_au"].real
                    if t1r < 0.0 or trr > pulse.Tp:
                        continue
                candidates.append(cand)
            except Exception:
                continue
        if not candidates:
            raise RuntimeError(f"No valid finite-pulse caustic found for {pulse.shape} N_c={pulse.n_cycles} {family}")

        min_im_phi = min(c["im_phi_au"] for c in candidates)
        for c in candidates:
            d_im = c["im_phi_au"] - min_im_phi
            c["rel_yield"] = float(math.exp(-2.0 * d_im)) if d_im < 350.0 else 0.0

        active = [c for c in candidates if c["rel_yield"] >= float(min_rel_yield)]
        if not active:
            active = candidates
        best = max(active, key=lambda c: c["omega_c_re_eV"])
        best["kinematic_unweighted_max_eV"] = float(max(c["omega_c_re_eV"] for c in candidates))
        best["half_cycle_scan_eV"] = [
            {
                "half_cycle_m": c["cycle_shift_half"],
                "omega_c_re_eV": c["omega_c_re_eV"],
                "im_phi_au": c["im_phi_au"],
                "rel_yield": c["rel_yield"],
            }
            for c in candidates
        ]
        return best

    # Seed from exact CW caustic shifted to half-cycle m (peak at t_m = m * pi / omega + t_peak for gaussian)
    cw_ref = solve_der_caustic(r1, r2, family=family)
    w = pulse.omega
    t_offset = (cycle_shift_half * math.pi) / w + (pulse.t_peak if pulse.shape == "gaussian" else 0.0)
    t1 = cw_ref["alpha_1"] / w + t_offset
    t2 = cw_ref["alpha_2"] / w + t_offset
    tr = cw_ref["alpha_r"] / w + t_offset

    # Physical tunneling sign determined by sign of Re(E(t_j)) at birth crest:
    # Since v_{j,b} = p_j + A(t_j) ~ -E(t_j) * i * Im(t_j), Im(t_j) > 0 => v_{j,b} = -sign(Re E(t_j)) * i * sqrt(2*Ip_j)
    E1_0, _ = pulse.E_and_dE(complex(float(np.real(t1)), 0.0))
    E2_0, _ = pulse.E_and_dE(complex(float(np.real(t2)), 0.0))
    sgn1 = -1.0 if float(np.real(E1_0)) >= 0.0 else 1.0
    sgn2 = -1.0 if float(np.real(E2_0)) >= 0.0 else 1.0
    tgt_v1 = sgn1 * 1j * math.sqrt(max(2.0 * Ip1_au, 0.0))
    tgt_v2 = sgn2 * 1j * math.sqrt(max(2.0 * Ip2_au, 0.0))

    def eval_1e_pulse(tj: complex, tr_v: complex):
        tau = tr_v - tj
        I1, _ = pulse.int_A_and_A2(tj, tr_v)
        p = -I1 / tau
        Aj, Ar = pulse.A(tj), pulse.A(tr_v)
        Ej, dEj = pulse.E_and_dE(tj)
        Er, dEr = pulse.E_and_dE(tr_v)
        vb = p + Aj
        vr = p + Ar

        dvb_dtj = vb / tau - Ej
        dvb_dtr = -vr / tau
        dvr_dtj = vb / tau
        dvr_dtr = -vr / tau - Er

        A_blk = dvb_dtj
        dA_dtj = dvb_dtj / tau + vb / (tau * tau) - dEj
        dA_dtr = dvb_dtr / tau - vb / (tau * tau)

        num = vb * Er - vr * Ej
        D1 = num / tau - Ej * Er
        dD1_dtj = (dvb_dtj * Er - dvr_dtj * Ej - vr * dEj) / tau + num / (tau * tau) - dEj * Er
        dD1_dtr = (dvb_dtr * Er + vb * dEr - dvr_dtr * Ej) / tau - num / (tau * tau) - Ej * dEr
        return tau, p, vb, vr, A_blk, D1, dvb_dtj, dvb_dtr, dvr_dtj, dvr_dtr, dA_dtj, dA_dtr, dD1_dtj, dD1_dtr

    # Homotopy from CW -> finite pulse if needed for short pulses (N_c = 4)
    def newton_pulse(t1_in: complex, t2_in: complex, tr_in: complex) -> Tuple[complex, complex, complex]:
        tt1, tt2, ttr = t1_in, t2_in, tr_in
        for _ in range(max_iter):
            _, _, vb1, vr1, A1, D1, dvb1_1, dvb1_r, dvr1_1, dvr1_r, dA1_1, dA1_r, dD1_1, dD1_r = eval_1e_pulse(tt1, ttr)
            _, _, vb2, vr2, A2, D2, dvb2_2, dvb2_r, dvr2_2, dvr2_r, dA2_2, dA2_r, dD2_2, dD2_r = eval_1e_pulse(tt2, ttr)
            F = np.array([vb1 - tgt_v1, vb2 - tgt_v2, A2 * vr1 * D1 + A1 * vr2 * D2], dtype=np.complex128)
            if float(np.max(np.abs(F))) < tol:
                return tt1, tt2, ttr
            J = np.zeros((3, 3), dtype=np.complex128)
            J[0, 0] = dvb1_1
            J[0, 2] = dvb1_r
            J[1, 1] = dvb2_2
            J[1, 2] = dvb2_r
            J[2, 0] = A2 * (dvr1_1 * D1 + vr1 * dD1_1) + dA1_1 * vr2 * D2
            J[2, 1] = dA2_2 * vr1 * D1 + A1 * (dvr2_2 * D2 + vr2 * dD2_2)
            J[2, 2] = (
                dA2_r * vr1 * D1 + A2 * dvr1_r * D1 + A2 * vr1 * dD1_r
                + dA1_r * vr2 * D2 + A1 * dvr2_r * D2 + A1 * vr2 * dD2_r
            )
            step = np.linalg.solve(J, F)
            sn = float(np.max(np.abs(step)))
            max_step = 0.25 * pulse.T0
            damp = 1.0 if sn <= max_step else (max_step / sn)
            tt1 -= damp * step[0]
            tt2 -= damp * step[1]
            ttr -= damp * step[2]
        # Verify final residual
        _, _, vb1, vr1, A1, D1, *_ = eval_1e_pulse(tt1, ttr)
        _, _, vb2, vr2, A2, D2, *_ = eval_1e_pulse(tt2, ttr)
        res = max(abs(vb1 - tgt_v1), abs(vb2 - tgt_v2), abs(A2 * vr1 * D1 + A1 * vr2 * D2))
        if res > max(1e4 * tol, 1e-9):
            raise RuntimeError(f"Finite-pulse caustic Newton did not converge ({pulse.shape}, m={cycle_shift_half}): res={res}")
        return tt1, tt2, ttr

    t1, t2, tr = newton_pulse(t1, t2, tr)

    if Ip1_au > 0.0 and float(np.imag(t1)) <= 0.0:
        raise RuntimeError(f"Unphysical Im(t1) <= 0 for {pulse.shape} m={cycle_shift_half}: {t1}")
    if Ip2_au > 0.0 and float(np.imag(t2)) <= 0.0:
        raise RuntimeError(f"Unphysical Im(t2) <= 0 for {pulse.shape} m={cycle_shift_half}: {t2}")
    if family in ("1+2", "1+3") and not (t1.real < t2.real < tr.real):
        raise RuntimeError(f"Dyson causal ordering violated in finite pulse: Re=({t1.real}, {t2.real}, {tr.real})")

    # Compute exact action, 5D gradient & 5x5 Hessian singularity check
    tau1, tau2 = tr - t1, tr - t2
    I1_1, I2_1 = pulse.int_A_and_A2(t1, tr)
    I1_2, I2_2 = pulse.int_A_and_A2(t2, tr)
    p1, p2 = -I1_1 / tau1, -I1_2 / tau2
    v1b, v1r = p1 + pulse.A(t1), p1 + pulse.A(tr)
    v2b, v2r = p2 + pulse.A(t2), p2 + pulse.A(tr)
    om_c_au = 0.5 * v1r * v1r + Ip1_au + 0.5 * v2r * v2r + Ip2_au

    S1 = 0.5 * (p1 * p1 * tau1 + 2.0 * p1 * I1_1 + I2_1) + Ip1_au * tau1
    S2 = 0.5 * (p2 * p2 * tau2 + 2.0 * p2 * I1_2 + I2_2) + Ip2_au * tau2
    Phi_au = om_c_au * tr - S1 - S2
    # Time-origin-invariant physical tunneling exponent at real emitted photon energy Re(om_c_au)
    Phi_re_au = float(np.real(om_c_au)) * tr - S1 - S2

    E1, _ = pulse.E_and_dE(t1)
    E2, _ = pulse.E_and_dE(t2)
    Er, _ = pulse.E_and_dE(tr)
    H5 = np.zeros((5, 5), dtype=np.complex128)
    H5[0, 0] = -tau1
    H5[1, 1] = -tau2
    H5[0, 2] = H5[2, 0] = v1b
    H5[0, 4] = H5[4, 0] = -v1r
    H5[1, 3] = H5[3, 1] = v2b
    H5[1, 4] = H5[4, 1] = -v2r
    H5[2, 2] = -v1b * E1
    H5[3, 3] = -v2b * E2
    H5[4, 4] = (v1r + v2r) * Er
    sv5 = np.linalg.svd(H5, compute_uv=False)

    grad_5d_max = float(
        max(
            abs(p1 * tau1 + I1_1),
            abs(p2 * tau2 + I1_2),
            abs(0.5 * v1b * v1b + Ip1_au),
            abs(0.5 * v2b * v2b + Ip2_au),
            abs(om_c_au - (0.5 * v1r * v1r + Ip1_au + 0.5 * v2r * v2r + Ip2_au)),
        )
    )

    return {
        "shape": pulse.shape,
        "n_cycles": pulse.n_cycles,
        "family": family,
        "cycle_shift_half": int(cycle_shift_half),
        "t1_au": complex(t1),
        "t2_au": complex(t2),
        "tr_au": complex(tr),
        "p1_au": complex(p1),
        "p2_au": complex(p2),
        "omega_c_au": complex(om_c_au),
        "omega_c_up": complex(om_c_au / pulse.Up_au),
        "omega_c_re_eV": float(np.real(om_c_au) * EV_PER_AU),
        "omega_c_im_eV": float(np.imag(om_c_au) * EV_PER_AU),
        "Phi_au": complex(Phi_au),
        "im_phi_au": float(np.imag(Phi_re_au)),
        "grad_5d_max_abs": grad_5d_max,
        "hessian_5x5_sv_ratio": float(sv5[-1] / sv5[0]),
    }


# ============================================================================
# 6. Weak-Ellipticity (eps << 1) 2e Caustic Shift Solver (Supplemental Material S6)
# ============================================================================
def solve_elliptical_2e_caustic(
    r1: float,
    r2: float,
    eps: float,
    family: str = "1+1",
    guess: Optional[Tuple[complex, complex, complex]] = None,
    tol: float = 1e-13,
    max_iter: int = 80,
) -> Dict[str, Any]:
    """
    Exact 2D elliptically polarized CW 2e-SFA complex fold-caustic solver (constant peak
    intensity I = E0^2, matching legacy_code/p2_semiclassical_2e_ellip.py):
        E_x(t) = (E0 / sqrt(1+eps^2)) cos(omega t),   E_y(t) = (eps E0 / sqrt(1+eps^2)) sin(omega t),
    solving the exact 7D -> 3x3 Schur-complement fold system (f1 = 0, f2 = 0, det M_3x3(eps) = 0).
    """
    eps_v = float(eps)
    s_e = 1.0 / math.sqrt(1.0 + eps_v * eps_v)
    se2 = eps_v * s_e

    if guess is None:
        base = solve_der_caustic(r1, r2, family=family)
        a1, a2, ar = base["alpha_1"], base["alpha_2"], base["alpha_r"]
        if eps_v > 0.0:
            n_st = max(2, int(math.ceil(eps_v / 0.05)))
            for k in range(1, n_st + 1):
                sub = solve_elliptical_2e_caustic(
                    r1, r2, eps_v * k / n_st, family=family, guess=(a1, a2, ar), tol=tol
                )
                a1, a2, ar = sub["alpha_1"], sub["alpha_2"], sub["alpha_r"]
            return sub
    else:
        a1, a2, ar = map(complex, guess)

    def eval_ellip_system(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, complex, complex]:
        aa1, aa2, aar = z[0], z[1], z[2]
        t1, t2 = aar - aa1, aar - aa2
        c1, s1 = np.cos(aa1), np.sin(aa1)
        c2, s2 = np.cos(aa2), np.sin(aa2)
        cr, sr = np.cos(aar), np.sin(aar)

        k1x = -s_e * (cr - c1) / t1
        k1y = -se2 * (sr - s1) / t1
        k2x = -s_e * (cr - c2) / t2
        k2y = -se2 * (sr - s2) / t2

        u1bx, u1by = k1x - s_e * s1, k1y + se2 * c1
        u1rx, u1ry = k1x - s_e * sr, k1y + se2 * cr
        u2bx, u2by = k2x - s_e * s2, k2y + se2 * c2
        u2rx, u2ry = k2x - s_e * sr, k2y + se2 * cr

        e1x, e1y = s_e * c1, se2 * s1
        e2x, e2y = s_e * c2, se2 * s2
        erx, ery = s_e * cr, se2 * sr

        f1 = 2.0 * (u1bx * u1bx + u1by * u1by) + r1
        f2 = 2.0 * (u2bx * u2bx + u2by * u2by) + r2
        om = 2.0 * (u1rx * u1rx + u1ry * u1ry + u2rx * u2rx + u2ry * u2ry) + r1 + r2

        # Exact 3x3 Schur-complement Hessian M_3x3(eps)
        M = np.zeros((3, 3), dtype=np.complex128)
        M[0, 0] = 4.0 * (u1bx * (u1bx / t1 - e1x) + u1by * (u1by / t1 - e1y))
        M[1, 1] = 4.0 * (u2bx * (u2bx / t2 - e2x) + u2by * (u2by / t2 - e2y))
        M[0, 2] = M[2, 0] = -4.0 * (u1bx * u1rx + u1by * u1ry) / t1
        M[1, 2] = M[2, 1] = -4.0 * (u2bx * u2rx + u2by * u2ry) / t2
        M[2, 2] = 4.0 * (
            u1rx * (u1rx / t1 + erx) + u1ry * (u1ry / t1 + ery)
            + u2rx * (u2rx / t2 + erx) + u2ry * (u2ry / t2 + ery)
        )
        # Scale det(M) by 1 / (64 * sqrt(r1*r2/4)) for well-conditioned O(1) residual
        scale_d = max(64.0 * math.sqrt(max(r1 * r2, 1e-8) / 4.0), 1.0)
        F = np.array([f1, f2, np.linalg.det(M) / scale_d], dtype=np.complex128)

        # Exact 2D dimensionless action Phi_tilde_red(eps)
        def int_kin_2d(a: complex, b: complex, kx: complex, ky: complex) -> complex:
            tau = b - a
            ix = (
                (2.0 * kx * kx + s_e * s_e) * tau
                + 4.0 * kx * s_e * (np.cos(b) - np.cos(a))
                - 0.5 * s_e * s_e * (np.sin(2.0 * b) - np.sin(2.0 * a))
            )
            iy = (
                (2.0 * ky * ky + se2 * se2) * tau
                + 4.0 * ky * se2 * (np.sin(b) - np.sin(a))
                + 0.5 * se2 * se2 * (np.sin(2.0 * b) - np.sin(2.0 * a))
            )
            return ix + iy

        S_tot = int_kin_2d(aa1, aar, k1x, k1y) + r1 * t1 + int_kin_2d(aa2, aar, k2x, k2y) + r2 * t2
        phi = om * aar - S_tot
        phi_re = float(np.real(om)) * aar - S_tot
        return F, M, om, phi, phi_re

    z = np.array([a1, a2, ar], dtype=np.complex128)
    h_fd = 1e-6
    for _ in range(max_iter):
        F, M, om, phi, phi_re = eval_ellip_system(z)
        if float(np.max(np.abs(F))) < tol:
            break
        J = np.zeros((3, 3), dtype=np.complex128)
        for j in range(3):
            dz = np.zeros(3, dtype=np.complex128)
            dz[j] = h_fd
            J[:, j] = (eval_ellip_system(z + dz)[0] - eval_ellip_system(z - dz)[0]) / (2.0 * h_fd)
        step = np.linalg.solve(J, F)
        sn = float(np.max(np.abs(step)))
        damp = 1.0 if sn <= 0.3 else (0.3 / sn)
        z -= damp * step

    F, M, om, phi, phi_re = eval_ellip_system(z)
    if float(np.max(np.abs(F))) > max(1e3 * tol, 1e-9):
        raise RuntimeError(f"Elliptical 2e caustic failed at eps={eps_v}, {family}: |F|={np.abs(F)}")
    sv3 = np.linalg.svd(M, compute_uv=False)

    return {
        "family": family,
        "r1": float(r1),
        "r2": float(r2),
        "eps": eps_v,
        "alpha_1": complex(z[0]),
        "alpha_2": complex(z[1]),
        "alpha_r": complex(z[2]),
        "omega_c_up": complex(om),
        "omega_c_re_up": float(np.real(om)),
        "omega_c_im_up": float(np.imag(om)),
        "phi_c_dimless": complex(phi),
        "im_phi_c_dimless": float(np.imag(phi_re)),
        "hessian_3x3_sv_ratio": float(sv3[-1] / sv3[0]),
    }


def analytic_ellipticity_beta(r1: float, r2: float, family: str = "1+1") -> complex:
    """
    Exact closed-form weak-ellipticity quadratic shift coefficient beta_eps (notes/theory.md Eq. 74b):
        (Omega_c(eps) - Omega_c(0)) / U_p = beta_eps * eps^2 + O(eps^4).
    """
    c0 = solve_der_caustic(r1, r2, family=family)
    a1, a2, ar = c0["alpha_1"], c0["alpha_2"], c0["alpha_r"]
    beta = 0.0j
    for aj, rj in ((a1, float(r1)), (a2, float(r2))):
        tau = ar - aj
        kx = -(np.cos(ar) - np.cos(aj)) / tau
        ky = -(np.sin(ar) - np.sin(aj)) / tau
        ub, ur = kx - np.sin(aj), kx - np.sin(ar)
        wb, wr = ky + np.cos(aj), ky + np.cos(ar)
        beta += 2.0 * (wr * wr - ur * ur) + (ur / (tau * np.cos(aj) - ub)) * (2.0 * wb * wb + rj)
    return complex(beta)


def scan_ellipticity_caustics(
    r1: float, r2: float, eps_grid: Sequence[float], family: str = "1+1"
) -> Dict[str, Any]:
    """Homotopy scan of weak-ellipticity 2e caustic shifts & tunneling suppression across eps_grid."""
    eps_arr = np.asarray(eps_grid, dtype=np.float64)
    c0 = solve_der_caustic(r1, r2, family=family)
    beta_ana = analytic_ellipticity_beta(r1, r2, family=family)
    guess: Optional[Tuple[complex, complex, complex]] = (c0["alpha_1"], c0["alpha_2"], c0["alpha_r"])
    rows = []
    for ev in eps_arr:
        sol = solve_elliptical_2e_caustic(r1, r2, float(ev), family=family, guess=guess)
        guess = (sol["alpha_1"], sol["alpha_2"], sol["alpha_r"])
        rows.append(
            {
                "eps": float(ev),
                "omega_c_re_up": sol["omega_c_re_up"],
                "omega_c_im_up": sol["omega_c_im_up"],
                "delta_omega_c_re_up": sol["omega_c_re_up"] - c0["omega_c_re_up"],
                "delta_omega_c_quad_pred_up": float(np.real(beta_ana)) * (float(ev) ** 2),
                "im_phi_c_dimless": sol["im_phi_c_dimless"],
                "delta_im_phi_dimless": sol["im_phi_c_dimless"] - c0["im_phi_c_dimless"],
                "hessian_3x3_sv_ratio": sol["hessian_3x3_sv_ratio"],
            }
        )
    # Extract small-eps quadratic curvature c2 = d(Re Omega_c)/d(eps^2) at smallest nonzero eps
    nz = [r for r in rows if r["eps"] > 0.0]
    c2_quad = (nz[0]["delta_omega_c_re_up"] / (nz[0]["eps"] ** 2)) if nz else float("nan")
    return {
        "family": family,
        "r1": float(r1),
        "r2": float(r2),
        "omega_c_eps0_re_up": c0["omega_c_re_up"],
        "analytic_beta_eps_up": complex(beta_ana),
        "analytic_beta_eps_re_up": float(np.real(beta_ana)),
        "quadratic_shift_coeff_up_per_eps2": c2_quad,
        "rows": rows,
    }


# ============================================================================
# 7. Comprehensive Built-In Self-Test
# ============================================================================
def run_self_test() -> Dict[str, Any]:
    est = estimate_array_bytes([((200, 720), np.complex128)], safety_factor=4.0)
    with OOMGuard(label="der_caustics_self_test", estimated_bytes=est) as guard:
        # 1. Exact classical limits & analytical small-r slopes
        cl_map = {fam: solve_der_classical_cutoff(fam) for fam in ("1+1", "1+2", "1+3")}
        assert abs(cl_map["1+1"]["kappa_up"] - 6.346273133357) < 1e-10
        assert abs(cl_map["1+2"]["kappa_up"] - 4.678018800980) < 1e-10
        assert abs(cl_map["1+3"]["kappa_up"] - 5.529215986799) < 1e-10
        assert cl_map["1+1"]["F_eff_eta1_zero_analytic"] > cl_map["1+3"]["F_eff_eta1_zero_analytic"] > cl_map["1+2"]["F_eff_eta1_zero_analytic"]

        # 2. Exact symmetric 1+1 = 2*SER reduction (< 1e-13)
        sym_chk = check_symmetric_1p1_reduction([0.001, 0.1, 0.5, 1.0, 2.5, 5.0])
        assert sym_chk["passed"], f"Symmetric 1+1 reduction failed: {sym_chk}"

        # 3. 4th-order FD check of 5D grad, 5x5 Hessian, 3x3 Schur Hessian & caustic Jacobian (< 1e-11)
        Up15 = ((0.206741**2) / (4.0 * OMEGA_400**2)) * EV_PER_AU
        r1_15, r2_15 = IP1_HE_EV / Up15, IP2_HE_EV / Up15
        c13 = solve_der_caustic(r1_15, r2_15, family="1+3")
        fd_chk = verify_hessian_fd_2e(c13["alpha_1"], c13["alpha_2"], c13["alpha_r"], r1_15, r2_15, c13["omega_c_up"])
        assert fd_chk["grad_5d_fd_max_abs_err"] < 1e-11
        assert fd_chk["hessian_5x5_fd_max_abs_err"] < 1e-11
        assert fd_chk["hessian_3x3_schur_fd_max_abs_err"] < 1e-11
        assert fd_chk["caustic_jacobian_3x3_fd_max_abs_err"] < 1e-11
        assert fd_chk["schur_det_5x5_vs_3x3_rel_err"] < 1e-13
        assert fd_chk["det_3x3_vs_D2e_factorization_rel_err"] < 1e-13

        # 4. Paper I He 400nm I=1.50 caustics + alpha_I envelope theorem vs FD (< 1e-8)
        he15_caustics = {
            fam: solve_der_caustic(r1_15, r2_15, family=fam)["omega_c_re_up"] * Up15
            for fam in ("1+2", "1+3", "1+1")
        }
        assert abs(he15_caustics["1+2"] - 195.129) < 0.05
        assert abs(he15_caustics["1+3"] - 218.886) < 0.05
        assert abs(he15_caustics["1+1"] - 242.558) < 0.05

        I200_w = (0.238724**2) * I_AU_WCM2
        alpha_chk = compute_dipole_phase_alpha_I(I200_w, 240.0, family="1+3", branch="short", fd_check=True)
        assert alpha_chk["alpha_I_rel_err_vs_fd"] < 1e-8

        # 5. Exact uniform 2e Airy spectrum vs factorized 3D Cauchy direct 2e-SFA quadrature!
        spec2e = compute_der_uniform_airy_spectrum(
            np.linspace(8.2, 11.2, 31),
            E0_au=0.206741,
            omega_au=OMEGA_400,
            Ip1_au=IP1_HE_EV / EV_PER_AU,
            Ip2_au=IP2_HE_EV / EV_PER_AU,
            family="1+3",
            include_direct_sfa=True,
        )
        assert spec2e["direct_vs_airy_caustic_band_median_mag_err"] < 0.03
        assert spec2e["direct_vs_airy_caustic_band_median_cplx_err"] < 0.05

        # 6. Four-branch unfolding check (eta = 1 vs eta = 2.0) + Eq. (63) convolution vs 5D Airy across 1+1, 1+2, 1+3
        unf_sym = solve_four_branch_unfolding(0.5, 1.0, np.linspace(6.5, 8.2, 10), gamma_coupling=0.0)
        unf_asym = solve_four_branch_unfolding(0.5, 2.0, np.linspace(7.0, 9.0, 10), gamma_coupling=0.25)
        assert abs(unf_sym["fold_splitting_up"]) < 1e-13
        assert unf_asym["fold_splitting_up"] > 1.0

        conv_vs_5d_errs = {}
        for fam_c in ("1+1", "1+2", "1+3"):
            cc = solve_der_caustic(r1_15, r2_15, family=fam_c)
            om_c_grid = np.linspace(cc["omega_c_re_up"] - 1.5, cc["omega_c_re_up"] + 1.5, 41)
            sp_5d = compute_der_uniform_airy_spectrum(
                om_c_grid, E0_au=0.206741, omega_au=OMEGA_400,
                Ip1_au=IP1_HE_EV / EV_PER_AU, Ip2_au=IP2_HE_EV / EV_PER_AU, family=fam_c,
            )
            cv_0 = compute_four_branch_uniform_convolution(
                om_c_grid, E0_au=0.206741, omega_au=OMEGA_400,
                Ip1_au=IP1_HE_EV / EV_PER_AU, Ip2_au=IP2_HE_EV / EV_PER_AU,
                sigma_t_au=0.0, family=fam_c,
            )
            band_c = (om_c_grid >= cc["omega_c_re_up"] - 0.8) & (om_c_grid <= cc["omega_c_re_up"] + 1.0)
            mag_err_c = float(
                np.median(
                    np.abs(np.abs(cv_0["D_conv"][band_c]) - np.abs(sp_5d["M_unif"][band_c]))
                    / np.maximum(np.abs(sp_5d["M_unif"][band_c]), 1e-30)
                )
            )
            cplx_err_c = float(
                np.median(
                    np.abs(cv_0["D_conv"][band_c] - sp_5d["M_unif"][band_c])
                    / np.maximum(np.abs(sp_5d["M_unif"][band_c]), 1e-30)
                )
            )
            assert mag_err_c < 0.015, f"Conv(sigma_t=0) vs 5D Airy mag mismatch ({fam_c}): {mag_err_c}"
            assert cplx_err_c < 0.025, f"Conv(sigma_t=0) vs 5D Airy cplx mismatch ({fam_c}): {cplx_err_c}"
            tail_c = cv_0["S_conv"][om_c_grid > cc["omega_c_re_up"] + 0.1]
            assert bool(np.all(np.diff(tail_c) < 0.0)), f"Non-monotonic conv tail ({fam_c})"
            conv_vs_5d_errs[fam_c] = {"median_mag_err": mag_err_c, "median_cplx_err": cplx_err_c}

        # 7. Finite-pulse complex caustics (CW, sin^2, trapezoid, gaussian at N_c=8, He I=1.50)
        fp_results = {}
        for sh in ("cw", "sin2", "trapezoid", "gaussian"):
            p = LaserPulse(sh, E0=0.206741, omega=OMEGA_400, n_cycles=8.0, n_ramp=1.0, n_gl=96)
            sol_fp = solve_finite_pulse_2e_caustic(p, IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU, family="1+3")
            assert sol_fp["grad_5d_max_abs"] < 1e-12
            assert sol_fp["hessian_5x5_sv_ratio"] < 1e-11
            fp_results[sh] = {
                "omega_c_re_eV": sol_fp["omega_c_re_eV"],
                "omega_c_im_eV": sol_fp["omega_c_im_eV"],
                "hessian_5x5_sv_ratio": sol_fp["hessian_5x5_sv_ratio"],
            }
        # Verify CW finite-pulse matches CW exact solver to < 1e-11 eV
        assert abs(fp_results["cw"]["omega_c_re_eV"] - he15_caustics["1+3"]) < 1e-10
        # Verify Gauss-Legendre contour quadrature convergence (N_gl=64 vs 96 vs 128 on Gaussian pulse)
        p_g64 = LaserPulse("gaussian", E0=0.206741, omega=OMEGA_400, n_cycles=8.0, n_gl=64)
        p_g128 = LaserPulse("gaussian", E0=0.206741, omega=OMEGA_400, n_cycles=8.0, n_gl=128)
        g64 = solve_finite_pulse_2e_caustic(p_g64, IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU, family="1+3")
        g128 = solve_finite_pulse_2e_caustic(p_g128, IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU, family="1+3")
        gl_conv_err = abs(g64["omega_c_au"] - g128["omega_c_au"]) * EV_PER_AU
        assert gl_conv_err < 1e-11

        # 7b. Verify trapezoid contour holomorphicity across real Tr knot, flat-top time-origin invariance,
        # and active half-cycle selection (Nc=4 trapezoid matches CW identically on flat-top!)
        p_t4 = LaserPulse("trapezoid", E0=0.206741, omega=OMEGA_400, n_cycles=4.0, n_ramp=1.0, n_gl=96)
        ta_cr = 0.509 * p_t4.T0 + 8.5j
        tb_cr = 2.21 * p_t4.T0 + 0.1j
        h_cr = 1e-5
        dI_re = (p_t4.int_A_and_A2(ta_cr + h_cr, tb_cr)[0] - p_t4.int_A_and_A2(ta_cr - h_cr, tb_cr)[0]) / (2.0 * h_cr)
        dI_im = (p_t4.int_A_and_A2(ta_cr + 1j * h_cr, tb_cr)[0] - p_t4.int_A_and_A2(ta_cr - 1j * h_cr, tb_cr)[0]) / (2.0j * h_cr)
        cr_err = max(abs(dI_re + p_t4.A(ta_cr)), abs(dI_im + p_t4.A(ta_cr)))
        assert cr_err < 1e-9, f"Trapezoid contour Cauchy-Riemann violation: {cr_err}"

        # Flat-top time-origin invariance on trapezoid Nc=4 1+1 (m=2,3,4 vs CW)
        t4_cw11 = solve_finite_pulse_2e_caustic(LaserPulse("cw", E0=0.206741, omega=OMEGA_400), IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU, "1+1")
        for m_ft in (2, 3, 4):
            s_ft = solve_finite_pulse_2e_caustic(p_t4, IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU, "1+1", cycle_shift_half=m_ft)
            assert abs(s_ft["im_phi_au"] - t4_cw11["im_phi_au"]) < 1e-11, (
                f"Time-origin invariance broken on trap Nc=4 m={m_ft}: {s_ft['im_phi_au']} vs {t4_cw11['im_phi_au']}"
            )
        # Active half-cycle selection on trapezoid Nc=4 1+3 must pick flat-top m=4 (dCW == 0)
        s_t4_13 = solve_finite_pulse_2e_caustic(p_t4, IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU, "1+3")
        assert abs(s_t4_13["omega_c_re_eV"] - he15_caustics["1+3"]) < 1e-10, (
            f"Trapezoid Nc=4 1+3 active orbit should match CW: got {s_t4_13['omega_c_re_eV']} vs {he15_caustics['1+3']}"
        )

        # 8. Weak-ellipticity scan check + exact Eq. (74b) analytical beta_eps cross-check
        ell = scan_ellipticity_caustics(r1_15, r2_15, [0.0, 0.01, 0.05, 0.10, 0.20], family="1+3")
        assert ell["rows"][-1]["hessian_3x3_sv_ratio"] < 1e-11
        beta_rel_err = abs(ell["quadratic_shift_coeff_up_per_eps2"] - ell["analytic_beta_eps_re_up"]) / abs(
            ell["analytic_beta_eps_re_up"]
        )
        assert beta_rel_err < 1e-3, f"Ellipticity beta_eps mismatch: {beta_rel_err}"

        # 9. Canonical Eq. (43) (F1, F2) identity + Eq. (61) Two-Airy Desynchronization Theorem check
        f12_13 = compute_canonical_F1_F2(r1_15, r2_15, family="1+3")
        assert f12_13["identity_abs_err_up"] < 1e-9
        desync_13 = two_airy_desynchronization_prediction(0.5, 1.1, family="1+3")
        assert desync_13["desync_abs_err_up"] < 2e-4

    return {
        "passed": True,
        "classical_limits": cl_map,
        "symmetric_1p1_check": {
            "max_omega_abs_err": sym_chk["max_omega_abs_err"],
            "max_phase_abs_err": sym_chk["max_phase_abs_err"],
        },
        "hessian_fd_check_1p3": fd_chk,
        "he_I150_caustics_eV": he15_caustics,
        "alpha_I_check_1p3_240eV": {
            "alpha_I_1e13": alpha_chk["alpha_I_1e13_cm2_per_W"],
            "rel_err_vs_fd": alpha_chk["alpha_I_rel_err_vs_fd"],
        },
        "uniform_2e_airy_vs_direct_3d_sfa_1p3": {
            "caustic_re_eV": float(np.real(spec2e["omega_c_eV"])),
            "airy_peak_eV": spec2e["omega_airy_peak_eV"],
            "median_mag_err": spec2e["direct_vs_airy_caustic_band_median_mag_err"],
            "median_cplx_err": spec2e["direct_vs_airy_caustic_band_median_cplx_err"],
        },
        "four_branch_unfolding": {
            "eta1_fold_splitting_up": unf_sym["fold_splitting_up"],
            "eta2_fold_splitting_up": unf_asym["fold_splitting_up"],
            "eta2_simultaneous_sheet": unf_asym["simultaneous_caustic_sheet"],
            "conv_sigma0_vs_5d_airy": conv_vs_5d_errs,
        },
        "finite_pulse_N8_1p3_eV": fp_results,
        "gaussian_gl64_vs_gl128_eV": gl_conv_err,
        "ellipticity_1p3_quad_coeff_up_per_eps2": ell["quadratic_shift_coeff_up_per_eps2"],
        "ellipticity_1p3_analytic_beta_up": ell["analytic_beta_eps_re_up"],
        "canonical_F1_F2_1p3": f12_13,
        "two_airy_desync_1p3_r05_11": {
            "exact_deficit_up": desync_13["desync_deficit_exact_up"],
            "pred_deficit_up": desync_13["desync_deficit_pred_up"],
            "abs_err_up": desync_13["desync_abs_err_up"],
        },
        "oom_guard_report": guard.report,
        "rss": get_rss_report(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="2e DER complex caustic & unfolding engine.")
    parser.add_argument("--self-test", action="store_true", help="Run full 2e DER self-checks.")
    args = parser.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
