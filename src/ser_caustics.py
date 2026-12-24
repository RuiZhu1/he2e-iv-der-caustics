#!/usr/bin/env python3
"""
Exact 1e Single-Electron Recombination (SER) Complex Saddle-Point Caustic & Diffraction Solver
==============================================================================================
Mandatory Gate #1 benchmark engine recovering Lewenstein et al. (PRA 49, 2117, 1994):
    hbar * Omega_c^SER = kappa_SER * U_p + F_SER(r) * I_p,   r = I_p / U_p,
    kappa_SER = 3.173136566679...,   F_SER(0+) = 1 - cos(a_r0)/cos(a_i0) = 1.324088820140...

Features:
  1. Exact analytical 3D action gradient, exact 3x3 Hessian H_3x3, exact 2x2 Schur-complement
     Hessian M_2x2, and independent finite-difference cross-check helper.
  2. Factored non-degenerate fold-caustic Newton-Raphson solver with exact analytical 2x2
     Jacobian + homotopy continuation across r in [0, 5.0] (smoothly extending to r = 0+).
  3. Exact Chester-Friedman-Ursell (CFU) uniform Airy diffraction amplitude & spectrum across
     the plateau, caustic fold, and cutoff tail, with analytical Airy scale Delta_Airy and
     independent Cauchy-deformed 2D direct 1e-SFA quadrature validation.
  4. Exact finite-pulse (8-cycle sin^2, trapezoidal, Gaussian) 1e SER classical/complex
     envelope comparison and loader comparing against verified 3D SAE TDSE benchmarks in
     legacy_code/p1_lineshine_3d_benchmarks/.

Conventions (atomic units hbar = m_e = e = 1):
    E_z(t) = E_0 cos(omega t),   A_z(t) = -(E_0 / omega) sin(omega t),
    U_p    = E_0^2 / (4 omega^2),   k = p / (E_0 / omega) = p / (2 sqrt(U_p)),
    Phi_1e(p, t_i, t_r; Omega) = Omega t_r - int_{t_i}^{t_r} [1/2 (p + A_z(t))^2 + I_p] dt.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import airy

# Support running both as `python src/ser_caustics.py` and `from src import ser_caustics`
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.oom_guard import OOMGuard, PROJECT_ROOT, estimate_array_bytes, get_rss_report

# Exact atomic-unit constants matching legacy_code/p1_audit_layer2.py & p1_audit_swarm_numerics.py
EV_PER_AU = 27.211386245988
I_AU_WCM2 = 3.5094452e16
OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
IP1_HE_EV = 24.5874
IP2_HE_EV = 54.4178
I0_HE_EV = IP1_HE_EV + IP2_HE_EV
IP1_HE_AU = IP1_HE_EV / EV_PER_AU

# Exact first Airy maximum: Ai'(-1.018792971647471) = 0
AIRY_FIRST_MAX_ZETA = -1.018792971647471

# Classical CW cutoff seeds (alpha_i, alpha_r) for return orders n = 1, 2, 3
_CLASSICAL_SEEDS: Dict[int, Tuple[float, float]] = {
    1: (0.313407547454, 4.398981432931),
    2: (0.1496, 7.625),
    3: (0.1008, 10.785),
}


# ============================================================================
# 1. Exact 1e CW Action, 3D Gradient, 3x3 Hessian & 2x2 Schur Complement
# ============================================================================
def k_stationary(alpha_i: complex, alpha_r: complex) -> complex:
    """Dimensionless stationary canonical momentum k_st = -(cos(a_r) - cos(a_i)) / (a_r - a_i)."""
    return -(np.cos(alpha_r) - np.cos(alpha_i)) / (alpha_r - alpha_i)


def int_kinetic_dimless(alpha_i: complex, alpha_r: complex, k: Optional[complex] = None) -> complex:
    """Exact integral int_{a_i}^{a_r} 2 (k - sin(a))^2 da."""
    tau = alpha_r - alpha_i
    if k is None:
        k = k_stationary(alpha_i, alpha_r)
    return (
        (2.0 * k * k + 1.0) * tau
        + 4.0 * k * (np.cos(alpha_r) - np.cos(alpha_i))
        - 0.5 * (np.sin(2.0 * alpha_r) - np.sin(2.0 * alpha_i))
    )


def action_phi_3d_dimless(
    k: complex, alpha_i: complex, alpha_r: complex, r: float, omega_up: complex
) -> complex:
    """Dimensionless 3D action Phi_tilde(k, a_i, a_r) = (omega/U_p) * Phi_1e."""
    tau = alpha_r - alpha_i
    return omega_up * alpha_r - (int_kinetic_dimless(alpha_i, alpha_r, k=k) + r * tau)


def action_phi_red_dimless(
    alpha_i: complex, alpha_r: complex, r: float, omega_up: complex
) -> complex:
    """Reduced 2D dimensionless action Phi_tilde_red(a_i, a_r) at k = k_st(a_i, a_r)."""
    k = k_stationary(alpha_i, alpha_r)
    return action_phi_3d_dimless(k, alpha_i, alpha_r, r, omega_up)


def grad_3d_dimless(
    k: complex, alpha_i: complex, alpha_r: complex, r: float, omega_up: complex
) -> np.ndarray:
    """Exact analytical 3D gradient d Phi_tilde / d(k, a_i, a_r)."""
    tau = alpha_r - alpha_i
    ui = k - np.sin(alpha_i)
    ur = k - np.sin(alpha_r)
    d_k = -4.0 * (k * tau + np.cos(alpha_r) - np.cos(alpha_i))
    d_ai = 2.0 * ui * ui + r
    d_ar = omega_up - (2.0 * ur * ur + r)
    return np.array([d_k, d_ai, d_ar], dtype=np.complex128)


def hessian_3x3_dimless(k: complex, alpha_i: complex, alpha_r: complex) -> np.ndarray:
    """Exact analytical 3x3 Hessian H_3x3 = nabla^2_{(k, a_i, a_r)} Phi_tilde."""
    tau = alpha_r - alpha_i
    ui = k - np.sin(alpha_i)
    ur = k - np.sin(alpha_r)
    ci = np.cos(alpha_i)
    cr = np.cos(alpha_r)
    return np.array(
        [
            [-4.0 * tau, 4.0 * ui, -4.0 * ur],
            [4.0 * ui, -4.0 * ui * ci, 0.0],
            [-4.0 * ur, 0.0, 4.0 * ur * cr],
        ],
        dtype=np.complex128,
    )


def hessian_2x2_schur_dimless(alpha_i: complex, alpha_r: complex) -> np.ndarray:
    """Exact analytical 2x2 Schur-complement Hessian M_2x2 = nabla^2_{(a_i, a_r)} Phi_tilde_red."""
    tau = alpha_r - alpha_i
    ci, si = np.cos(alpha_i), np.sin(alpha_i)
    cr, sr = np.cos(alpha_r), np.sin(alpha_r)
    k = -(cr - ci) / tau
    ui = k - si
    ur = k - sr
    return np.array(
        [
            [4.0 * ui * (ui / tau - ci), -4.0 * ui * ur / tau],
            [-4.0 * ui * ur / tau, 4.0 * ur * (ur / tau + cr)],
        ],
        dtype=np.complex128,
    )


def verify_hessian_fd_1e(
    alpha_i: complex, alpha_r: complex, r: float, omega_up: complex, eps: float = 1e-4
) -> Dict[str, float]:
    """Independent 4th-order centered finite-difference cross-check of 3D grad, 3x3 Hessian, and 2x2 Schur Hessian."""
    k = k_stationary(alpha_i, alpha_r)
    z3 = np.array([k, alpha_i, alpha_r], dtype=np.complex128)
    g_ana = grad_3d_dimless(k, alpha_i, alpha_r, r, omega_up)
    H3_ana = hessian_3x3_dimless(k, alpha_i, alpha_r)
    M2_ana = hessian_2x2_schur_dimless(alpha_i, alpha_r)

    def fd4(fn, z, j, h):
        dz = np.zeros_like(z)
        dz[j] = h
        return (-fn(z + 2.0 * dz) + 8.0 * fn(z + dz) - 8.0 * fn(z - dz) + fn(z - 2.0 * dz)) / (12.0 * h)

    g_fd = np.zeros(3, dtype=np.complex128)
    H3_fd = np.zeros((3, 3), dtype=np.complex128)
    for j in range(3):
        g_fd[j] = fd4(lambda v: action_phi_3d_dimless(v[0], v[1], v[2], r, omega_up), z3, j, eps)
        H3_fd[:, j] = fd4(lambda v: grad_3d_dimless(v[0], v[1], v[2], r, omega_up), z3, j, eps)

    # 2x2 Schur Hessian from direct 4th-order FD of reduced 2D gradient
    def grad_red(v: np.ndarray) -> np.ndarray:
        kk = k_stationary(v[0], v[1])
        return np.array(
            [2.0 * (kk - np.sin(v[0])) ** 2 + r, omega_up - (2.0 * (kk - np.sin(v[1])) ** 2 + r)],
            dtype=np.complex128,
        )

    z2 = np.array([alpha_i, alpha_r], dtype=np.complex128)
    M2_fd = np.zeros((2, 2), dtype=np.complex128)
    M2_fd[:, 0] = fd4(grad_red, z2, 0, eps)
    M2_fd[:, 1] = fd4(grad_red, z2, 1, eps)

    # Exact Schur identity: det(H_3x3) == (-4*tau) * det(M_2x2)
    tau = alpha_r - alpha_i
    det_h3 = np.linalg.det(H3_ana)
    det_schur = (-4.0 * tau) * np.linalg.det(M2_ana)
    schur_rel = float(abs(det_h3 - det_schur) / max(abs(det_h3), abs(det_schur), 1.0))

    return {
        "grad_3d_fd_max_abs_err": float(np.max(np.abs(g_ana - g_fd))),
        "hessian_3x3_fd_max_abs_err": float(np.max(np.abs(H3_ana - H3_fd))),
        "hessian_2x2_fd_max_abs_err": float(np.max(np.abs(M2_ana - M2_fd))),
        "schur_det_identity_rel_err": schur_rel,
    }


# ============================================================================
# 2. Exact Analytical Fold-Caustic Solver & Homotopy Continuation
# ============================================================================
def _fold_residual_and_jacobian(
    alpha_i: complex, alpha_r: complex, r: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Non-degenerate exact fold-caustic equations for physical tunneling branch Im(alpha_i) >= 0:
        g1(a_i, a_r) = u_i + i * sqrt(r/2) = 0   (exact factor of 2*u_i^2 + r = 0, regular at r=0)
        D_1e(a_i, a_r) = (u_i * cos(a_r) - u_r * cos(a_i)) / tau - cos(a_i) * cos(a_r) = 0
                         (exact factor of det(M_2x2) = 16 * u_i * u_r * D_1e)
    Returns (F, J) with exact analytical 2x2 Jacobian J = d(g1, D_1e) / d(a_i, a_r).
    """
    tau = alpha_r - alpha_i
    ci, si = np.cos(alpha_i), np.sin(alpha_i)
    cr, sr = np.cos(alpha_r), np.sin(alpha_r)
    k = -(cr - ci) / tau
    ui = k - si
    ur = k - sr

    # Sign of u_i for Im(a_i) > 0: since u_i ~ -i * Im(a_i) * cos(Re(a_i)),
    # for first-half-cycle birth cos(Re(a_i)) > 0 => u_i = -i * sqrt(r/2).
    target_ui = -1j * math.sqrt(max(float(r), 0.0) / 2.0)
    g1 = ui - target_ui
    num = ui * cr - ur * ci
    D = num / tau - ci * cr

    dui_dai = ui / tau - ci
    dui_dar = -ur / tau
    dur_dai = ui / tau
    dur_dar = -ur / tau - cr

    dD_dai = (dui_dai * cr - dur_dai * ci + ur * si) / tau + num / (tau * tau) + si * cr
    dD_dar = (dui_dar * cr - ui * sr - dur_dar * ci) / tau - num / (tau * tau) + ci * sr

    F = np.array([g1, D], dtype=np.complex128)
    J = np.array([[dui_dai, dui_dar], [dD_dai, dD_dar]], dtype=np.complex128)
    return F, J


def _cubic_mode_derivative_1e(
    alpha_i: complex, alpha_r: complex, v: np.ndarray, h: float = 1e-5
) -> complex:
    """
    Compute third directional derivative Phi_tilde_red'''(z_c)[v, v, v] along the caustic null
    vector v = (v_i, v_r) via centered 2nd difference of the analytical 2x2 Hessian contraction
    q(s) = v^T M(z_c + s v) v:  q'(0) = Phi'''[v, v, v] (exact to O(h^2) ~ 1e-10, 4th order O(h^4) ~ 1e-14).
    """
    v = np.asarray(v, dtype=np.complex128)

    def q(s: float) -> complex:
        M = hessian_2x2_schur_dimless(alpha_i + s * v[0], alpha_r + s * v[1])
        return complex(v @ (M @ v))

    # 4th-order Richardson centered first derivative
    d1 = (q(h) - q(-h)) / (2.0 * h)
    d2 = (q(2.0 * h) - q(-2.0 * h)) / (4.0 * h)
    return (4.0 * d1 - d2) / 3.0


def solve_ser_classical_cutoff(return_order: int = 1, tol: float = 1e-14) -> Dict[str, float]:
    """Solve exact r = 0 classical SER cutoff and exact analytical small-r slope F_SER(0+)."""
    if return_order not in _CLASSICAL_SEEDS:
        raise ValueError(f"Unsupported return_order={return_order}; choose 1, 2, or 3")
    ai, ar = map(complex, _CLASSICAL_SEEDS[return_order])
    for _ in range(60):
        F, J = _fold_residual_and_jacobian(ai, ar, 0.0)
        if max(abs(F[0]), abs(F[1])) < tol:
            break
        step = np.linalg.solve(J, F)
        ai -= step[0]
        ar -= step[1]
    F_fin, _ = _fold_residual_and_jacobian(ai, ar, 0.0)
    if max(abs(F_fin[0]), abs(F_fin[1])) > 1e-12:
        raise RuntimeError(f"Classical SER cutoff failed to converge: |F|={np.abs(F_fin)}")

    ai_r = float(np.real(ai))
    ar_r = float(np.real(ar))
    k0 = float(np.real(k_stationary(ai_r, ar_r)))
    ur0 = k0 - math.sin(ar_r)
    kappa = 2.0 * ur0 * ur0
    # Exact analytical perturbation coefficients (notes/theory.md Eqs. 16, 18, 19):
    #   F_SER(0+) = 1 - cos(a_r0)/cos(a_i0) = 1.3240888201
    #   c_3       = -(sqrt(2)/3) * cos(a_r0) * sin(a_i0) / cos(a_i0)^3 = +0.0520486629
    F_zero = 1.0 - math.cos(ar_r) / math.cos(ai_r)
    c3_imag = -(math.sqrt(2.0) / 3.0) * math.cos(ar_r) * math.sin(ai_r) / (math.cos(ai_r) ** 3)
    return {
        "return_order": int(return_order),
        "alpha_i_rad": ai_r,
        "alpha_r_rad": ar_r,
        "tau_rad": ar_r - ai_r,
        "k_st": k0,
        "kappa_up": kappa,
        "F_ser_zero_plus": F_zero,
        "c3_imag_analytic": c3_imag,
        "residual_max": float(max(abs(F_fin[0]), abs(F_fin[1]))),
    }


def ser_marginal_dOm_dIp(r: float, return_order: int = 1, tol: float = 1e-14) -> complex:
    """Exact all-r envelope identity d(Omega_c^SER)/d(Ip) = 1 + u_r / (tau*cos(a_i) - u_i) (Eq. 16)."""
    sol = solve_ser_caustic(r, return_order=return_order, tol=tol)
    ai, ar, tau, k = sol["alpha_i"], sol["alpha_r"], sol["tau"], sol["k_st"]
    ui, ur = k - np.sin(ai), k - np.sin(ar)
    return complex(1.0 + ur / (tau * np.cos(ai) - ui))


def solve_ser_caustic(
    r: float,
    guess: Optional[Tuple[complex, complex]] = None,
    return_order: int = 1,
    tol: float = 1e-14,
    max_iter: int = 60,
) -> Dict[str, Any]:
    """
    Solve exact complex 1e SER fold caustic at dimensionless r = I_p / U_p >= 0
    using analytical-Jacobian Newton-Raphson (with automatic homotopy from r=0 if guess is None).
    """
    r_val = float(r)
    if r_val < 0.0:
        raise ValueError(f"r = Ip/Up must be >= 0, got {r_val}")

    cl = solve_ser_classical_cutoff(return_order=return_order, tol=tol)
    if r_val == 0.0:
        ai, ar = complex(cl["alpha_i_rad"]), complex(cl["alpha_r_rad"])
    elif guess is None:
        # Smooth homotopy continuation in sqrt(r) from 0 to sqrt(r_val)
        ai, ar = complex(cl["alpha_i_rad"]), complex(cl["alpha_r_rad"])
        sr_max = math.sqrt(r_val)
        n_steps = max(4, int(math.ceil(sr_max / 0.25)))
        for s_idx in range(1, n_steps + 1):
            r_cur = (sr_max * s_idx / n_steps) ** 2
            ai, ar = _newton_ser_fold(ai, ar, r_cur, tol=tol, max_iter=max_iter)
    else:
        ai, ar = _newton_ser_fold(complex(guess[0]), complex(guess[1]), r_val, tol=tol, max_iter=max_iter)

    tau = ar - ai
    k = k_stationary(ai, ar)
    ui = k - np.sin(ai)
    ur = k - np.sin(ar)
    omega_c_up = 2.0 * ur * ur + r_val

    # Independent verification of full 3D gradient, 3x3 Hessian, and 2x2 Schur Hessian
    g3 = grad_3d_dimless(k, ai, ar, r_val, omega_c_up)
    H3 = hessian_3x3_dimless(k, ai, ar)
    M2 = hessian_2x2_schur_dimless(ai, ar)
    sv3 = np.linalg.svd(H3, compute_uv=False)
    u2, sv2, vh2 = np.linalg.svd(M2)
    sv3_ratio = float(sv3[-1] / sv3[0])
    sv2_ratio = float(sv2[-1] / sv2[0])

    # Null eigenvector of M2 (symmetric complex matrix: M2 @ v = 0)
    # Note: for complex symmetric M2, right singular vector vh2[-1].conj() satisfies M2 @ v = 0!
    v_null = vh2[-1].conj()
    if abs(v_null[1]) > 1e-12:
        v_null = v_null / v_null[1]  # normalize v_r = 1 for clean Airy curvature formula
    phi_uuu = _cubic_mode_derivative_1e(ai, ar, v_null)

    # Dimensionless Airy scale factor: Delta_Airy / U_p = (omega / U_p)^(2/3) * (phi_uuu / 2)^(1/3) / v_r
    # Store c_airy_dimless = (phi_uuu / 2)^(1/3) / v_r so Delta_Airy_au = omega^(2/3) * Up^(1/3) * c_airy_dimless
    # Check: Delta_Airy_au = (omega / v_r) * (Up * phi_uuu / (2 * omega))^(1/3) = omega^(2/3) * Up^(1/3) * (phi_uuu/2)^(1/3) / v_r
    c_airy = ((0.5 * phi_uuu) ** (1.0 / 3.0)) / v_null[1]

    F_ser = (
        float((np.real(omega_c_up) - cl["kappa_up"]) / r_val)
        if r_val > 0.0
        else cl["F_ser_zero_plus"]
    )
    return {
        "r": r_val,
        "return_order": int(return_order),
        "alpha_i": complex(ai),
        "alpha_r": complex(ar),
        "tau": complex(tau),
        "k_st": complex(k),
        "omega_c_up": complex(omega_c_up),
        "omega_c_re_up": float(np.real(omega_c_up)),
        "omega_c_im_up": float(np.imag(omega_c_up)),
        "kappa_classical_up": cl["kappa_up"],
        "F_ser": F_ser,
        "F_ser_zero_plus_analytic": cl["F_ser_zero_plus"],
        "grad_3d_max_abs": float(np.max(np.abs(g3))),
        "unfactored_f1_abs": float(abs(2.0 * ui * ui + r_val)),
        "det_M2_abs": float(abs(np.linalg.det(M2))),
        "hessian_3x3_sv_ratio": sv3_ratio,
        "hessian_2x2_sv_ratio": sv2_ratio,
        "phi_uuu_dimless": complex(phi_uuu),
        "c_airy_dimless": complex(c_airy),
        "c_airy_abs": float(abs(c_airy)),
    }


def _newton_ser_fold(
    ai: complex, ar: complex, r: float, tol: float = 1e-14, max_iter: int = 60
) -> Tuple[complex, complex]:
    for _ in range(max_iter):
        F, J = _fold_residual_and_jacobian(ai, ar, r)
        res = max(abs(F[0]), abs(F[1]))
        if res < tol:
            return ai, ar
        step = np.linalg.solve(J, F)
        # Mild damping only if step is huge
        sn = max(abs(step[0]), abs(step[1]))
        damp = 1.0 if sn <= 0.5 else (0.5 / sn)
        ai -= damp * step[0]
        ar -= damp * step[1]
    F_fin, _ = _fold_residual_and_jacobian(ai, ar, r)
    if max(abs(F_fin[0]), abs(F_fin[1])) > max(100.0 * tol, 1e-11):
        raise RuntimeError(f"SER fold Newton did not converge at r={r}: |F|={np.abs(F_fin)}")
    return ai, ar


def sweep_ser_caustic_homotopy(
    r_grid: Sequence[float], return_order: int = 1, tol: float = 1e-14
) -> Dict[str, Any]:
    """Track the exact 1e SER complex caustic across arbitrary r_grid via homotopy continuation."""
    r_arr = np.asarray(r_grid, dtype=np.float64)
    order_idx = np.argsort(r_arr)
    r_sorted = r_arr[order_idx]

    cl = solve_ser_classical_cutoff(return_order=return_order, tol=tol)
    n = len(r_sorted)
    alpha_i = np.empty(n, dtype=np.complex128)
    alpha_r = np.empty(n, dtype=np.complex128)
    omega_c = np.empty(n, dtype=np.complex128)
    F_ser = np.empty(n, dtype=np.float64)
    c_airy = np.empty(n, dtype=np.complex128)
    grad_err = np.empty(n, dtype=np.float64)
    sv3_ratio = np.empty(n, dtype=np.float64)

    guess: Optional[Tuple[complex, complex]] = (
        complex(cl["alpha_i_rad"]),
        complex(cl["alpha_r_rad"]),
    )
    prev_r = 0.0
    for idx, r_val in enumerate(r_sorted):
        # Insert internal homotopy steps if jump in sqrt(r) is large
        dsr = math.sqrt(max(r_val, 0.0)) - math.sqrt(max(prev_r, 0.0))
        if dsr > 0.30 and guess is not None:
            n_sub = int(math.ceil(dsr / 0.25))
            sr0 = math.sqrt(max(prev_r, 0.0))
            sr1 = math.sqrt(max(r_val, 0.0))
            ai_t, ar_t = guess
            for k_sub in range(1, n_sub):
                rk = (sr0 + (sr1 - sr0) * k_sub / n_sub) ** 2
                ai_t, ar_t = _newton_ser_fold(ai_t, ar_t, rk, tol=tol)
            guess = (ai_t, ar_t)
        sol = solve_ser_caustic(float(r_val), guess=guess, return_order=return_order, tol=tol)
        guess = (sol["alpha_i"], sol["alpha_r"])
        prev_r = float(r_val)

        alpha_i[idx] = sol["alpha_i"]
        alpha_r[idx] = sol["alpha_r"]
        omega_c[idx] = sol["omega_c_up"]
        F_ser[idx] = sol["F_ser"]
        c_airy[idx] = sol["c_airy_dimless"]
        grad_err[idx] = sol["grad_3d_max_abs"]
        sv3_ratio[idx] = sol["hessian_3x3_sv_ratio"]

    # Restore caller ordering
    inv_idx = np.argsort(order_idx)
    return {
        "r": r_sorted[inv_idx],
        "alpha_i": alpha_i[inv_idx],
        "alpha_r": alpha_r[inv_idx],
        "omega_c_up": omega_c[inv_idx],
        "F_ser": F_ser[inv_idx],
        "c_airy_dimless": c_airy[inv_idx],
        "grad_3d_max_abs": grad_err[inv_idx],
        "hessian_3x3_sv_ratio": sv3_ratio[inv_idx],
        "kappa_classical_up": cl["kappa_up"],
        "F_ser_zero_plus_analytic": cl["F_ser_zero_plus"],
    }


# ============================================================================
# 3. Saddle-Point Tracking & Exact Uniform Airy Diffraction Spectrum
# ============================================================================
def solve_ser_saddle_point(
    omega_up: float,
    r: float,
    guess: Tuple[complex, complex],
    tol: float = 1e-14,
    max_iter: int = 60,
) -> Dict[str, Any]:
    """Exact analytical-Jacobian Newton-Raphson solver for a 1e SER saddle point (a_i, a_r)."""
    ai, ar = complex(guess[0]), complex(guess[1])
    for _ in range(max_iter):
        tau = ar - ai
        ci, si = np.cos(ai), np.sin(ai)
        cr, sr = np.cos(ar), np.sin(ar)
        k = -(cr - ci) / tau
        ui, ur = k - si, k - sr
        f1 = 2.0 * ui * ui + r
        f2 = omega_up - (2.0 * ur * ur + r)
        if max(abs(f1), abs(f2)) < tol:
            break
        M = np.array(
            [
                [4.0 * ui * (ui / tau - ci), -4.0 * ui * ur / tau],
                [-4.0 * ui * ur / tau, 4.0 * ur * (ur / tau + cr)],
            ],
            dtype=np.complex128,
        )
        step = np.linalg.solve(M, np.array([f1, f2], dtype=np.complex128))
        sn = max(abs(step[0]), abs(step[1]))
        damp = 1.0 if sn <= 0.4 else (0.4 / sn)
        ai -= damp * step[0]
        ar -= damp * step[1]

    tau = ar - ai
    k = k_stationary(ai, ar)
    ui, ur = k - np.sin(ai), k - np.sin(ar)
    f1 = 2.0 * ui * ui + r
    f2 = omega_up - (2.0 * ur * ur + r)
    res = max(abs(f1), abs(f2))
    if res > max(1e3 * tol, 1e-10):
        raise RuntimeError(f"1e saddle point failed at omega_up={omega_up}, r={r}: |F|={res}")
    M = hessian_2x2_schur_dimless(ai, ar)
    phi_red = action_phi_red_dimless(ai, ar, r, omega_up)
    return {
        "alpha_i": ai,
        "alpha_r": ar,
        "tau": tau,
        "k_st": k,
        "phi_red": phi_red,
        "M_2x2": M,
        "det_M2": complex(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]),
        "residual_max": float(res),
    }


def _find_initial_short_long_seeds(
    omega_start_up: float, r: float, caustic: Dict[str, Any]
) -> Tuple[Tuple[complex, complex], Tuple[complex, complex]]:
    """Robustly locate separated short (Re a_r < Re a_r,c) and long (Re a_r > Re a_r,c) saddles below cutoff."""
    om_c_re = caustic["omega_c_re_up"]
    ai_c = caustic["alpha_i"]
    ar_c = caustic["alpha_r"]

    # Start just below caustic where short/long split cleanly along +/- real direction from caustic
    om_anchor = min(om_c_re - 0.15, max(omega_start_up, om_c_re - 0.45))
    delta = math.sqrt(max(om_c_re - om_anchor, 0.05))
    gs = (ai_c + 0.18 * delta, ar_c - 0.55 * delta)
    gl = (ai_c - 0.18 * delta, ar_c + 0.55 * delta)
    sp_s = solve_ser_saddle_point(om_anchor, r, gs)
    sp_l = solve_ser_saddle_point(om_anchor, r, gl)
    if np.real(sp_s["alpha_r"]) > np.real(sp_l["alpha_r"]):
        sp_s, sp_l = sp_l, sp_s
    if abs(sp_s["alpha_r"] - sp_l["alpha_r"]) < 1e-3:
        raise RuntimeError("Initial short/long 1e saddle seeds collapsed to same root")

    # Homotopy walk from om_anchor to omega_start_up
    n_walk = max(1, int(math.ceil(abs(omega_start_up - om_anchor) / 0.10)))
    ai_s, ar_s = sp_s["alpha_i"], sp_s["alpha_r"]
    ai_l, ar_l = sp_l["alpha_i"], sp_l["alpha_r"]
    for j in range(1, n_walk + 1):
        om_j = om_anchor + (omega_start_up - om_anchor) * j / n_walk
        sp_s = solve_ser_saddle_point(om_j, r, (ai_s, ar_s))
        sp_l = solve_ser_saddle_point(om_j, r, (ai_l, ar_l))
        ai_s, ar_s = sp_s["alpha_i"], sp_s["alpha_r"]
        ai_l, ar_l = sp_l["alpha_i"], sp_l["alpha_r"]
    return (ai_s, ar_s), (ai_l, ar_l)


def _gauss2d_denom_initial(M_2x2: np.ndarray, scale: float) -> complex:
    """
    Exact 2D complex Gaussian integral denominator for
        iint dx dy exp(i/2 * [dx, dy] (scale * M_2x2) [dx, dy]^T) = 2*pi / denom
    via sequential Schur Gaussian integration with principal Re(sqrt(a)) > 0.
    """
    a = -1j * scale * M_2x2[0, 0]
    b = -1j * scale * (M_2x2[1, 1] - (M_2x2[0, 1] ** 2) / M_2x2[0, 0])
    return complex(np.sqrt(a) * np.sqrt(b))


def direct_sfa_1e_cauchy_integral(
    omega_up_grid: Sequence[float],
    r: float,
    scale: float,
    caustic: Dict[str, Any],
    dipole_model: str = "prefactor_3d",
    nx: int = 240,
    ny: int = 760,
) -> np.ndarray:
    """
    Independent 2D Cauchy-deformed direct numerical quadrature of the 1e-SFA half-cycle integral:
        M(Omega) = iint da_i da_r g(a_i, a_r) exp(i * scale * Phi_tilde_red(a_i, a_r; Omega))
    with a_i shifted to horizontal contour Re(a_i) + i * Im(a_i,c) (analytic integrand,
    Gaussian decay away from Re(a_i,c)) and smooth cosine taper at far outer a_r boundaries.
    """
    om_arr = np.asarray(omega_up_grid, dtype=np.float64)
    ai_c = caustic["alpha_i"]
    y_im = float(np.imag(ai_c))
    x0 = float(np.real(ai_c))

    x = np.linspace(x0 - 1.0, x0 + 1.0, nx)
    y = np.linspace(2.4, 6.1, ny)
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])

    # Smooth C^1 cosine window strictly on far boundaries [2.4, 2.8] and [5.7, 6.1]
    wy = np.ones_like(y)
    m_lo = y < 2.8
    wy[m_lo] = 0.5 * (1.0 - np.cos(math.pi * (y[m_lo] - 2.4) / 0.4))
    m_hi = y > 5.7
    wy[m_hi] = 0.5 * (1.0 - np.cos(math.pi * (6.1 - y[m_hi]) / 0.4))

    AI, AR = np.meshgrid(x + 1j * y_im, y, indexing="ij")
    TAU = AR - AI
    k = -(np.cos(AR) - np.cos(AI)) / TAU
    int_kin = (
        (2.0 * k * k + 1.0) * TAU
        + 4.0 * k * (np.cos(AR) - np.cos(AI))
        - 0.5 * (np.sin(2.0 * AR) - np.sin(2.0 * AI))
    )
    S0 = int_kin + r * TAU

    if dipole_model == "prefactor_3d":
        g_val = (TAU ** (-1.5)) * np.cos(AI)
    elif dipole_model == "prefactor_1d":
        g_val = (TAU ** (-0.5)) * np.cos(AI)
    elif dipole_model == "unit":
        g_val = np.ones_like(TAU)
    else:
        raise ValueError(f"Unknown dipole_model={dipole_model!r}")

    pref = wy[None, :] * g_val * np.exp(-1j * scale * S0) * (dx * dy)
    # Chunked evaluation in omega to stay tiny in RAM
    out = np.empty(len(om_arr), dtype=np.complex128)
    for idx, om_u in enumerate(om_arr):
        out[idx] = np.sum(pref * np.exp(1j * scale * om_u * AR))
    return out


def compute_ser_uniform_airy_spectrum(
    omega_up_grid: Sequence[float],
    E0_au: float,
    omega_au: float,
    Ip_au: float,
    return_order: int = 1,
    dipole_model: str = "prefactor_3d",
    include_direct_sfa: bool = False,
) -> Dict[str, Any]:
    """
    Compute exact uniform Chester-Friedman-Ursell (CFU) Airy diffraction spectrum for 1e SER
    across the plateau, caustic, and exponential cutoff tail.

    Returns amplitudes, intensities, Airy variable zeta(Omega), exact complex caustic Omega_c,
    Airy diffraction peak position, analytical Airy offset, and optional direct 2D 1e-SFA check.
    """
    om_arr = np.asarray(omega_up_grid, dtype=np.float64)
    if om_arr.ndim != 1 or len(om_arr) < 3:
        raise ValueError("omega_up_grid must be a 1D array with >= 3 points")
    if not np.all(np.diff(om_arr) > 0):
        raise ValueError("omega_up_grid must be strictly increasing for smooth branch tracking")

    Up_au = (E0_au * E0_au) / (4.0 * omega_au * omega_au)
    Up_eV = Up_au * EV_PER_AU
    r = Ip_au / Up_au
    scale = Up_au / omega_au  # Phi_phys = scale * Phi_tilde_red

    caustic = solve_ser_caustic(r, return_order=return_order)
    if om_arr[0] >= caustic["omega_c_re_up"] - 0.05:
        raise ValueError(
            f"omega_up_grid must start below caustic ({caustic['omega_c_re_up']:.3f} Up) "
            "to initialize short/long branches cleanly"
        )

    gs, gl = _find_initial_short_long_seeds(float(om_arr[0]), r, caustic)

    def eval_g(ai: complex, tau: complex) -> complex:
        if dipole_model == "prefactor_3d":
            return complex((tau ** (-1.5)) * np.cos(ai))
        if dipole_model == "prefactor_1d":
            return complex((tau ** (-0.5)) * np.cos(ai))
        if dipole_model == "unit":
            return 1.0 + 0.0j
        raise ValueError(f"Unknown dipole_model={dipole_model!r}")

    n = len(om_arr)
    ai_s = np.empty(n, dtype=np.complex128)
    ar_s = np.empty(n, dtype=np.complex128)
    ai_l = np.empty(n, dtype=np.complex128)
    ar_l = np.empty(n, dtype=np.complex128)
    Phi_s = np.empty(n, dtype=np.complex128)
    Phi_l = np.empty(n, dtype=np.complex128)
    zeta_arr = np.empty(n, dtype=np.complex128)
    M_unif = np.empty(n, dtype=np.complex128)
    M_sp_long = np.empty(n, dtype=np.complex128)
    M_sp_short = np.empty(n, dtype=np.complex128)
    M_sp_sum = np.empty(n, dtype=np.complex128)

    om_c_re = caustic["omega_c_re_up"]
    om_c_im = caustic["omega_c_im_up"]
    sqrt_s = 0.0j
    sqrt_l = 0.0j
    prev_ang: Optional[float] = None

    def _unwrap_ang(dphi_val: complex, cur_prev: Optional[float], neg_im_branch: bool) -> float:
        a = float(np.angle(dphi_val))
        if cur_prev is None:
            if neg_im_branch and a < math.pi:
                a += 2.0 * math.pi
            return a
        while a - cur_prev > math.pi:
            a -= 2.0 * math.pi
        while a - cur_prev < -math.pi:
            a += 2.0 * math.pi
        return a

    def _step_pair(
        om_from: float,
        om_to: float,
        gs_cur: Tuple[complex, complex],
        gl_cur: Tuple[complex, complex],
        sq_s: complex,
        sq_l: complex,
        cur_ang: Optional[float],
    ):
        dist = min(abs(om_from - om_c_re), abs(om_to - om_c_re))
        near_caustic = (om_from <= om_c_re <= om_to) or (dist < 0.25)
        if near_caustic and abs(om_c_im) < 2e-3 and (om_from < om_c_re < om_to):
            # Smooth complex semicircle detour around near-real branch point (below if Im>=0, above if Im<0)
            sgn_det = -1.0 if om_c_im >= 0.0 else 1.0
            rad = max(0.02, 0.5 * (om_to - om_from))
            n_arc = 24
            om_path: List[complex] = [
                0.5 * (om_from + om_to)
                - 0.5 * (om_to - om_from) * math.cos(math.pi * k / n_arc)
                + 1j * sgn_det * rad * math.sin(math.pi * k / n_arc)
                for k in range(1, n_arc + 1)
            ]
        else:
            h_max = min(0.04, max(0.0004, 0.18 * abs(om_c_im))) if near_caustic else 0.05
            n_sub = max(1, int(math.ceil(abs(om_to - om_from) / h_max)))
            om_path = [om_from + (om_to - om_from) * k / n_sub for k in range(1, n_sub + 1)]

        sp_sk = sp_lk = None
        neg_branch = om_c_im < 0.0
        for om_k in om_path:
            sp_sk = solve_ser_saddle_point(om_k, r, gs_cur)
            sp_lk = solve_ser_saddle_point(om_k, r, gl_cur)
            gs_cur = (sp_sk["alpha_i"], sp_sk["alpha_r"])
            gl_cur = (sp_lk["alpha_i"], sp_lk["alpha_r"])
            cand_s = scale * np.sqrt(-sp_sk["det_M2"])
            if abs(cand_s - sq_s) > abs(-cand_s - sq_s):
                cand_s = -cand_s
            sq_s = cand_s
            cand_l = scale * np.sqrt(-sp_lk["det_M2"])
            if abs(cand_l - sq_l) > abs(-cand_l - sq_l):
                cand_l = -cand_l
            sq_l = cand_l
            # Unwrap dPhi phase on EVERY substep so rapid +3*pi/2 caustic rotation never wraps onto growing sheet
            ps_k = scale * sp_sk["phi_red"]
            pl_k = scale * sp_lk["phi_red"]
            dphi_k = 0.5 * (ps_k - pl_k) if neg_branch else 0.5 * (pl_k - ps_k)
            cur_ang = _unwrap_ang(dphi_k, cur_ang, neg_branch)
        assert sp_sk is not None and sp_lk is not None
        return sp_sk, sp_lk, gs_cur, gl_cur, sq_s, sq_l, cur_ang

    for idx, om_u in enumerate(om_arr):
        if idx == 0:
            sp_s = solve_ser_saddle_point(float(om_u), r, gs)
            sp_l = solve_ser_saddle_point(float(om_u), r, gl)
            gs = (sp_s["alpha_i"], sp_s["alpha_r"])
            gl = (sp_l["alpha_i"], sp_l["alpha_r"])
            sqrt_s = _gauss2d_denom_initial(sp_s["M_2x2"], scale)
            sqrt_l = _gauss2d_denom_initial(sp_l["M_2x2"], scale)
            ps0 = scale * sp_s["phi_red"]
            pl0 = scale * sp_l["phi_red"]
            dphi0 = 0.5 * (ps0 - pl0) if (om_c_im < 0.0) else 0.5 * (pl0 - ps0)
            prev_ang = _unwrap_ang(dphi0, None, om_c_im < 0.0)
        else:
            sp_s, sp_l, gs, gl, sqrt_s, sqrt_l, prev_ang = _step_pair(
                float(om_arr[idx - 1]), float(om_u), gs, gl, sqrt_s, sqrt_l, prev_ang
            )

        ps = scale * sp_s["phi_red"]
        pl = scale * sp_l["phi_red"]
        As = (2.0 * math.pi / sqrt_s) * eval_g(sp_s["alpha_i"], sp_s["tau"])
        Al = (2.0 * math.pi / sqrt_l) * eval_g(sp_l["alpha_i"], sp_l["tau"])

        Phi_bar = 0.5 * (pl + ps)
        assert prev_ang is not None
        if om_c_im >= 0.0:
            # Im(om_c) >= 0 (e.g., return_order 1, 3): long branch smoothly becomes decaying above cutoff;
            # dPhi = (Phi_long - Phi_short)/2 sweeps smoothly from arg ~ -pi (below) to +pi/2 (above).
            dPhi = 0.5 * (pl - ps)
            R = 1.5 * abs(dPhi)
            theta_z = (2.0 / 3.0) * (prev_ang - 0.5 * math.pi)
            zeta = (R ** (2.0 / 3.0)) * np.exp(1j * theta_z)
            z_q = (R ** (1.0 / 6.0)) * np.exp(1j * 0.25 * theta_z)
            Ai_v, Aip_v, _, _ = airy(zeta)
            M_unif[idx] = math.sqrt(math.pi) * np.exp(1j * Phi_bar) * (
                (Al + 1j * As) * z_q * Ai_v - (Al - 1j * As) * (1.0 / z_q) * Aip_v
            )
        else:
            # Im(om_c) < 0 (e.g., return_order 2): short branch smoothly becomes decaying above cutoff;
            # dPhi_p = (Phi_short - Phi_long)/2 sweeps smoothly from arg ~ +2*pi (below) down to +pi/2 (above).
            dPhi_p = 0.5 * (ps - pl)
            R = 1.5 * abs(dPhi_p)
            theta_z = (2.0 / 3.0) * (prev_ang - 0.5 * math.pi)
            zeta = (R ** (2.0 / 3.0)) * np.exp(1j * theta_z)
            z_q = (R ** (1.0 / 6.0)) * np.exp(1j * 0.25 * theta_z)
            Ai_v, Aip_v, _, _ = airy(zeta)
            M_unif[idx] = math.sqrt(math.pi) * np.exp(1j * Phi_bar) * (
                (As - 1j * Al) * z_q * Ai_v - (As + 1j * Al) * (1.0 / z_q) * Aip_v
            )

        M_sp_long[idx] = Al * np.exp(1j * pl)
        M_sp_short[idx] = As * np.exp(1j * ps)
        M_sp_sum[idx] = M_sp_long[idx] + M_sp_short[idx]

        ai_s[idx], ar_s[idx] = sp_s["alpha_i"], sp_s["alpha_r"]
        ai_l[idx], ar_l[idx] = sp_l["alpha_i"], sp_l["alpha_r"]
        Phi_s[idx], Phi_l[idx] = ps, pl
        zeta_arr[idx] = zeta

    # Analytical Airy scale Delta_Airy in eV (and numerical slope check dOmega/dzeta near Re(Omega_c))
    delta_airy_au = (omega_au ** (2.0 / 3.0)) * (Up_au ** (1.0 / 3.0)) * caustic["c_airy_dimless"]
    delta_airy_eV = complex(delta_airy_au * EV_PER_AU)
    # Orient sign so Re(Delta_Airy) > 0 (increasing Omega increases Re(zeta))
    if np.real(delta_airy_eV) < 0.0:
        delta_airy_eV = -delta_airy_eV

    om_eV = om_arr * Up_eV
    S_unif = np.abs(M_unif) ** 2
    om_c_eV = complex(caustic["omega_c_up"] * Up_eV)

    # Locate the last diffraction peak below Re(Omega_c)
    mask_last_peak = (om_eV <= np.real(om_c_eV) + 0.2 * abs(delta_airy_eV)) & (
        om_eV >= np.real(om_c_eV) - 2.5 * abs(delta_airy_eV)
    )
    if np.any(mask_last_peak):
        sub_idx = np.where(mask_last_peak)[0]
        pk_local = sub_idx[int(np.argmax(S_unif[sub_idx]))]
        omega_airy_peak_eV = float(om_eV[pk_local])
        S_peak = float(S_unif[pk_local])
    else:
        pk_local = int(np.argmax(S_unif))
        omega_airy_peak_eV = float(om_eV[pk_local])
        S_peak = float(S_unif[pk_local])

    # Extract half-maximum & quarter-maximum (past the last diffraction peak)
    def _crossing_energy(frac: float) -> float:
        tail_e = om_eV[pk_local:]
        tail_s = S_unif[pk_local:] / max(S_peak, 1e-300)
        idx_c = np.where(tail_s <= frac)[0]
        if len(idx_c) == 0 or idx_c[0] == 0:
            return float("nan")
        k1 = int(idx_c[0])
        k0 = k1 - 1
        t = (frac - tail_s[k0]) / (tail_s[k1] - tail_s[k0])
        return float(tail_e[k0] + t * (tail_e[k1] - tail_e[k0]))

    omega_half_max_eV = _crossing_energy(0.5)
    omega_quarter_max_eV = _crossing_energy(0.25)

    # Numerical check of dOmega/dzeta near Re(Omega_c)
    ic = int(np.argmin(np.abs(om_eV - np.real(om_c_eV))))
    i0 = max(0, ic - 1)
    i1 = min(n - 1, ic + 1)
    delta_airy_num_eV = complex((om_eV[i1] - om_eV[i0]) / (zeta_arr[i1] - zeta_arr[i0]))

    out: Dict[str, Any] = {
        "Up_au": Up_au,
        "Up_eV": Up_eV,
        "Ip_eV": Ip_au * EV_PER_AU,
        "r": r,
        "omega_au": omega_au,
        "E0_au": E0_au,
        "caustic": caustic,
        "omega_up": om_arr,
        "omega_eV": om_eV,
        "omega_c_eV": om_c_eV,
        "delta_airy_analytic_eV": delta_airy_eV,
        "delta_airy_numeric_eV": delta_airy_num_eV,
        "omega_airy_peak_eV": omega_airy_peak_eV,
        "omega_airy_peak_analytic_eV": float(np.real(om_c_eV) + AIRY_FIRST_MAX_ZETA * np.real(delta_airy_eV)),
        "omega_half_max_eV": omega_half_max_eV,
        "omega_quarter_max_eV": omega_quarter_max_eV,
        "airy_peak_offset_from_caustic_eV": omega_airy_peak_eV - float(np.real(om_c_eV)),
        "zeta": zeta_arr,
        "alpha_i_short": ai_s,
        "alpha_r_short": ar_s,
        "alpha_i_long": ai_l,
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
        M_dir = direct_sfa_1e_cauchy_integral(
            om_arr, r=r, scale=scale, caustic=caustic, dipole_model=dipole_model
        )
        # Measure relative magnitude & complex agreement across caustic band [Re(om_c)-0.6, Re(om_c)+0.6] Up
        band = (om_arr >= caustic["omega_c_re_up"] - 0.6) & (om_arr <= caustic["omega_c_re_up"] + 0.6)
        rel_mag = np.abs(np.abs(M_unif[band]) - np.abs(M_dir[band])) / np.maximum(np.abs(M_dir[band]), 1e-30)
        rel_cplx = np.abs(M_unif[band] - M_dir[band]) / np.maximum(np.abs(M_dir[band]), 1e-30)
        out["M_direct_sfa"] = M_dir
        out["S_direct_sfa"] = np.abs(M_dir) ** 2
        out["direct_vs_airy_caustic_band_median_mag_err"] = float(np.median(rel_mag))
        out["direct_vs_airy_caustic_band_median_cplx_err"] = float(np.median(rel_cplx))
        out["direct_vs_airy_caustic_band_max_mag_err"] = float(np.max(rel_mag))

    return out


# ============================================================================
# 4. Exact Comparison to Verified 3D SAE TDSE Benchmarks (Gate #1)
# ============================================================================
def load_trace_csv(path: Path) -> Dict[str, np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) > 3:
        t0, t1 = float(rows[0]["t"]), float(rows[1]["t"])
        tm2, tm1 = float(rows[-2]["t"]), float(rows[-1]["t"])
        if (tm1 - tm2) < 0.9 * (t1 - t0):
            rows = rows[:-1]
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0]}


def hhg_hann2_spectrum(t: np.ndarray, acc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hann^2 (sin^4) windowed HHG power spectrum (matching legacy_code/p1_audit_layer2.py)."""
    dt = float(t[1] - t[0])
    w = np.hanning(len(acc)) ** 2
    y = (acc - float(np.mean(acc))) * w
    nfft = 1 << (len(acc) * 4 - 1).bit_length()
    sp = np.abs(np.fft.rfft(y, n=nfft)) ** 2
    ev = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt) * EV_PER_AU
    return ev, sp


def smooth_gaussian_ev(ev: np.ndarray, sp: np.ndarray, sigma_ev: float = 2.0) -> np.ndarray:
    de = float(ev[1] - ev[0])
    half = max(1, int(round(3.5 * sigma_ev / de)))
    x = np.arange(-half, half + 1) * de
    k = np.exp(-0.5 * (x / sigma_ev) ** 2)
    k /= np.sum(k)
    return np.convolve(np.maximum(sp, 1e-30), k, mode="same")


def two_line_knee_cutoff(ev: np.ndarray, logS: np.ndarray, e_min: float, e_max: float) -> float:
    """Unified two-segment piecewise-linear log10-spectrum knee extractor (matching p1_audit_layer2.py)."""
    m = (ev >= e_min) & (ev <= e_max)
    x, y = ev[m], logS[m]
    if len(x) < 12:
        return float("nan")
    best_sse = 1e99
    best_ek = float("nan")
    knots = np.linspace(e_min + 0.12 * (e_max - e_min), e_max - 0.15 * (e_max - e_min), 140)
    for ek in knots:
        u1 = np.minimum(x - ek, 0.0)
        u2 = np.maximum(x - ek, 0.0)
        X = np.column_stack([np.ones_like(x), u1, u2])
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        if coef[2] >= coef[1] - 0.020:
            continue
        sse = float(np.sum((y - X @ coef) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_ek = float(ek)
    return best_ek


def extract_ser_cutoff_from_spectrum(
    ev: np.ndarray, sp: np.ndarray, Up_eV: float, Ip_eV: float = IP1_HE_EV
) -> Dict[str, float]:
    """Extract unified SER piecewise-linear knee cutoff and uncertainty from an HHG spectrum."""
    ref_mask = (ev >= 10.0) & (ev <= Ip_eV + 3.17 * Up_eV)
    ref = float(np.max(sp[ref_mask]))
    pn = sp / max(ref, 1e-300)
    sers: List[float] = []
    for sig in (1.5, 2.0, 2.5):
        env = smooth_gaussian_ev(ev, pn, sig)
        ls = np.log10(np.maximum(env, 1e-20))
        for d_lo in (-0.3, 0.0, 0.3):
            e_lo = Ip_eV + (1.0 + d_lo) * Up_eV
            e_hi = min(Ip_eV + 4.8 * Up_eV, IP2_HE_EV + 3.0 * Up_eV)
            ek = two_line_knee_cutoff(ev, ls, e_lo, e_hi)
            if not math.isnan(ek):
                sers.append(ek)
    mean_ev = float(np.mean(sers))
    unc_ev = float(max(np.std(sers), 0.5 * (np.max(sers) - np.min(sers)), 0.3))
    return {"ser_knee_eV": mean_ev, "ser_knee_unc_eV": unc_ev}


def compare_ser_to_lineshine_sae_benchmarks(
    bench_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Compare exact CW 1e SER complex caustic & uniform Airy diffraction against verified
    3D Tong-Lin SAE TDSE (400 nm, 8-cycle sin^2 pulse) from legacy_code/p1_lineshine_3d_benchmarks/.
    """
    root = (
        PROJECT_ROOT / "legacy_code" / "p1_lineshine_3d_benchmarks"
        if bench_root is None
        else Path(bench_root)
    )
    cases = [
        ("3D_SAE_I090", 0.90, 0.160000, root / "step3_3dhe_clean" / "he3d_sae_I090.csv"),
        ("3D_SAE_I150", 1.50, 0.206741, root / "step3_3dhe_highI" / "he3d_sae_I150.csv"),
        ("3D_SAE_I200", 2.00, 0.238724, root / "step3_3dhe_I200" / "he3d_sae_I200.csv"),
    ]
    rows: List[Dict[str, Any]] = []
    for label, intensity_1e15, E0, csv_path in cases:
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing verified benchmark CSV: {csv_path}")
        Up_au = (E0 * E0) / (4.0 * OMEGA_400 * OMEGA_400)
        Up_eV = Up_au * EV_PER_AU
        r = IP1_HE_EV / Up_eV

        caustic = solve_ser_caustic(r)
        om_grid = np.linspace(max(2.0, caustic["omega_c_re_up"] - 2.0), caustic["omega_c_re_up"] + 1.5, 160)
        spec_airy = compute_ser_uniform_airy_spectrum(
            om_grid, E0_au=E0, omega_au=OMEGA_400, Ip_au=IP1_HE_AU, dipole_model="prefactor_3d"
        )
        # Also extract unified knee from the uniform Airy spectrum for apples-to-apples comparison
        airy_knee = extract_ser_cutoff_from_spectrum(spec_airy["omega_eV"], spec_airy["S_unif"], Up_eV)

        d = load_trace_csv(csv_path)
        acc_col = "a_z" if "a_z" in d else "acc_z"
        ev, sp = hhg_hann2_spectrum(d["t"], d[acc_col])
        tdse_cut = extract_ser_cutoff_from_spectrum(ev, sp, Up_eV)

        classical_eV = caustic["kappa_classical_up"] * Up_eV + IP1_HE_EV
        caustic_re_eV = caustic["omega_c_re_up"] * Up_eV

        rows.append(
            {
                "label": label,
                "intensity_1e15_Wcm2": intensity_1e15,
                "E0_au": E0,
                "Up_eV": Up_eV,
                "r_Ip_over_Up": r,
                "F_ser": caustic["F_ser"],
                "classical_3p17Up_plus_Ip_eV": classical_eV,
                "caustic_re_eV": caustic_re_eV,
                "caustic_im_eV": caustic["omega_c_im_up"] * Up_eV,
                "delta_airy_eV": float(np.real(spec_airy["delta_airy_analytic_eV"])),
                "airy_peak_eV": spec_airy["omega_airy_peak_eV"],
                "airy_half_max_eV": spec_airy["omega_half_max_eV"],
                "airy_quarter_max_eV": spec_airy["omega_quarter_max_eV"],
                "airy_two_line_knee_eV": airy_knee["ser_knee_eV"],
                "tdse_3d_sae_knee_eV": tdse_cut["ser_knee_eV"],
                "tdse_3d_sae_knee_unc_eV": tdse_cut["ser_knee_unc_eV"],
                "tdse_minus_caustic_eV": tdse_cut["ser_knee_eV"] - caustic_re_eV,
                "tdse_minus_airy_peak_eV": tdse_cut["ser_knee_eV"] - spec_airy["omega_airy_peak_eV"],
                "tdse_minus_classical_eV": tdse_cut["ser_knee_eV"] - classical_eV,
            }
        )
    return rows


# ============================================================================
# 5. Built-in Gate #1 Self-Test
# ============================================================================
def run_self_test() -> Dict[str, Any]:
    """Run exhaustive self-checks on src/ser_caustics.py inside OOMGuard."""
    est = estimate_array_bytes([((240, 760), np.complex128)], safety_factor=3.0)
    with OOMGuard(label="ser_caustics_self_test", estimated_bytes=est) as guard:
        # 1. Exact classical cutoff & analytical F_SER(0+)
        cl = solve_ser_classical_cutoff(return_order=1)
        assert abs(cl["kappa_up"] - 3.173136566679) < 1e-11
        assert abs(cl["F_ser_zero_plus"] - 1.324088820140) < 1e-11

        # 2. Homotopy sweep r in [1e-4, 5.0]
        r_grid = np.concatenate([np.geomspace(1e-4, 0.1, 16), np.linspace(0.15, 5.0, 30)])
        sw = sweep_ser_caustic_homotopy(r_grid)
        assert float(np.max(sw["grad_3d_max_abs"])) < 1e-13
        assert float(np.max(sw["hessian_3x3_sv_ratio"])) < 1e-13
        assert abs(float(sw["F_ser"][0]) - cl["F_ser_zero_plus"]) < 5e-5
        assert 1.22 < float(sw["F_ser"][-1]) < 1.23

        # 3. Finite-difference Hessian cross-check at r = 1.0
        c1 = solve_ser_caustic(1.0)
        fd = verify_hessian_fd_1e(c1["alpha_i"], c1["alpha_r"], 1.0, c1["omega_c_up"])
        assert fd["grad_3d_fd_max_abs_err"] < 1e-10
        assert fd["hessian_3x3_fd_max_abs_err"] < 1e-9
        assert fd["hessian_2x2_fd_max_abs_err"] < 1e-9
        assert fd["schur_det_identity_rel_err"] < 1e-14

        # 4. Uniform Airy spectrum vs direct 2D Cauchy-deformed 1e-SFA quadrature (He 400nm I=1.5e15)
        om_grid = np.linspace(3.5, 5.5, 41)
        spec = compute_ser_uniform_airy_spectrum(
            om_grid,
            E0_au=0.206741,
            omega_au=OMEGA_400,
            Ip_au=IP1_HE_AU,
            dipole_model="prefactor_3d",
            include_direct_sfa=True,
        )
        assert spec["direct_vs_airy_caustic_band_median_mag_err"] < 0.02
        assert spec["direct_vs_airy_caustic_band_median_cplx_err"] < 0.03
        airy_scale_rel = abs(spec["delta_airy_analytic_eV"] - spec["delta_airy_numeric_eV"]) / abs(
            spec["delta_airy_analytic_eV"]
        )
        assert airy_scale_rel < 0.05

        # 4b. Verify higher-order returns (ord = 1, 2, 3) & small-r Airy branch continuity (decays cleanly above cutoff)
        for r_chk in (0.01, 1.097):
            for ord_chk in (1, 2, 3):
                c_chk = solve_ser_caustic(r_chk, return_order=ord_chk)
                om_chk = np.linspace(
                    max(r_chk + 0.2, c_chk["omega_c_re_up"] - 1.2),
                    c_chk["omega_c_re_up"] + 1.5,
                    31,
                )
                sp_chk = compute_ser_uniform_airy_spectrum(
                    om_chk,
                    E0_au=0.206741,
                    omega_au=OMEGA_400,
                    Ip_au=r_chk * ((0.206741**2) / (4.0 * OMEGA_400**2)),
                    return_order=ord_chk,
                )
                assert float(np.real(sp_chk["zeta"][-1])) > 2.0, (
                    f"1e Airy branch wrap at r={r_chk}, ord={ord_chk}: zeta_end={sp_chk['zeta'][-1]}"
                )
                tail_chk = sp_chk["S_unif"][om_chk > c_chk["omega_c_re_up"] + 0.25]
                assert bool(np.all(np.diff(tail_chk) < 0.0)), (
                    f"Non-monotonic 1e Airy tail at r={r_chk}, ord={ord_chk}"
                )

        # 5. Comparison to verified 3D SAE TDSE benchmarks
        tdse_cmp = compare_ser_to_lineshine_sae_benchmarks()

    return {
        "passed": True,
        "classical_ser": cl,
        "homotopy_r_min": float(r_grid[0]),
        "homotopy_r_max": float(r_grid[-1]),
        "F_ser_at_1e4": float(sw["F_ser"][0]),
        "F_ser_at_1": float(c1["F_ser"]),
        "F_ser_at_5": float(sw["F_ser"][-1]),
        "homotopy_max_grad_3d": float(np.max(sw["grad_3d_max_abs"])),
        "homotopy_max_hessian_3x3_sv_ratio": float(np.max(sw["hessian_3x3_sv_ratio"])),
        "hessian_fd_check_at_r1": fd,
        "uniform_airy_vs_direct_sfa": {
            "caustic_re_eV": float(np.real(spec["omega_c_eV"])),
            "caustic_im_eV": float(np.imag(spec["omega_c_eV"])),
            "delta_airy_analytic_eV": float(np.real(spec["delta_airy_analytic_eV"])),
            "delta_airy_numeric_eV": float(np.real(spec["delta_airy_numeric_eV"])),
            "airy_peak_eV": spec["omega_airy_peak_eV"],
            "airy_peak_offset_eV": spec["airy_peak_offset_from_caustic_eV"],
            "median_mag_err_vs_direct_sfa": spec["direct_vs_airy_caustic_band_median_mag_err"],
            "median_cplx_err_vs_direct_sfa": spec["direct_vs_airy_caustic_band_median_cplx_err"],
        },
        "tdse_3d_sae_comparison": tdse_cmp,
        "oom_guard_report": guard.report,
        "rss": get_rss_report(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="1e SER complex caustic & uniform Airy diffraction solver.")
    parser.add_argument("--self-test", action="store_true", help="Run full Gate #1 self-checks.")
    args = parser.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
