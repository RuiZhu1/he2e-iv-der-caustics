#!/usr/bin/env python3
"""
Project 4 Deep Referee Physics Controls (C1 - C5 + TDSE-M2/M3 + SFA-m1/m2)
==========================================================================
Exclusively owns `src/p4_deep_controls.py` and `results/zerg_audit/`.
NEVER modifies `legacy_code/`, `paper/`, `formal/`, `scripts/`, or existing `src/*.py`.

Produces:
  - results/zerg_audit/p4_deep_controls.json
  - results/zerg_audit/p4_deep_controls.csv
  - results/zerg_audit/p4_gabor_data.npz
  - results/zerg_audit/traces/*.csv  (OOM-guarded 1D+1D TDSE raw traces for C3 & TDSE-M3)

Strict OOM Guardrails:
  - Executed inside `flock -w 1800 /tmp/he2e_p4_sim.lock`, `prlimit --as=2147483648`
  - Explicit `/proc/meminfo` `MemAvailable >= 3.50 GiB` (3,670,016 kB) check before heavy steps
  - Bounded threads/arenas: OMP_NUM_THREADS=6, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, MALLOC_ARENA_MAX=2
  - Exact peak `ru_maxrss` (self + children) and live `VmHWM` telemetry logged in JSON.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import airy

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.coulomb_vee_tdse import (
    BENCH_3D_DIR,
    compute_eikonal_coulomb_vee_shift,
    extract_unified_ser_der_cutoffs,
    run_tdse2e_1d1d,
)
from src.der_caustics import (
    LaserPulse,
    SPECIES_DB_EV,
    _find_initial_2e_short_long_seeds,
    _gauss3d_denom_initial,
    _newton_2e_cw_fold,
    action_red_cw_dimless,
    analytic_ellipticity_beta,
    compute_der_uniform_airy_spectrum,
    compute_dipole_phase_alpha_I,
    compute_four_branch_uniform_convolution,
    direct_sfa_2e_factorized_cauchy,
    int_kin_cw_dimless,
    k_stationary_cw,
    omega_au_from_wavelength_nm,
    solve_der_caustic,
    solve_der_saddle_point,
    solve_elliptical_2e_caustic,
    solve_finite_pulse_2e_caustic,
)
from src.oom_guard import (
    OOMGuard,
    apply_thread_env_in_process,
    check_mem_available,
    estimate_array_bytes,
    get_rss_report,
)
from src.referee_r1_controls import _extract_2e_two_line_knee
from src.ser_caustics import (
    EV_PER_AU,
    I0_HE_EV,
    I_AU_WCM2,
    IP1_HE_EV,
    IP2_HE_EV,
    OMEGA_400,
    T0_400,
    hhg_hann2_spectrum,
    load_trace_csv,
    smooth_gaussian_ev,
    solve_ser_caustic,
    two_line_knee_cutoff,
)

# Strict 3.50 GiB MemAvailable floor per Project 4 swarm guardrail
MIN_MEM_AVAILABLE_P4_KB = 3_670_016  # 3.50 * 1024 * 1024 kB

RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = RESULTS_DIR / "zerg_audit"
TRACES_DIR = OUT_DIR / "traces"
JSON_OUT = OUT_DIR / "p4_deep_controls.json"
CSV_OUT = OUT_DIR / "p4_deep_controls.csv"
GABOR_NPZ_OUT = OUT_DIR / "p4_gabor_data.npz"

P2_DIAG_JSON = Path(
    "/home/marcelo-group/Desktop/he2e-ii-elliptical-der/results/zerg_audit/p2_deep_diagnostics.json"
)

IP1_HE_AU = IP1_HE_EV / EV_PER_AU
IP2_HE_AU = IP2_HE_EV / EV_PER_AU
IP2_1D_HEPLUS_AU = 2.0000545237
IP2_1D_HEPLUS_EV = IP2_1D_HEPLUS_AU * EV_PER_AU

INTENSITY_CASES: List[Tuple[str, float, float]] = [
    ("I090", 0.90, 0.160000),
    ("I150", 1.50, 0.206741),
    ("I200", 2.00, 0.238724),
    ("I225", 2.25, 0.253204),
]

# Exact SM Table S2 rows (15 rows: 5 species x 3 wavelengths)
TABLE_S2_ROWS: List[Tuple[str, float, float]] = [
    ("He", 400.0, 1.50), ("He", 600.0, 1.50), ("He", 800.0, 1.50),
    ("Ne", 400.0, 1.00), ("Ne", 600.0, 1.00), ("Ne", 800.0, 1.00),
    ("Ar", 400.0, 0.30), ("Ar", 600.0, 0.30), ("Ar", 800.0, 0.30),
    ("Be", 400.0, 0.05), ("Be", 600.0, 0.05), ("Be", 800.0, 0.05),
    ("Mg", 400.0, 0.03), ("Mg", 600.0, 0.03), ("Mg", 800.0, 0.03),
]


def _require_mem(label: str) -> int:
    avail_kb = check_mem_available(kind="cpp", min_kb=MIN_MEM_AVAILABLE_P4_KB)
    print(
        f"  [MEM OK: {label}] MemAvailable = {avail_kb / 1024.0:.1f} MiB "
        f"(>= {MIN_MEM_AVAILABLE_P4_KB / 1024.0:.1f} MiB)",
        flush=True,
    )
    return avail_kb


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (complex, np.complexfloating)):
        return {"re": float(np.real(obj)), "im": float(np.imag(obj))}
    return obj


# ============================================================================
# C1 PART A: Exact Leibniz Endpoint Decomposition of Eq. (9) Eikonal Shifts
# ============================================================================
def decompose_eikonal_eq9_row(
    E0_au: float,
    omega_au: float,
    Ip1_au: float,
    Ip2_au: float,
    family: str,
    Z: float = 2.0,
    lambda_ee: float = 1.0,
    a2: float = 0.50,
    b2: float = 0.328,
    n_panels: int = 32,
    n_gl_panel: int = 64,
) -> Dict[str, Any]:
    """
    Exact analytical Leibniz decomposition of compute_eikonal_coulomb_vee_shift (Eq. 9)
    into:
      (a) recombination-endpoint potential value V(t_{r,Re}),
      (b) continuum interior force-impulse partial_{t_r} integral,
      (c) birth-time boundary and interior -Re(Lambda_j) partial_{t_j} Delta S terms,
    plus exact Lean-verified two-body endpoint-impulse identity cross-check and
    unperturbed Volkov relative return kinetic energy E_rel = (v1r - v2r)^2 / 4.
    """
    ref = compute_eikonal_coulomb_vee_shift(
        E0_au=E0_au, omega_au=omega_au, Ip1_au=Ip1_au, Ip2_au=Ip2_au,
        family=family, Z=Z, lambda_ee=lambda_ee, a2=a2, b2=b2,
        n_panels=n_panels, n_gl_panel=n_gl_panel,
    )
    Up_au = (E0_au * E0_au) / (4.0 * omega_au * omega_au)
    r1, r2 = Ip1_au / Up_au, Ip2_au / Up_au
    caustic = solve_der_caustic(r1, r2, family=family)

    t1 = caustic["alpha_1"] / omega_au
    t2 = caustic["alpha_2"] / omega_au
    tr = caustic["alpha_r"] / omega_au
    A0 = E0_au / omega_au
    p1 = -(A0 / omega_au) * (np.cos(omega_au * tr) - np.cos(omega_au * t1)) / (tr - t1)
    p2 = -(A0 / omega_au) * (np.cos(omega_au * tr) - np.cos(omega_au * t2)) / (tr - t2)

    v1b, v1r = p1 - A0 * np.sin(omega_au * t1), p1 - A0 * np.sin(omega_au * tr)
    v2b, v2r = p2 - A0 * np.sin(omega_au * t2), p2 - A0 * np.sin(omega_au * tr)
    E1, E2 = E0_au * np.cos(omega_au * t1), E0_au * np.cos(omega_au * t2)
    Lam1_re = float(np.real(v1r / ((tr - t1) * E1 - v1b)))
    Lam2_re = float(np.real(v2r / ((tr - t2) * E2 - v2b)))

    t1r, t2r, trr = float(np.real(t1)), float(np.real(t2)), float(np.real(tr))
    sym_tie = abs(t1r - t2r) < 1e-2
    t_hi = 0.5 * (t1r + t2r) if sym_tie else max(t1r, t2r)
    dt_hi_dt1 = 0.5 if sym_tie else (1.0 if t1r > t2r else 0.0)
    dt_hi_dt2 = 0.5 if sym_tie else (1.0 if t2r >= t1r else 0.0)
    has_scr = (not sym_tie) and (t2r > t1r + 1e-9)

    gx, gw = np.polynomial.legendre.leggauss(int(n_gl_panel))

    def integrate_comp(a: float, b: float, fn) -> float:
        if b <= a + 1e-14:
            return 0.0
        edges = np.linspace(a, b, int(n_panels) + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        halfs = 0.5 * (edges[1:] - edges[:-1])
        ts = mids[:, None] + halfs[:, None] * gx[None, :]
        return float(np.sum(halfs * (fn(ts) @ gw)))

    # Exact derivatives of complex Volkov displacement z_j(t; t_j, t_r) w.r.t. (t_j, t_r, t)
    def x_and_derivs(ts: np.ndarray, tj: complex, pj: complex, vjb: complex, vjr: complex):
        tau = tr - tj
        z = pj * (ts - tj) + (A0 / omega_au) * (np.cos(omega_au * ts) - np.cos(omega_au * tj))
        dp_dtj = vjb / tau
        dp_dtr = -vjr / tau
        dx_dtj = np.real(dp_dtj * (ts - tj) - vjb)
        dx_dtr = np.real(dp_dtr * (ts - tj))
        xdot = np.real(pj - A0 * np.sin(omega_au * ts))
        return np.real(z), dx_dtj, dx_dtr, xdot

    # Evaluate endpoint values at t1r, t2r, t_hi, trr
    def x_pt(t_val: float, tj: complex, pj: complex) -> float:
        return float(np.real(pj * (t_val - tj) + (A0 / omega_au) * (np.cos(omega_au * t_val) - np.cos(omega_au * tj))))

    x1_tr, x2_tr = x_pt(trr, t1, p1), x_pt(trr, t2, p2)
    x1_t1, x2_t2 = x_pt(t1r, t1, p1), x_pt(t2r, t2, p2)
    x1_t2 = x_pt(t2r, t1, p1)
    x1_thi, x2_thi = x_pt(t_hi, t1, p1), x_pt(t_hi, t2, p2)

    # --- 1. Mutual V_ee decomposition ---
    def v_ee(q):
        return lambda_ee / np.sqrt(q * q + b2)

    def vp_ee(q):
        return -lambda_ee * q / ((q * q + b2) ** 1.5)

    Vee_tr = float(v_ee(x1_tr - x2_tr))
    Vee_thi = float(v_ee(x1_thi - x2_thi))

    def _ee_dtr_int(ts):
        x1, _, dx1_dr, _ = x_and_derivs(ts, t1, p1, v1b, v1r)
        x2, _, dx2_dr, _ = x_and_derivs(ts, t2, p2, v2b, v2r)
        return vp_ee(x1 - x2) * (dx1_dr - dx2_dr)

    def _ee_lean_kernel_int(ts):
        x1, _, dx1_dr, xd1 = x_and_derivs(ts, t1, p1, v1b, v1r)
        x2, _, dx2_dr, xd2 = x_and_derivs(ts, t2, p2, v2b, v2r)
        return vp_ee(x1 - x2) * ((xd1 - xd2) + (dx1_dr - dx2_dr))

    def _ee_dt1_int(ts):
        x1, dx1_d1, _, _ = x_and_derivs(ts, t1, p1, v1b, v1r)
        x2, _, _, _ = x_and_derivs(ts, t2, p2, v2b, v2r)
        return vp_ee(x1 - x2) * dx1_d1

    def _ee_dt2_int(ts):
        x1, _, _, _ = x_and_derivs(ts, t1, p1, v1b, v1r)
        x2, dx2_d2, _, _ = x_and_derivs(ts, t2, p2, v2b, v2r)
        return vp_ee(x1 - x2) * (-dx2_d2)

    ee_int_dtr = integrate_comp(t_hi, trr, _ee_dtr_int)
    ee_lean_rhs = Vee_thi + integrate_comp(t_hi, trr, _ee_lean_kernel_int)
    ee_bdry_dt1 = -dt_hi_dt1 * Vee_thi
    ee_bdry_dt2 = -dt_hi_dt2 * Vee_thi
    ee_int_dt1 = integrate_comp(t_hi, trr, _ee_dt1_int)
    ee_int_dt2 = integrate_comp(t_hi, trr, _ee_dt2_int)

    ee_birth_bdry = -Lam1_re * ee_bdry_dt1 - Lam2_re * ee_bdry_dt2
    ee_birth_int = -Lam1_re * ee_int_dt1 - Lam2_re * ee_int_dt2
    ee_total_leibniz = Vee_tr + ee_int_dtr + ee_birth_bdry + ee_birth_int

    # --- 2. Nuclear Coulomb (screened Eq. 64a) decomposition ---
    def vc_bare(x):
        return -Z / np.sqrt(x * x + a2)

    def vcp_bare(x):
        return Z * x / ((x * x + a2) ** 1.5)

    def v_scr(x):
        return lambda_ee / np.sqrt(x * x + a2)

    def vp_scr(x):
        return -lambda_ee * x / ((x * x + a2) ** 1.5)

    Vc_tr = float(vc_bare(x1_tr) + vc_bare(x2_tr))
    Vc1_dtr_int = integrate_comp(
        t1r, trr, lambda ts: vcp_bare(x_and_derivs(ts, t1, p1, v1b, v1r)[0]) * x_and_derivs(ts, t1, p1, v1b, v1r)[2]
    )
    Vc2_dtr_int = integrate_comp(
        t2r, trr, lambda ts: vcp_bare(x_and_derivs(ts, t2, p2, v2b, v2r)[0]) * x_and_derivs(ts, t2, p2, v2b, v2r)[2]
    )
    Vscr_dtr_int = (
        integrate_comp(
            t1r, t2r, lambda ts: vp_scr(x_and_derivs(ts, t1, p1, v1b, v1r)[0]) * x_and_derivs(ts, t1, p1, v1b, v1r)[2]
        )
        if has_scr
        else 0.0
    )
    coul_int_dtr = Vc1_dtr_int + Vc2_dtr_int + Vscr_dtr_int

    # Birth-time derivatives of Delta S_Coul (Eq. 64a):
    # d/dt1: -vc_bare(x1_t1) - (has_scr)*v_scr(x1_t1) + int_{t1}^{tr} vcp_bare(x1) dx1/dt1 + (has_scr)*int_{t1}^{t2} vp_scr(x1) dx1/dt1
    coul_bdry_dt1 = -float(vc_bare(x1_t1)) - (float(v_scr(x1_t1)) if has_scr else 0.0)
    coul_bdry_dt2 = -float(vc_bare(x2_t2)) + (float(v_scr(x1_t2)) if has_scr else 0.0)
    coul_int_dt1 = integrate_comp(
        t1r, trr, lambda ts: vcp_bare(x_and_derivs(ts, t1, p1, v1b, v1r)[0]) * x_and_derivs(ts, t1, p1, v1b, v1r)[1]
    ) + (
        integrate_comp(
            t1r, t2r, lambda ts: vp_scr(x_and_derivs(ts, t1, p1, v1b, v1r)[0]) * x_and_derivs(ts, t1, p1, v1b, v1r)[1]
        )
        if has_scr
        else 0.0
    )
    coul_int_dt2 = integrate_comp(
        t2r, trr, lambda ts: vcp_bare(x_and_derivs(ts, t2, p2, v2b, v2r)[0]) * x_and_derivs(ts, t2, p2, v2b, v2r)[1]
    )

    coul_birth_bdry = -Lam1_re * coul_bdry_dt1 - Lam2_re * coul_bdry_dt2
    coul_birth_int = -Lam1_re * coul_int_dt1 - Lam2_re * coul_int_dt2
    coul_total_leibniz = Vc_tr + coul_int_dtr + coul_birth_bdry + coul_birth_int

    # Unperturbed Volkov relative return velocity & kinetic energy
    v1r_re = float(np.real(p1 - A0 * np.sin(omega_au * trr)))
    v2r_re = float(np.real(p2 - A0 * np.sin(omega_au * trr)))
    dv_rel_au = abs(v1r_re - v2r_re)
    E_rel_eV = 0.25 * (dv_rel_au ** 2) * EV_PER_AU

    err_ee_eV = abs(ee_total_leibniz * EV_PER_AU - ref["delta_Omega_ee_cont_eV"])
    err_coul_eV = abs(coul_total_leibniz * EV_PER_AU - ref["delta_Omega_coul_eV"])
    err_lean_id_eV = abs((Vee_tr + ee_int_dtr - ee_lean_rhs) * EV_PER_AU)
    assert err_ee_eV < 1e-7, f"Vee Leibniz mismatch ({family}, lam={lambda_ee}): {err_ee_eV} eV"
    assert err_coul_eV < 1e-7, f"Coul Leibniz mismatch ({family}, lam={lambda_ee}): {err_coul_eV} eV"
    assert err_lean_id_eV < 1e-9, f"Lean two-body identity mismatch: {err_lean_id_eV} eV"

    return {
        "family": family,
        "E0_au": float(E0_au),
        "Up_eV": Up_au * EV_PER_AU,
        "lambda_ee": float(lambda_ee),
        "Ip1_eV": Ip1_au * EV_PER_AU,
        "Ip2_eV": Ip2_au * EV_PER_AU,
        "volkov_caustic_re_eV": ref["volkov_caustic_re_eV"],
        "Lambda_1_re": Lam1_re,
        "Lambda_2_re": Lam2_re,
        "volkov_v1r_re_au": v1r_re,
        "volkov_v2r_re_au": v2r_re,
        "volkov_rel_speed_au": dv_rel_au,
        "volkov_rel_kinetic_E_eV": E_rel_eV,
        "vee_decomp": {
            "V_ee_endpoint_tr_eV": Vee_tr * EV_PER_AU,
            "interior_dtr_impulse_eV": ee_int_dtr * EV_PER_AU,
            "dS_ee_dtr_sum_eV": (Vee_tr + ee_int_dtr) * EV_PER_AU,
            "lean_id_V_thi_eV": Vee_thi * EV_PER_AU,
            "lean_id_rhs_eV": ee_lean_rhs * EV_PER_AU,
            "lean_id_abs_err_eV": err_lean_id_eV,
            "birth_boundary_eV": ee_birth_bdry * EV_PER_AU,
            "birth_interior_eV": ee_birth_int * EV_PER_AU,
            "birth_total_eV": (ee_birth_bdry + ee_birth_int) * EV_PER_AU,
            "leibniz_total_eV": ee_total_leibniz * EV_PER_AU,
            "fd_ref_total_eV": ref["delta_Omega_ee_cont_eV"],
            "abs_err_vs_fd_eV": err_ee_eV,
        },
        "coul_decomp": {
            "V_coul_endpoint_tr_eV": Vc_tr * EV_PER_AU,
            "interior_dtr_bare_eV": (Vc1_dtr_int + Vc2_dtr_int) * EV_PER_AU,
            "interior_dtr_screen_eV": Vscr_dtr_int * EV_PER_AU,
            "interior_dtr_total_eV": coul_int_dtr * EV_PER_AU,
            "dS_coul_dtr_sum_eV": (Vc_tr + coul_int_dtr) * EV_PER_AU,
            "birth_boundary_eV": coul_birth_bdry * EV_PER_AU,
            "birth_interior_eV": coul_birth_int * EV_PER_AU,
            "birth_total_eV": (coul_birth_bdry + coul_birth_int) * EV_PER_AU,
            "leibniz_total_eV": coul_total_leibniz * EV_PER_AU,
            "fd_ref_total_eV": ref["delta_Omega_coul_eV"],
            "abs_err_vs_fd_eV": err_coul_eV,
        },
        "delta_Omega_tot_eV": ref["delta_Omega_tot_eV"],
    }


# ============================================================================
# C1 PART B: Non-Perturbative Coupled 2e Classical / Coulomb-Corrected Solver
# ============================================================================
def _coulomb_tunnel_exit_z(E_val: float, Ip_au: float, Z_eff: float, a2: float = 0.50) -> float:
    """Outer classical turning point of |E|*r + Z_eff/sqrt(r^2+a^2) = Ip (or barrier top if BSI)."""
    Em = abs(float(E_val))
    sgn = 1.0 if E_val >= 0.0 else -1.0
    if Em < 1e-6:
        return -sgn * 16.0
    if Z_eff <= 1e-12:
        return -sgn * min(16.0, Ip_au / Em)
    r_g = np.linspace(0.0, 36.0, 3601)
    f = Em * r_g + Z_eff / np.sqrt(r_g * r_g + a2)
    imin = int(np.argmin(f))
    if f[imin] >= Ip_au:
        r_ex = float(r_g[imin])
    else:
        sr = r_g[imin:]
        sf = f[imin:]
        j = int(np.argmax(sf >= Ip_au))
        if j == 0:
            r_ex = float(sr[0])
        else:
            frac = (Ip_au - sf[j - 1]) / max(sf[j] - sf[j - 1], 1e-30)
            r_ex = float(sr[j - 1] + frac * (sr[j] - sr[j - 1]))
    return -sgn * r_ex


def _pulse_E_real(t: np.ndarray | float, E0: float, omega: float, pulse_shape: str, n_cycles: float = 8.0):
    if pulse_shape == "cw":
        return E0 * np.cos(omega * t)
    Tp = n_cycles * (2.0 * math.pi / omega)
    dw = 2.0 * math.pi / Tp
    wp, wm = omega + dw, omega - dw
    env_mask = (t >= 0.0) & (t <= Tp) if isinstance(t, np.ndarray) else (0.0 <= t <= Tp)
    val = E0 * (0.5 * np.cos(omega * t) - 0.25 * np.cos(wp * t) - 0.25 * np.cos(wm * t))
    return np.where(env_mask, val, 0.0) if isinstance(t, np.ndarray) else (val if env_mask else 0.0)


def _solve_coupled_2e_family(
    *,
    E0_au: float,
    omega_au: float,
    Ip1_au: float,
    Ip2_au: float,
    family: str,
    lambda_ee: float,
    dim3: bool,
    Z_val: float = 2.0,
    a2: float = 0.50,
    b2: float = 0.328,
    pulse_shape: str = "cw",
    n_cycles: float = 8.0,
    half_cycle_m: int = 0,
    dt_rk4: float = 0.04,
    z_rec: float = 2.5,
    z_rec_wide: float = 3.5,
    rho_rec_3d: float = 6.5,
) -> Dict[str, Any]:
    """
    Vectorized RK4 birth-phase scan of coupled 2e trajectories:
        r_j'' = -E(t) e_z - Z_j(t) r_j / (r_j^2 + a^2)^(3/2)
                + lambda_ee (r_j - r_{3-j}) / (|r_1 - r_2|^2 + b^2)^(3/2)
    with Z_1(t) = Z - lambda_ee while electron 2 is bound (t < t_2) and Z_1 = Z_2 = Z
    once both electrons are in the continuum.
    Returns maximum simultaneous-return E_H = H_sys(t_r) + I_0 and E_T = T_1 + T_2 + I_0
    for both |z| <= z_rec and |z| <= z_rec_wide, plus minimum simultaneous core distance R_min.
    """
    Up_au = (E0_au * E0_au) / (4.0 * omega_au * omega_au)
    I0_eV = (Ip1_au + Ip2_au) * EV_PER_AU
    c_vol = solve_der_caustic(Ip1_au / Up_au, Ip2_au / Up_au, family=family)
    a1c, a2c, arc = float(c_vol["alpha_1"].real), float(c_vol["alpha_2"].real), float(c_vol["alpha_r"].real)
    shift = float(half_cycle_m) * math.pi

    if family == "1+3":
        a1_span = (-0.85, 0.45)
        a2_span = (-0.50, 0.55)
        n1, n2 = (40, 32) if not dim3 else (15, 13)
    elif family == "1+2":
        a1_span = (-0.75, 0.55)
        a2_span = (-0.50, 0.55)
        n1, n2 = (40, 32) if not dim3 else (15, 13)
    else:  # 1+1
        a1_span = (-0.65, 0.65)
        a2_span = (-0.45, 0.65)
        n1, n2 = (36, 36) if not dim3 else (13, 13)

    a1s = np.linspace(a1c + shift + a1_span[0], a1c + shift + a1_span[1], n1)
    a2s = np.linspace(a2c + shift + a2_span[0], a2c + shift + a2_span[1], n2)
    rhos = np.array([1.5, 2.5, 3.5, 4.5, 5.5]) if dim3 else np.array([0.0])
    vps = np.array([-0.40, -0.28, -0.16, -0.06, 0.0]) if dim3 else np.array([0.0])

    # Build trajectory ensemble
    A1, A2, RH, VP = np.meshgrid(a1s, a2s, rhos, vps, indexing="ij")
    a1f, a2f, rhf, vpf = A1.ravel(), A2.ravel(), RH.ravel(), VP.ravel()
    # In finite pulse, enforce birth inside active pulse support (t > 0)
    t1f, t2f = a1f / omega_au, a2f / omega_au
    if pulse_shape == "sin2":
        Tp = n_cycles * (2.0 * math.pi / omega_au)
        keep = (t1f > 0.15 * (2.0 * math.pi / omega_au)) & (t2f > 0.15 * (2.0 * math.pi / omega_au)) & (t2f < Tp - 15.0)
        a1f, a2f, rhf, vpf = a1f[keep], a2f[keep], rhf[keep], vpf[keep]
        t1f, t2f = t1f[keep], t2f[keep]

    N = len(a1f)
    if N == 0:
        return {"blocked": True, "E_H_eV": float("nan"), "E_T_eV": float("nan"), "min_r_sim_au": float("nan")}

    e1_first = t1f <= t2f
    t_early = np.minimum(t1f, t2f)
    t_late = np.maximum(t1f, t2f)
    Z1_pre = max(Z_val - lambda_ee, 0.0)

    # Precompute unique tunnel exits
    ex1_map = {
        float(a): _coulomb_tunnel_exit_z(
            float(_pulse_E_real(float(a) / omega_au, E0_au, omega_au, pulse_shape, n_cycles)),
            Ip1_au, Z1_pre, a2,
        )
        for a in np.unique(a1f)
    }
    ex2_map = {
        float(a): _coulomb_tunnel_exit_z(
            float(_pulse_E_real(float(a) / omega_au, E0_au, omega_au, pulse_shape, n_cycles)),
            Ip2_au, Z_val, a2,
        )
        for a in np.unique(a2f)
    }
    z1 = np.array([ex1_map[float(a)] for a in a1f], dtype=np.float64)
    z2 = np.array([ex2_map[float(a)] for a in a2f], dtype=np.float64)
    x1 = rhf.copy()
    x2 = -rhf.copy()
    vz1 = np.zeros(N, dtype=np.float64)
    vx1 = vpf.copy()
    vz2 = np.zeros(N, dtype=np.float64)
    vx2 = -vpf.copy()

    # Stage 1: advance earlier-born electron alone from t_early to t_late
    max_d12 = float(np.max(t_late - t_early))
    if max_d12 > 1e-9:
        M1 = max(12, int(math.ceil(max_d12 / dt_rk4)))
        h1 = (t_late - t_early) / M1
        t = t_early.copy()
        ze = np.where(e1_first, z1, z2)
        xe = np.where(e1_first, x1, x2)
        vze = np.where(e1_first, vz1, vz2)
        vxe = np.where(e1_first, vx1, vx2)
        Ze = np.where(e1_first, Z1_pre, Z_val)
        for _ in range(M1):
            def _d1(tt, zz, xx, vzz, vxx):
                E = _pulse_E_real(tt, E0_au, omega_au, pulse_shape, n_cycles)
                r3 = (zz * zz + xx * xx + a2) ** 1.5
                ax = (-Ze * xx / r3) if dim3 else np.zeros_like(xx)
                return vzz, vxx, -E - Ze * zz / r3, ax

            k1 = _d1(t, ze, xe, vze, vxe)
            k2 = _d1(t + 0.5 * h1, ze + 0.5 * h1 * k1[0], xe + 0.5 * h1 * k1[1], vze + 0.5 * h1 * k1[2], vxe + 0.5 * h1 * k1[3])
            k3 = _d1(t + 0.5 * h1, ze + 0.5 * h1 * k2[0], xe + 0.5 * h1 * k2[1], vze + 0.5 * h1 * k2[2], vxe + 0.5 * h1 * k2[3])
            k4 = _d1(t + h1, ze + h1 * k3[0], xe + h1 * k3[1], vze + h1 * k3[2], vxe + h1 * k3[3])
            ze += (h1 / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            xe += (h1 / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            vze += (h1 / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            vxe += (h1 / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            t += h1
        z1 = np.where(e1_first, ze, z1)
        x1 = np.where(e1_first, xe, x1)
        vz1 = np.where(e1_first, vze, vz1)
        vx1 = np.where(e1_first, vxe, vx1)
        z2 = np.where(~e1_first, ze, z2)
        x2 = np.where(~e1_first, xe, x2)
        vz2 = np.where(~e1_first, vze, vz2)
        vx2 = np.where(~e1_first, vxe, vx2)

    # Record exact state at t_late for DOP853 verification of winning orbit
    z1_late, x1_late, vz1_late, vx1_late = z1.copy(), x1.copy(), vz1.copy(), vx1.copy()
    z2_late, x2_late, vz2_late, vx2_late = z2.copy(), x2.copy(), vz2.copy(), vx2.copy()

    # Stage 2: coupled 2e propagation from t_late to t_end
    t_end = (arc + shift + 0.95) / omega_au
    if pulse_shape == "sin2":
        t_end = min(t_end, n_cycles * (2.0 * math.pi / omega_au))
    M2 = max(100, int(math.ceil(float(np.max(t_end - t_late)) / dt_rk4)))
    h2 = (t_end - t_late) / M2
    t = t_late.copy()

    ar_lo = arc + shift - 1.50
    ar_hi = arc + shift + 0.85
    best_tight: Tuple[float, float, Optional[Dict[str, Any]]] = (-1e9, -1e9, None)
    best_wide: Tuple[float, float, Optional[Dict[str, Any]]] = (-1e9, -1e9, None)
    min_r_sim = 1e9

    for _ in range(M2):
        def _d2(tt, zz1, xx1, zz2, xx2, vz1v, vx1v, vz2v, vx2v):
            E = _pulse_E_real(tt, E0_au, omega_au, pulse_shape, n_cycles)
            r1_3 = (zz1 * zz1 + xx1 * xx1 + a2) ** 1.5
            r2_3 = (zz2 * zz2 + xx2 * xx2 + a2) ** 1.5
            dz, dx = zz1 - zz2, xx1 - xx2
            r12_3 = (dz * dz + dx * dx + b2) ** 1.5
            az1 = -E - Z_val * zz1 / r1_3 + lambda_ee * dz / r12_3
            az2 = -E - Z_val * zz2 / r2_3 - lambda_ee * dz / r12_3
            if dim3:
                ax1 = -Z_val * xx1 / r1_3 + lambda_ee * dx / r12_3
                ax2 = -Z_val * xx2 / r2_3 - lambda_ee * dx / r12_3
            else:
                ax1 = np.zeros_like(xx1)
                ax2 = np.zeros_like(xx2)
            return vz1v, vx1v, vz2v, vx2v, az1, ax1, az2, ax2

        k1 = _d2(t, z1, x1, z2, x2, vz1, vx1, vz2, vx2)
        k2 = _d2(t + 0.5 * h2, z1 + 0.5 * h2 * k1[0], x1 + 0.5 * h2 * k1[1], z2 + 0.5 * h2 * k1[2], x2 + 0.5 * h2 * k1[3], vz1 + 0.5 * h2 * k1[4], vx1 + 0.5 * h2 * k1[5], vz2 + 0.5 * h2 * k1[6], vx2 + 0.5 * h2 * k1[7])
        k3 = _d2(t + 0.5 * h2, z1 + 0.5 * h2 * k2[0], x1 + 0.5 * h2 * k2[1], z2 + 0.5 * h2 * k2[2], x2 + 0.5 * h2 * k2[3], vz1 + 0.5 * h2 * k2[4], vx1 + 0.5 * h2 * k2[5], vz2 + 0.5 * h2 * k2[6], vx2 + 0.5 * h2 * k2[7])
        k4 = _d2(t + h2, z1 + h2 * k3[0], x1 + h2 * k3[1], z2 + h2 * k3[2], x2 + h2 * k3[3], vz1 + h2 * k3[4], vx1 + h2 * k3[5], vz2 + h2 * k3[6], vx2 + h2 * k3[7])
        z1 += (h2 / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        x1 += (h2 / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        z2 += (h2 / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        x2 += (h2 / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        vz1 += (h2 / 6.0) * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
        vx1 += (h2 / 6.0) * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
        vz2 += (h2 / 6.0) * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6])
        vx2 += (h2 / 6.0) * (k1[7] + 2.0 * k2[7] + 2.0 * k3[7] + k4[7])
        t += h2

        win = (omega_au * t >= ar_lo) & (omega_au * t <= ar_hi) & (t - t_late >= 18.0)
        if np.any(win):
            iw = np.where(win)[0]
            rm_z = np.maximum(np.abs(z1[iw]), np.abs(z2[iw]))
            rm_3d = np.maximum(np.sqrt(z1[iw] ** 2 + x1[iw] ** 2), np.sqrt(z2[iw] ** 2 + x2[iw] ** 2))
            mr = float(np.min(rm_3d if not dim3 else rm_z))
            if mr < min_r_sim:
                min_r_sim = mr
            x_ok = (np.abs(x1[iw]) <= rho_rec_3d) & (np.abs(x2[iw]) <= rho_rec_3d) if dim3 else np.ones(len(iw), dtype=bool)

            for r_lim, is_wide in ((z_rec, False), (z_rec_wide, True)):
                hit = (rm_z <= r_lim) & x_ok
                if np.any(hit):
                    ih = iw[hit]
                    T = 0.5 * (vz1[ih] ** 2 + vx1[ih] ** 2 + vz2[ih] ** 2 + vx2[ih] ** 2)
                    V = (
                        -Z_val / np.sqrt(z1[ih] ** 2 + x1[ih] ** 2 + a2)
                        - Z_val / np.sqrt(z2[ih] ** 2 + x2[ih] ** 2 + a2)
                        + lambda_ee / np.sqrt((z1[ih] - z2[ih]) ** 2 + (x1[ih] - x2[ih]) ** 2 + b2)
                    )
                    H = T + V
                    j = int(np.argmax(H))
                    cur = best_wide if is_wide else best_tight
                    if float(H[j]) > cur[0]:
                        ii = int(ih[j])
                        rec = {
                            "idx": ii,
                            "a1_rad": float(a1f[ii]),
                            "a2_rad": float(a2f[ii]),
                            "ar_rad": float(omega_au * t[ii]),
                            "t_late_au": float(t_late[ii]),
                            "t_ret_au": float(t[ii]),
                            "rho0_au": float(rhf[ii]),
                            "vp0_au": float(vpf[ii]),
                            "z1_ret_au": float(z1[ii]),
                            "x1_ret_au": float(x1[ii]),
                            "z2_ret_au": float(z2[ii]),
                            "x2_ret_au": float(x2[ii]),
                            "r12_ret_au": float(math.hypot(z1[ii] - z2[ii], x1[ii] - x2[ii])),
                            "T_au": float(T[j]),
                            "V_au": float(V[j]),
                            "H_au": float(H[j]),
                            "y_late": [
                                float(z1_late[ii]), float(x1_late[ii]), float(z2_late[ii]), float(x2_late[ii]),
                                float(vz1_late[ii]), float(vx1_late[ii]), float(vz2_late[ii]), float(vx2_late[ii]),
                            ],
                        }
                        if is_wide:
                            best_wide = (float(H[j]), float(T[j]), rec)
                        else:
                            best_tight = (float(H[j]), float(T[j]), rec)

    def _pack(entry: Tuple[float, float, Optional[Dict[str, Any]]]) -> Dict[str, Any]:
        h_au, t_au, rec = entry
        if rec is None:
            return {"blocked": True, "E_H_eV": float("nan"), "E_T_eV": float("nan")}
        out = {k: v for k, v in rec.items() if k not in ("idx", "y_late")}
        out["blocked"] = False
        out["E_H_eV"] = h_au * EV_PER_AU + I0_eV
        out["E_T_eV"] = t_au * EV_PER_AU + I0_eV
        return out

    return {
        "tight_z_le_2p5": _pack(best_tight),
        "wide_z_le_3p5": _pack(best_wide),
        "min_r_sim_au": float(min_r_sim),
        "_best_tight_raw": best_tight[2],
        "_best_wide_raw": best_wide[2],
    }


def _dop853_verify_orbit(
    raw_rec: Dict[str, Any],
    E0_au: float,
    omega_au: float,
    lambda_ee: float,
    Z_val: float,
    dim3: bool,
    a2: float = 0.50,
    b2: float = 0.328,
    pulse_shape: str = "cw",
    n_cycles: float = 8.0,
) -> Dict[str, float]:
    """Verify RK4 orbit against DOP853 (rtol=1e-11, atol=1e-13) + exact work-energy & field-free conservation."""
    y0 = np.array(raw_rec["y_late"] + [0.0], dtype=np.float64)  # 9th state = laser work integral W
    t0, tf = float(raw_rec["t_late_au"]), float(raw_rec["t_ret_au"])

    def _H(s):
        z1, x1, z2, x2, vz1, vx1, vz2, vx2 = s[:8]
        T = 0.5 * (vz1 * vz1 + vx1 * vx1 + vz2 * vz2 + vx2 * vx2)
        V = (
            -Z_val / math.sqrt(z1 * z1 + x1 * x1 + a2)
            - Z_val / math.sqrt(z2 * z2 + x2 * x2 + a2)
            + lambda_ee / math.sqrt((z1 - z2) ** 2 + (x1 - x2) ** 2 + b2)
        )
        return T + V, T

    def _rhs(t, s, field_on: bool = True):
        z1, x1, z2, x2, vz1, vx1, vz2, vx2, _ = s
        E = float(_pulse_E_real(t, E0_au, omega_au, pulse_shape, n_cycles)) if field_on else 0.0
        r1_3 = (z1 * z1 + x1 * x1 + a2) ** 1.5
        r2_3 = (z2 * z2 + x2 * x2 + a2) ** 1.5
        dz, dx = z1 - z2, x1 - x2
        r12_3 = (dz * dz + dx * dx + b2) ** 1.5
        az1 = -E - Z_val * z1 / r1_3 + lambda_ee * dz / r12_3
        az2 = -E - Z_val * z2 / r2_3 - lambda_ee * dz / r12_3
        ax1 = (-Z_val * x1 / r1_3 + lambda_ee * dx / r12_3) if dim3 else 0.0
        ax2 = (-Z_val * x2 / r2_3 - lambda_ee * dx / r12_3) if dim3 else 0.0
        dW = -E * (vz1 + vz2)
        return [vz1, vx1, vz2, vx2, az1, ax1, az2, ax2, dW]

    sol = solve_ivp(lambda t, s: _rhs(t, s, True), (t0, tf), y0, method="DOP853", rtol=1e-11, atol=1e-13)
    H_init, _ = _H(y0)
    H_fin, T_fin = _H(sol.y[:, -1])
    W_laser = float(sol.y[8, -1])
    work_energy_err_au = abs((H_fin - H_init) - W_laser)
    rk4_vs_dop853_H_eV = abs(H_fin - float(raw_rec["H_au"])) * EV_PER_AU
    rk4_vs_dop853_T_eV = abs(T_fin - float(raw_rec["T_au"])) * EV_PER_AU

    # Field-free exact Hamiltonian conservation check over same duration
    sol_ff = solve_ivp(lambda t, s: _rhs(t, s, False), (t0, tf), y0, method="DOP853", rtol=1e-11, atol=1e-13)
    H_ff_fin, _ = _H(sol_ff.y[:, -1])
    field_free_drift_au = abs(H_ff_fin - H_init)

    return {
        "dop853_work_energy_err_au": float(work_energy_err_au),
        "dop853_field_free_H_drift_au": float(field_free_drift_au),
        "rk4_vs_dop853_H_err_eV": float(rk4_vs_dop853_H_eV),
        "rk4_vs_dop853_T_err_eV": float(rk4_vs_dop853_T_eV),
    }


def run_control_c1() -> Dict[str, Any]:
    print("\n=== Running C1: Eikonal Endpoint Decomposition & Coupled 2e Trajectories ===", flush=True)
    _require_mem("C1")
    t0 = time.perf_counter()

    camp_c = json.loads((RESULTS_DIR / "coulomb_vee_tdse_comparison.json").read_text(encoding="utf-8"))
    tdse_dial_map = {round(float(r["lambda_ee"]), 2): r for r in camp_c["tdse_1d1d_lambda_ee_dial_I150"]["rows"]}
    tdse_1d_map = {r["label"]: r for r in camp_c["legacy_1d_and_wang2026_confrontation"]}
    tdse_3d_map = {r["label"]: r for r in camp_c["lineshine_3d_tdse_confrontation"]}

    # --- Part A: Exact Leibniz Endpoint Decomposition ---
    leibniz_lambda_sweep: List[Dict[str, Any]] = []
    for lam in (0.0, 0.25, 0.50, 0.75, 1.0):
        tr_row = tdse_dial_map[round(lam, 2)]
        ip1_au = float(tr_row["Ip1_lam_eV"]) / EV_PER_AU
        ip2_au = float(tr_row["Ip2_eV"]) / EV_PER_AU
        for fam in ("1+1", "1+2", "1+3"):
            d = decompose_eikonal_eq9_row(
                E0_au=0.206741, omega_au=OMEGA_400, Ip1_au=ip1_au, Ip2_au=ip2_au,
                family=fam, Z=2.0, lambda_ee=lam,
            )
            d["tdse_1d_der_eV"] = float(tr_row["der_eV"]) if not math.isnan(float(tr_row["der_eV"])) else float("nan")
            leibniz_lambda_sweep.append(d)

    leibniz_intensity_sweep: List[Dict[str, Any]] = []
    for itag, I15, E0_v in INTENSITY_CASES:
        for fam in ("1+1", "1+2", "1+3"):
            d = decompose_eikonal_eq9_row(
                E0_au=E0_v, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
                family=fam, Z=2.0, lambda_ee=1.0,
            )
            d["intensity_tag"] = itag
            d["intensity_1e15_Wcm2"] = I15
            leibniz_intensity_sweep.append(d)

    max_leibniz_err = max(
        max(r["vee_decomp"]["abs_err_vs_fd_eV"], r["coul_decomp"]["abs_err_vs_fd_eV"])
        for r in (leibniz_lambda_sweep + leibniz_intensity_sweep)
    )
    max_lean_id_err = max(r["vee_decomp"]["lean_id_abs_err_eV"] for r in (leibniz_lambda_sweep + leibniz_intensity_sweep))
    print(f"  [C1-A] Leibniz max err vs FD = {max_leibniz_err:.2e} eV | Lean 2-body identity err = {max_lean_id_err:.2e} eV", flush=True)

    # --- Part B: Non-Perturbative Coupled 2e Trajectories ---
    # 1. Lambda_ee sweep at I=1.50 (CW, both Z=0+V_ee and full Z_j(t)+V_ee, 1D vs 3D)
    coupled_lambda_sweep: List[Dict[str, Any]] = []
    conservation_checks: List[Dict[str, Any]] = []

    for lam in (0.0, 0.25, 0.50, 0.75, 1.0):
        tr_row = tdse_dial_map[round(lam, 2)]
        ip1_au = float(tr_row["Ip1_lam_eV"]) / EV_PER_AU
        ip2_au = float(tr_row["Ip2_eV"]) / EV_PER_AU
        for fam in ("1+3", "1+2", "1+1"):
            vol_cw = tr_row["sfa_and_eikonal"][fam]["cw_volkov_eV"]
            vol_8c = tr_row["sfa_and_eikonal"][fam]["sin2_8cyc_volkov_eV"]
            eik_8c = tr_row["sfa_and_eikonal"][fam]["shifted_8cyc_eV"]

            r1d_z0 = _solve_coupled_2e_family(
                E0_au=0.206741, omega_au=OMEGA_400, Ip1_au=ip1_au, Ip2_au=ip2_au,
                family=fam, lambda_ee=lam, dim3=False, Z_val=0.0, pulse_shape="cw",
            )
            r1d_full = _solve_coupled_2e_family(
                E0_au=0.206741, omega_au=OMEGA_400, Ip1_au=ip1_au, Ip2_au=ip2_au,
                family=fam, lambda_ee=lam, dim3=False, Z_val=2.0, pulse_shape="cw",
            )
            r3d_full = _solve_coupled_2e_family(
                E0_au=0.206741, omega_au=OMEGA_400, Ip1_au=ip1_au, Ip2_au=ip2_au,
                family=fam, lambda_ee=lam, dim3=True, Z_val=2.0, pulse_shape="cw",
            )
            # Verify representative winning orbits with DOP853
            if lam in (0.50, 1.0):
                for tag_c, res_obj, zv, d3 in (
                    (f"lam{lam:.2f}_{fam}_1D_Z0", r1d_z0, 0.0, False),
                    (f"lam{lam:.2f}_{fam}_1D_full", r1d_full, 2.0, False),
                    (f"lam{lam:.2f}_{fam}_3D_full", r3d_full, 2.0, True),
                ):
                    raw = res_obj["_best_tight_raw"] or res_obj["_best_wide_raw"]
                    if raw is not None:
                        chk = _dop853_verify_orbit(raw, 0.206741, OMEGA_400, lam, zv, d3)
                        assert chk["dop853_work_energy_err_au"] < 1e-8, f"Work-energy drift on {tag_c}: {chk}"
                        assert chk["dop853_field_free_H_drift_au"] < 1e-10, f"Field-free drift on {tag_c}: {chk}"
                        conservation_checks.append({"tag": tag_c, **chk})

            def _strip(d):
                return {k: v for k, v in d.items() if not k.startswith("_")}

            coupled_lambda_sweep.append({
                "lambda_ee": lam,
                "family": fam,
                "Ip1_eV": float(tr_row["Ip1_lam_eV"]),
                "I0_eV": float(tr_row["I0_lam_eV"]),
                "tdse_1d_der_eV": float(tr_row["der_eV"]),
                "volkov_cw_eV": vol_cw,
                "volkov_8cyc_eV": vol_8c,
                "eikonal_shifted_8cyc_eV": eik_8c,
                "coupled_1d_Z0_Vee": _strip(r1d_z0),
                "coupled_1d_full_Zj_Vee": _strip(r1d_full),
                "coupled_3d_full_Zj_Vee": _strip(r3d_full),
            })

    # 2. Intensity sweep I in {0.90, 1.50, 2.00, 2.25} at lambda_ee=1.0 (CW AND 8-cycle sin^2)
    coupled_intensity_sweep: List[Dict[str, Any]] = []
    for itag, I15, E0_v in INTENSITY_CASES:
        Up_au = (E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)
        Up_eV = Up_au * EV_PER_AU
        p8 = LaserPulse("sin2", E0=E0_v, omega=OMEGA_400, n_cycles=8.0, n_gl=96)
        tdse_1d_der = float(tdse_1d_map[f"1D_{itag}"]["tdse_der_eV"])
        lbl3d = "3D_88ch_I090" if itag == "I090" else ("3D_88ch_I150" if itag == "I150" else ("3D_52ch_I200" if itag == "I200" else None))
        tdse_3d_der = float(tdse_3d_map[lbl3d]["der_eV"]) if lbl3d else float("nan")

        for fam in ("1+3", "1+2", "1+1"):
            vol_cw = solve_der_caustic(IP1_HE_AU / Up_au, IP2_HE_AU / Up_au, fam)["omega_c_re_up"] * Up_eV
            fp8 = solve_finite_pulse_2e_caustic(p8, IP1_HE_AU, IP2_HE_AU, fam)
            m_best = int(fp8["cycle_shift_half"])

            r1d_cw_z0 = _solve_coupled_2e_family(
                E0_au=E0_v, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
                family=fam, lambda_ee=1.0, dim3=False, Z_val=0.0, pulse_shape="cw",
            )
            r1d_cw_full = _solve_coupled_2e_family(
                E0_au=E0_v, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
                family=fam, lambda_ee=1.0, dim3=False, Z_val=2.0, pulse_shape="cw",
            )
            r3d_cw_full = _solve_coupled_2e_family(
                E0_au=E0_v, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
                family=fam, lambda_ee=1.0, dim3=True, Z_val=2.0, pulse_shape="cw",
            )
            r1d_8c_z0 = _solve_coupled_2e_family(
                E0_au=E0_v, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
                family=fam, lambda_ee=1.0, dim3=False, Z_val=0.0, pulse_shape="sin2", n_cycles=8.0, half_cycle_m=m_best,
            )
            r1d_8c_full = _solve_coupled_2e_family(
                E0_au=E0_v, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
                family=fam, lambda_ee=1.0, dim3=False, Z_val=2.0, pulse_shape="sin2", n_cycles=8.0, half_cycle_m=m_best,
            )
            r3d_8c_full = _solve_coupled_2e_family(
                E0_au=E0_v, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
                family=fam, lambda_ee=1.0, dim3=True, Z_val=2.0, pulse_shape="sin2", n_cycles=8.0, half_cycle_m=m_best,
            )

            # DOP853 verification on 8-cycle sin^2 I150 3D 1+1 and 1D 1+3
            if itag == "I150" and fam in ("1+1", "1+3"):
                for tag_c, res_obj, zv, d3 in (
                    (f"8cyc_I150_{fam}_1D_Z0", r1d_8c_z0, 0.0, False),
                    (f"8cyc_I150_{fam}_3D_full", r3d_8c_full, 2.0, True),
                ):
                    raw = res_obj["_best_tight_raw"] or res_obj["_best_wide_raw"]
                    if raw is not None:
                        chk = _dop853_verify_orbit(raw, E0_v, OMEGA_400, 1.0, zv, d3, pulse_shape="sin2", n_cycles=8.0)
                        assert chk["dop853_work_energy_err_au"] < 1e-8
                        conservation_checks.append({"tag": tag_c, **chk})

            def _strip(d):
                return {k: v for k, v in d.items() if not k.startswith("_")}

            coupled_intensity_sweep.append({
                "intensity_tag": itag,
                "intensity_1e15_Wcm2": I15,
                "E0_au": E0_v,
                "Up_eV": Up_eV,
                "family": fam,
                "active_8cyc_half_cycle_m": m_best,
                "volkov_cw_eV": vol_cw,
                "volkov_8cyc_sin2_eV": fp8["omega_c_re_eV"],
                "tdse_1d_der_eV": tdse_1d_der,
                "tdse_3d_der_eV": tdse_3d_der,
                "cw_1d_Z0_Vee": _strip(r1d_cw_z0),
                "cw_1d_full_Zj_Vee": _strip(r1d_cw_full),
                "cw_3d_full_Zj_Vee": _strip(r3d_cw_full),
                "sin2_8cyc_1d_Z0_Vee": _strip(r1d_8c_z0),
                "sin2_8cyc_1d_full_Zj_Vee": _strip(r1d_8c_full),
                "sin2_8cyc_3d_full_Zj_Vee": _strip(r3d_8c_full),
            })

    # 3. Coordinator #57 TDSE-M3 coupled trajectory check on N_c=4 sin^2 at I=0.90 (1+3: 142.96 TDSE vs 136.80 SFA)
    p4 = LaserPulse("sin2", E0=0.160000, omega=OMEGA_400, n_cycles=4.0, n_gl=96)
    fp4_13 = solve_finite_pulse_2e_caustic(p4, IP1_HE_AU, IP2_HE_AU, "1+3")
    n4_checks = {}
    for m_h in (3, 4):
        n4_1d_z0 = _solve_coupled_2e_family(
            E0_au=0.160000, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
            family="1+3", lambda_ee=1.0, dim3=False, Z_val=0.0, pulse_shape="sin2", n_cycles=4.0, half_cycle_m=m_h,
        )
        n4_1d_full = _solve_coupled_2e_family(
            E0_au=0.160000, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
            family="1+3", lambda_ee=1.0, dim3=False, Z_val=2.0, pulse_shape="sin2", n_cycles=4.0, half_cycle_m=m_h,
        )
        n4_checks[f"m{m_h}"] = {
            "coupled_1d_Z0_Vee": {k: v for k, v in n4_1d_z0.items() if not k.startswith("_")},
            "coupled_1d_full_Zj_Vee": {k: v for k, v in n4_1d_full.items() if not k.startswith("_")},
        }

    # RK4 step-refinement check (dt=0.04 vs dt=0.02 on I150 CW 1+3 1D Z0)
    r_dt04 = _solve_coupled_2e_family(
        E0_au=0.206741, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
        family="1+3", lambda_ee=1.0, dim3=False, Z_val=0.0, dt_rk4=0.04,
    )
    r_dt02 = _solve_coupled_2e_family(
        E0_au=0.206741, omega_au=OMEGA_400, Ip1_au=IP1_HE_AU, Ip2_au=IP2_HE_AU,
        family="1+3", lambda_ee=1.0, dim3=False, Z_val=0.0, dt_rk4=0.02,
    )
    rk4_dt_diff_eV = abs(r_dt04["tight_z_le_2p5"]["E_H_eV"] - r_dt02["tight_z_le_2p5"]["E_H_eV"])

    max_we_err = max(c["dop853_work_energy_err_au"] for c in conservation_checks)
    max_ff_err = max(c["dop853_field_free_H_drift_au"] for c in conservation_checks)
    max_rk4_err = max(c["rk4_vs_dop853_H_err_eV"] for c in conservation_checks)
    print(
        f"  [C1-B] Done in {time.perf_counter()-t0:.1f}s | DOP853 max work-energy err={max_we_err:.2e} a.u., "
        f"field-free drift={max_ff_err:.2e} a.u., RK4 vs DOP853 H err={max_rk4_err:.2e} eV, dt04 vs dt02={rk4_dt_diff_eV:.3f} eV",
        flush=True,
    )

    return {
        "leibniz_endpoint_decomposition": {
            "max_abs_err_vs_fd_eV": max_leibniz_err,
            "max_lean_two_body_identity_err_eV": max_lean_id_err,
            "lambda_ee_sweep_I150": leibniz_lambda_sweep,
            "intensity_sweep_lam1": leibniz_intensity_sweep,
        },
        "coupled_2e_trajectories": {
            "dop853_conservation_checks": conservation_checks,
            "max_dop853_work_energy_err_au": max_we_err,
            "max_dop853_field_free_drift_au": max_ff_err,
            "max_rk4_vs_dop853_H_err_eV": max_rk4_err,
            "rk4_dt04_vs_dt02_grid_diff_eV": rk4_dt_diff_eV,
            "lambda_ee_sweep_I150": coupled_lambda_sweep,
            "intensity_sweep_lam1": coupled_intensity_sweep,
            "nc4_sin2_I090_1p3_check": {
                "sfa_nc4_sin2_1p3_eV": fp4_13["omega_c_re_eV"],
                "sfa_nc4_sin2_half_cycle_scan": fp4_13["half_cycle_scan_eV"],
                "tdse_1d_nc4_sin2_der_eV": 142.9644154723011,
                "half_cycles": n4_checks,
            },
        },
    }


# ============================================================================
# C2: Non-Factorized 2D Dyson-Ordered & Momentum-Dependent Vertex 2e-SFA
# ============================================================================
def _vertex_eval(
    vertex_name: str,
    T1: np.ndarray | complex,
    T2: np.ndarray | complex,
    c1: np.ndarray | complex,
    c2: np.ndarray | complex,
    u1r: np.ndarray | complex,
    u2r: np.ndarray | complex,
    Up_au: float,
    Ip1_au: float,
    Ip2_au: float,
    kappa_b: float = 1.0,
):
    """Evaluate coupled or factorized 2e recombination + ionization prefactor."""
    base = (T1 ** (-1.5)) * c1 * (T2 ** (-1.5)) * c2
    if vertex_name == "prefactor_3d":
        return base
    v1r = 2.0 * math.sqrt(Up_au) * u1r
    v2r = 2.0 * math.sqrt(Up_au) * u2r
    dv2 = (v1r - v2r) * (v1r - v2r)
    v_coul = 1.0 / (dv2 + kappa_b * kappa_b)
    if vertex_name == "coulomb_vee":
        return base * v_coul
    if vertex_name == "hydrogenic_1s_vee":
        d1 = v1r / ((v1r * v1r + 2.0 * Ip1_au) ** 2)
        d2 = v2r / ((v2r * v2r + 2.0 * Ip2_au) ** 2)
        return base * d1 * d2 * v_coul
    raise ValueError(f"Unknown vertex_name={vertex_name!r}")


def _direct_2d_nonfactorized_sfa(
    om_arr: np.ndarray,
    E0_au: float,
    omega_au: float,
    Ip1_au: float,
    Ip2_au: float,
    caustic: Dict[str, Any],
    *,
    vertex_name: str = "prefactor_3d",
    kappa_b: float = 1.0,
    domain: str = "square",  # "square", "dyson_ordered", "dyson_anti", "dyson_sym"
    n_b: int = 80,
    n_ret: int = 520,
    x_half: float = 1.15,
    y_shift: float = 0.0,
) -> np.ndarray:
    """
    Explicit non-factorized 2D birth-time (t1, t2) Gauss-Legendre Cauchy quadrature looped
    sequentially over a_r (peak scratch < 2 MiB RAM). Supports both full square domains and
    exact triangular Dyson-ordered domains (x1 <= x2) on a common imaginary shift y_mid.
    """
    Up_au = (E0_au * E0_au) / (4.0 * omega_au * omega_au)
    scale = Up_au / omega_au
    r1, r2 = Ip1_au / Up_au, Ip2_au / Up_au
    a1c, a2c = caustic["alpha_1"], caustic["alpha_2"]

    y_ret = np.linspace(2.6, 6.0, n_ret)
    dy = float(y_ret[1] - y_ret[0])
    wy = np.ones_like(y_ret)
    m_lo = y_ret < 3.0
    wy[m_lo] = 0.5 * (1.0 - np.cos(math.pi * (y_ret[m_lo] - 2.6) / 0.4))
    m_hi = y_ret > 5.6
    wy[m_hi] = 0.5 * (1.0 - np.cos(math.pi * (6.0 - y_ret[m_hi]) / 0.4))

    gx, gw = np.polynomial.legendre.leggauss(n_b)
    u = 0.5 * (gx + 1.0)
    wu = 0.5 * gw
    U, V = np.meshgrid(u, u, indexing="ij")
    WU, WV = np.meshgrid(wu, wu, indexing="ij")

    if domain in ("dyson_ordered", "dyson_anti", "dyson_sym"):
        xc = 0.5 * (float(a1c.real) + float(a2c.real))
        x_lo, x_hi = xc - x_half, xc + x_half
        L = x_hi - x_lo
        ym = 0.5 * (float(a1c.imag) + float(a2c.imag)) + y_shift
        if domain == "dyson_anti":
            # x2 <= x1
            X1 = x_lo + L * U
            X2 = x_lo + L * U * V
        else:
            # x1 <= x2
            X2 = x_lo + L * U
            X1 = x_lo + L * U * V
        W_2d = (L * L) * U * WU * WV
        A1 = X1 + 1j * ym
        A2 = X2 + 1j * ym
    elif domain == "square":
        x1_lo, x1_hi = float(a1c.real) - x_half, float(a1c.real) + x_half
        x2_lo, x2_hi = float(a2c.real) - x_half, float(a2c.real) + x_half
        L1, L2 = x1_hi - x1_lo, x2_hi - x2_lo
        A1 = (x1_lo + L1 * U) + 1j * (float(a1c.imag) + y_shift)
        A2 = (x2_lo + L2 * V) + 1j * (float(a2c.imag) + y_shift)
        W_2d = (L1 * L2) * WU * WV
    else:
        raise ValueError(f"Unknown domain={domain!r}")

    c1, s21 = np.cos(A1), np.sin(2.0 * A1)
    c2, s22 = np.cos(A2), np.sin(2.0 * A2)
    F_r = np.empty(n_ret, dtype=np.complex128)
    for k, ar_v in enumerate(y_ret):
        car, sar, s2ar = math.cos(float(ar_v)), math.sin(float(ar_v)), math.sin(2.0 * float(ar_v))
        T1 = ar_v - A1
        T2 = ar_v - A2
        k1 = -(car - c1) / T1
        k2 = -(car - c2) / T2
        u1r = k1 - sar
        u2r = k2 - sar
        S1 = (2.0 * k1 * k1 + 1.0) * T1 + 4.0 * k1 * (car - c1) - 0.5 * (s2ar - s21) + r1 * T1
        S2 = (2.0 * k2 * k2 + 1.0) * T2 + 4.0 * k2 * (car - c2) - 0.5 * (s2ar - s22) + r2 * T2
        g = _vertex_eval(vertex_name, T1, T2, c1, c2, u1r, u2r, Up_au, Ip1_au, Ip2_au, kappa_b)
        val = np.sum(W_2d * g * np.exp(-1j * scale * (S1 + S2)))
        if domain == "dyson_sym":
            # Strictly Dyson-ordered + exchange-symmetrized:
            # int_{t1<=t2} e^{-i[S(t1;Ip1)+S(t2;Ip2)]} + int_{t2<t1} e^{-i[S(t2;Ip1)+S(t1;Ip2)]} = 2 * val
            # (exact symmetry under swapping dummy variables t1 <-> t2 when vertex is symmetric in 1<->2)
            val = 2.0 * val
        F_r[k] = val

    prod_r = wy * F_r * dy
    return np.array([np.sum(prod_r * np.exp(1j * scale * float(om) * y_ret)) for om in om_arr], dtype=np.complex128)


def _compute_der_uniform_airy_with_vertex(
    om_arr: np.ndarray,
    E0_au: float,
    omega_au: float,
    Ip1_au: float,
    Ip2_au: float,
    family: str,
    vertex_name: str = "prefactor_3d",
    kappa_b: float = 1.0,
) -> Dict[str, Any]:
    """Exact 5D CFU Airy amplitude evaluating any smooth momentum-dependent vertex at (B_-, B_+)."""
    Up_au = (E0_au * E0_au) / (4.0 * omega_au * omega_au)
    Up_eV = Up_au * EV_PER_AU
    r1, r2 = Ip1_au / Up_au, Ip2_au / Up_au
    scale = Up_au / omega_au
    caustic = solve_der_caustic(r1, r2, family=family)
    zs, zl = _find_initial_2e_short_long_seeds(float(om_arr[0]), r1, r2, caustic)

    om_c_re = caustic["omega_c_re_up"]
    om_c_im = caustic["omega_c_im_up"]
    n = len(om_arr)
    M_unif = np.empty(n, dtype=np.complex128)
    sqrt_s = 0.0j
    sqrt_l = 0.0j
    prev_ang: Optional[float] = None
    pref_2pi = (2.0 * math.pi) ** 1.5

    def _unwrap(dphi_v: complex, cur_ang: Optional[float]) -> float:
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
                    cand_s = np.sqrt(1j * (scale ** 3) * sp_sk["det_M3"])
                    sqrt_s = -cand_s if abs(cand_s - sqrt_s) > abs(-cand_s - sqrt_s) else cand_s
                    cand_l = np.sqrt(1j * (scale ** 3) * sp_lk["det_M3"])
                    sqrt_l = -cand_l if abs(cand_l - sqrt_l) > abs(-cand_l - sqrt_l) else cand_l
                    prev_ang = _unwrap(0.5 * scale * (sp_lk["phi_red"] - sp_sk["phi_red"]), prev_ang)

        sp_s = solve_der_saddle_point(float(om_u), r1, r2, zs)
        sp_l = solve_der_saddle_point(float(om_u), r1, r2, zl)
        zs = (sp_s["alpha_1"], sp_s["alpha_2"], sp_s["alpha_r"])
        zl = (sp_l["alpha_1"], sp_l["alpha_2"], sp_l["alpha_r"])

        if idx == 0:
            sqrt_s = _gauss3d_denom_initial(sp_s["M_3x3"], scale)
            sqrt_l = _gauss3d_denom_initial(sp_l["M_3x3"], scale)
        else:
            cand_s = np.sqrt(1j * (scale ** 3) * sp_s["det_M3"])
            sqrt_s = -cand_s if abs(cand_s - sqrt_s) > abs(-cand_s - sqrt_s) else cand_s
            cand_l = np.sqrt(1j * (scale ** 3) * sp_l["det_M3"])
            sqrt_l = -cand_l if abs(cand_l - sqrt_l) > abs(-cand_l - sqrt_l) else cand_l

        ps = scale * sp_s["phi_red"]
        pl = scale * sp_l["phi_red"]
        gs = _vertex_eval(
            vertex_name, sp_s["tau_1"], sp_s["tau_2"], np.cos(sp_s["alpha_1"]), np.cos(sp_s["alpha_2"]),
            sp_s["k1_st"] - np.sin(sp_s["alpha_r"]), sp_s["k2_st"] - np.sin(sp_s["alpha_r"]),
            Up_au, Ip1_au, Ip2_au, kappa_b,
        )
        gl = _vertex_eval(
            vertex_name, sp_l["tau_1"], sp_l["tau_2"], np.cos(sp_l["alpha_1"]), np.cos(sp_l["alpha_2"]),
            sp_l["k1_st"] - np.sin(sp_l["alpha_r"]), sp_l["k2_st"] - np.sin(sp_l["alpha_r"]),
            Up_au, Ip1_au, Ip2_au, kappa_b,
        )
        As = (pref_2pi / sqrt_s) * gs
        Al = (pref_2pi / sqrt_l) * gl
        Phi_bar = 0.5 * (pl + ps)
        dPhi = 0.5 * (pl - ps)
        ang = _unwrap(dPhi, prev_ang)
        prev_ang = ang
        R = 1.5 * abs(dPhi)
        theta_z = (2.0 / 3.0) * (ang - 0.5 * math.pi)
        zeta = (R ** (2.0 / 3.0)) * np.exp(1j * theta_z)
        z_q = (R ** (1.0 / 6.0)) * np.exp(1j * 0.25 * theta_z)
        Ai_v, Aip_v, _, _ = airy(zeta)
        M_unif[idx] = math.sqrt(math.pi) * np.exp(1j * Phi_bar) * (
            (Al + 1j * As) * z_q * Ai_v - (Al - 1j * As) * (1.0 / z_q) * Aip_v
        )

    return {
        "caustic": caustic,
        "omega_eV": om_arr * Up_eV,
        "M_unif": M_unif,
        "S_unif": np.abs(M_unif) ** 2,
    }


def _spectrum_features(ev: np.ndarray, S: np.ndarray, caustic_re_eV: float, Up_eV: float, I0_eV: float) -> Dict[str, float]:
    """Extract peak energy, half-max shoulder past peak, and unified two-line knee."""
    pk_mask = (ev <= caustic_re_eV + 4.0) & (ev >= caustic_re_eV - 28.0)
    idx_sub = np.where(pk_mask)[0]
    i_pk = int(idx_sub[int(np.argmax(S[idx_sub]))])
    peak_eV = float(ev[i_pk])
    # Parabolic sub-grid refinement of peak
    if 0 < i_pk < len(ev) - 1:
        y0, y1, y2 = float(S[i_pk - 1]), float(S[i_pk]), float(S[i_pk + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-30:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) < 1.0:
                peak_eV = float(ev[i_pk] + delta * (ev[i_pk + 1] - ev[i_pk]))
    # Half-max crossing past peak
    tail_s = S[i_pk:] / max(float(S[i_pk]), 1e-300)
    tail_e = ev[i_pk:]
    ih = np.where(tail_s <= 0.5)[0]
    if len(ih) > 0 and ih[0] > 0:
        k1 = int(ih[0])
        frac = (0.5 - tail_s[k1 - 1]) / (tail_s[k1] - tail_s[k1 - 1])
        half_max_eV = float(tail_e[k1 - 1] + frac * (tail_e[k1] - tail_e[k1 - 1]))
    else:
        half_max_eV = float("nan")
    kn = _extract_2e_two_line_knee(
        ev, S, Up_eV=Up_eV, I0_eV=I0_eV, caustic_re_eV=caustic_re_eV,
        airy_peak_eV=peak_eV, floor_rel=1e-4, window_mode="caustic_anchored",
    )
    return {
        "peak_eV": peak_eV,
        "half_max_eV": half_max_eV,
        "two_line_knee_eV": kn["knee_eV"],
        "two_line_knee_unc_eV": kn["knee_unc_eV"],
    }


def run_control_c2() -> Dict[str, Any]:
    print("\n=== Running C2: Non-Factorized 2D Dyson-Ordered & Momentum-Vertex 2e-SFA ===", flush=True)
    _require_mem("C2")
    t0 = time.perf_counter()

    dyson_rows: List[Dict[str, Any]] = []
    vertex_rows: List[Dict[str, Any]] = []
    convergence_audit: Dict[str, Any] = {}

    for itag, I15, E0_v in (("I090", 0.90, 0.160000), ("I150", 1.50, 0.206741), ("I200", 2.00, 0.238724)):
        Up_au = (E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)
        Up_eV = Up_au * EV_PER_AU
        scale = Up_au / OMEGA_400
        r1, r2 = IP1_HE_AU / Up_au, IP2_HE_AU / Up_au

        # --- Part (a): Strictly Dyson-ordered + exchange-symmetrized (1+1) ---
        c11 = solve_der_caustic(r1, r2, "1+1")
        om_c = c11["omega_c_re_up"]
        om_grid = np.linspace(om_c - 2.2, om_c + 2.2, 161)
        ev_grid = om_grid * Up_eV
        band = (om_grid >= om_c - 0.7) & (om_grid <= om_c + 0.7)

        M_fac = direct_sfa_2e_factorized_cauchy(om_grid, r1, r2, scale, c11, dipole_model="prefactor_3d")
        M_ord = _direct_2d_nonfactorized_sfa(
            om_grid, E0_v, OMEGA_400, IP1_HE_AU, IP2_HE_AU, c11,
            vertex_name="prefactor_3d", domain="dyson_ordered", n_b=80, n_ret=520,
        )
        M_anti = _direct_2d_nonfactorized_sfa(
            om_grid, E0_v, OMEGA_400, IP1_HE_AU, IP2_HE_AU, c11,
            vertex_name="prefactor_3d", domain="dyson_anti", n_b=80, n_ret=520,
        )
        M_sym = 2.0 * M_ord
        M_ai = compute_der_uniform_airy_spectrum(om_grid, E0_v, OMEGA_400, IP1_HE_AU, IP2_HE_AU, "1+1")["M_unif"]

        # Exact partition identity check: M_ord + M_anti == M_square (and matches M_fac)
        M_sum_part = M_ord + M_anti
        part_vs_fac_med = float(np.median(np.abs(M_sum_part[band] - M_fac[band]) / np.abs(M_fac[band])))

        f_ai = _spectrum_features(ev_grid, np.abs(M_ai) ** 2, om_c * Up_eV, Up_eV, I0_HE_EV)
        f_fac = _spectrum_features(ev_grid, np.abs(M_fac) ** 2, om_c * Up_eV, Up_eV, I0_HE_EV)
        f_ord = _spectrum_features(ev_grid, np.abs(M_ord) ** 2, om_c * Up_eV, Up_eV, I0_HE_EV)

        # Normalized lineshape comparison against 5D CFU Airy across caustic band
        stokes_ratio_med = float(np.median(np.abs(M_ord[band]) / np.abs(M_fac[band])))
        c_fit = np.vdot(M_ai[band], M_ord[band]) / np.vdot(M_ai[band], M_ai[band])
        ord_vs_ai_norm_mag = float(
            np.median(np.abs(np.abs(M_ord[band]) - abs(c_fit) * np.abs(M_ai[band])) / np.maximum(abs(c_fit) * np.abs(M_ai[band]), 1e-30))
        )
        ord_vs_ai_norm_cplx = float(
            np.median(np.abs(M_ord[band] - c_fit * M_ai[band]) / np.maximum(abs(c_fit) * np.abs(M_ai[band]), 1e-30))
        )
        fac_vs_ai_mag = float(np.median(np.abs(np.abs(M_fac[band]) - np.abs(M_ai[band])) / np.abs(M_fac[band])))

        dyson_rows.append({
            "intensity_tag": itag,
            "intensity_1e15_Wcm2": I15,
            "E0_au": E0_v,
            "Up_eV": Up_eV,
            "caustic_re_eV": om_c * Up_eV,
            "Re_a1_minus_Re_a2_rad": float(c11["alpha_1"].real - c11["alpha_2"].real),
            "Im_a1_rad": float(c11["alpha_1"].imag),
            "Im_a2_rad": float(c11["alpha_2"].imag),
            "partition_Mord_plus_Manti_vs_Mfac_med_rel_err": part_vs_fac_med,
            "dyson_stokes_amp_ratio_Mord_over_Mfac": stokes_ratio_med,
            "dyson_sym_amp_ratio_2Mord_over_Mfac": 2.0 * stokes_ratio_med,
            "stokes_complex_factor_re": float(np.real(c_fit)),
            "stokes_complex_factor_im": float(np.imag(c_fit)),
            "fac_vs_airy_caustic_band_med_mag_err": fac_vs_ai_mag,
            "dyson_vs_airy_scaled_med_mag_err": ord_vs_ai_norm_mag,
            "dyson_vs_airy_scaled_med_cplx_err": ord_vs_ai_norm_cplx,
            "features_airy": f_ai,
            "features_factorized": f_fac,
            "features_dyson_ordered": f_ord,
            "dyson_minus_fac_peak_shift_eV": f_ord["peak_eV"] - f_fac["peak_eV"],
            "dyson_minus_fac_half_max_shift_eV": f_ord["half_max_eV"] - f_fac["half_max_eV"],
            "dyson_minus_fac_knee_shift_eV": f_ord["two_line_knee_eV"] - f_fac["two_line_knee_eV"],
        })

        # Grid convergence + Cauchy y_mid invariance audit at I=1.50
        if itag == "I150":
            om_chk = np.linspace(om_c - 1.0, om_c + 1.0, 21)
            m_80 = _direct_2d_nonfactorized_sfa(om_chk, E0_v, OMEGA_400, IP1_HE_AU, IP2_HE_AU, c11, domain="dyson_ordered", n_b=80, n_ret=520)
            m_112 = _direct_2d_nonfactorized_sfa(om_chk, E0_v, OMEGA_400, IP1_HE_AU, IP2_HE_AU, c11, domain="dyson_ordered", n_b=112, n_ret=520)
            m_ym_lo = _direct_2d_nonfactorized_sfa(om_chk, E0_v, OMEGA_400, IP1_HE_AU, IP2_HE_AU, c11, domain="dyson_ordered", n_b=80, n_ret=520, y_shift=-0.08)
            m_ym_hi = _direct_2d_nonfactorized_sfa(om_chk, E0_v, OMEGA_400, IP1_HE_AU, IP2_HE_AU, c11, domain="dyson_ordered", n_b=80, n_ret=520, y_shift=+0.08)
            g_err = float(np.max(np.abs(m_80 - m_112) / np.abs(m_112)))
            y_lo_err = float(np.median(np.abs(m_ym_lo - m_80) / np.abs(m_80)))
            y_hi_err = float(np.median(np.abs(m_ym_hi - m_80) / np.abs(m_80)))
            assert g_err < 1e-10, f"C2 Dyson grid convergence failed: {g_err}"
            assert max(y_lo_err, y_hi_err) < 5e-4, f"C2 Cauchy y_mid invariance failed: {y_lo_err}, {y_hi_err}"
            convergence_audit = {
                "I150_1p1_dyson_nb80_vs_nb112_max_rel_err": g_err,
                "I150_1p1_dyson_ymid_minus008_med_rel_err": y_lo_err,
                "I150_1p1_dyson_ymid_plus008_med_rel_err": y_hi_err,
            }

        # --- Part (b): Momentum-dependent V_ee & hydrogenic 1s vertices on (1+1) and (1+3) ---
        vertex_specs = [
            ("prefactor_3d", "prefactor_3d", 1.0),
            ("coulomb_vee_kb0p5", "coulomb_vee", 0.5),
            ("coulomb_vee_kb1p0", "coulomb_vee", 1.0),
            ("coulomb_vee_kb2p0", "coulomb_vee", 2.0),
            ("hydrogenic_1s_vee_kb1p0", "hydrogenic_1s_vee", 1.0),
        ]
        # Full sweep at I=1.50, plus baseline + coulomb_kb1p0 + hydrogenic_1s at I=0.90, 2.00
        specs_use = vertex_specs if itag == "I150" else [vertex_specs[0], vertex_specs[2], vertex_specs[4]]

        for fam in ("1+1", "1+3"):
            cf = solve_der_caustic(r1, r2, fam)
            om_cf = cf["omega_c_re_up"]
            om_g = np.linspace(om_cf - 2.2, om_cf + 2.2, 141)
            ev_g = om_g * Up_eV
            bnd = (om_g >= om_cf - 0.7) & (om_g <= om_cf + 0.7)
            base_feats = None

            for vlabel, vname, kb in specs_use:
                sp_ai_v = _compute_der_uniform_airy_with_vertex(
                    om_g, E0_v, OMEGA_400, IP1_HE_AU, IP2_HE_AU, fam, vertex_name=vname, kappa_b=kb,
                )
                M_dir_v = _direct_2d_nonfactorized_sfa(
                    om_g, E0_v, OMEGA_400, IP1_HE_AU, IP2_HE_AU, cf,
                    vertex_name=vname, kappa_b=kb, domain="square", n_b=72, n_ret=480,
                )
                M_ai_v = sp_ai_v["M_unif"]
                med_mag = float(np.median(np.abs(np.abs(M_ai_v[bnd]) - np.abs(M_dir_v[bnd])) / np.maximum(np.abs(M_dir_v[bnd]), 1e-30)))
                med_cplx = float(np.median(np.abs(M_ai_v[bnd] - M_dir_v[bnd]) / np.maximum(np.abs(M_dir_v[bnd]), 1e-30)))

                fa = _spectrum_features(ev_g, np.abs(M_ai_v) ** 2, om_cf * Up_eV, Up_eV, I0_HE_EV)
                fd = _spectrum_features(ev_g, np.abs(M_dir_v) ** 2, om_cf * Up_eV, Up_eV, I0_HE_EV)
                if base_feats is None:
                    base_feats = fd

                vertex_rows.append({
                    "intensity_tag": itag,
                    "intensity_1e15_Wcm2": I15,
                    "family": fam,
                    "vertex_label": vlabel,
                    "vertex_model": vname,
                    "kappa_b_au": kb,
                    "caustic_re_eV": om_cf * Up_eV,
                    "airy_vs_direct_med_mag_err": med_mag,
                    "airy_vs_direct_med_cplx_err": med_cplx,
                    "airy_features": fa,
                    "direct_features": fd,
                    "peak_shift_vs_const_eV": fd["peak_eV"] - base_feats["peak_eV"],
                    "half_max_shift_vs_const_eV": fd["half_max_eV"] - base_feats["half_max_eV"],
                    "knee_shift_vs_const_eV": fd["two_line_knee_eV"] - base_feats["two_line_knee_eV"],
                })

    print(
        f"  [C2] Done in {time.perf_counter()-t0:.1f}s | Dyson grid err={convergence_audit['I150_1p1_dyson_nb80_vs_nb112_max_rel_err']:.2e} "
        f"| Dyson I150 peak shift={dyson_rows[1]['dyson_minus_fac_peak_shift_eV']:+.3f} eV, "
        f"scaled med mag err={100*dyson_rows[1]['dyson_vs_airy_scaled_med_mag_err']:.2f}%",
        flush=True,
    )
    return {
        "dyson_ordered_1p1_audit": dyson_rows,
        "dyson_convergence_and_cauchy_invariance": convergence_audit,
        "momentum_vertex_nonfactorized_audit": vertex_rows,
    }


# ============================================================================
# C3 + TDSE-M2 + TDSE-M3: Gabor Time-Frequency Orbit Dissection & TDSE Audits
# ============================================================================
def _compute_gabor_spectrogram(
    t_au: np.ndarray,
    acc: np.ndarray,
    sigma_t_au: float,
    t_centers_T0: np.ndarray,
    ev_max: float = 360.0,
    ev_step: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Gabor time-frequency transform:
        G(t_0, Omega) = | int dt acc(t) exp(-(t - t_0)^2 / (2 sigma_t^2)) exp(i Omega t) |^2
    evaluated on a clean uniform energy grid [0, ev_max] via zero-padded rfft + linear interpolation.
    """
    t = np.asarray(t_au, dtype=np.float64)
    a = np.asarray(acc, dtype=np.float64) - float(np.mean(acc))
    dt = float(t[1] - t[0])
    n_fft = 1 << int(math.ceil(math.log2(max(len(t) * 4, 8192))))
    freqs_au = 2.0 * math.pi * np.fft.rfftfreq(n_fft, d=dt)
    ev_raw = freqs_au * EV_PER_AU
    ev_out = np.arange(0.0, ev_max + 0.5 * ev_step, ev_step, dtype=np.float64)

    G_mat = np.empty((len(t_centers_T0), len(ev_out)), dtype=np.float64)
    inv_2s2 = 0.5 / (sigma_t_au * sigma_t_au)
    for idx, t0_cyc in enumerate(t_centers_T0):
        t0 = float(t0_cyc) * T0_400
        w = np.exp(-((t - t0) ** 2) * inv_2s2)
        sp = np.abs(np.fft.rfft(a * w, n=n_fft) * dt) ** 2
        G_mat[idx] = np.interp(ev_out, ev_raw, sp)
    return ev_out, G_mat


def _compute_8cyc_return_curves(E0_au: float) -> Dict[str, Any]:
    """
    Exact 8-cycle sin^2 classical return curves AND exact complex 2e-SFA half-cycle caustic
    locations (t_{r,c}/T_0, Re Omega_c, rel_yield) for families (1+1, 1+2, 1+3) across m=5..10.
    """
    p8 = LaserPulse("sin2", E0=E0_au, omega=OMEGA_400, n_cycles=8.0, n_gl=96)
    out: Dict[str, Any] = {"E0_au": float(E0_au), "families": {}}
    for fam in ("1+1", "1+2", "1+3"):
        fp = solve_finite_pulse_2e_caustic(p8, IP1_HE_AU, IP2_HE_AU, family=fam)
        # Re-solve each m in [5..10] to record exact (t1, t2, tr, Re Omega_c, rel_yield)
        hc_list = []
        raw_cands = []
        for m in range(5, 11):
            try:
                c = solve_finite_pulse_2e_caustic(p8, IP1_HE_AU, IP2_HE_AU, family=fam, cycle_shift_half=m)
                if math.isfinite(c["im_phi_au"]) and c["im_phi_au"] > 0.0 and 0.0 < c["t1_au"].real < c["tr_au"].real < p8.Tp:
                    raw_cands.append(c)
            except Exception:
                continue
        min_im = min(c["im_phi_au"] for c in raw_cands)
        for c in raw_cands:
            d_im = c["im_phi_au"] - min_im
            ry = float(math.exp(-2.0 * d_im)) if d_im < 350.0 else 0.0
            hc_list.append({
                "half_cycle_m": int(c["cycle_shift_half"]),
                "t1_T0": float(c["t1_au"].real / T0_400),
                "t2_T0": float(c["t2_au"].real / T0_400),
                "tr_T0": float(c["tr_au"].real / T0_400),
                "omega_c_re_eV": float(c["omega_c_re_eV"]),
                "omega_c_im_eV": float(c["omega_c_im_eV"]),
                "im_phi_au": float(c["im_phi_au"]),
                "rel_yield": ry,
            })

        # Also trace classical (Ip=0 -> +I0_HE_EV) return curve (tr/T0, E_cl_eV) across active half-cycles m=6,7,8,9!
        # For each return time tr in [3.4 T0, 5.4 T0], find classical return births t1(tr), t2(tr) with z(tr)=0, v(tb)=0.
        t_curve_T0 = []
        E_cl_curve_eV = []
        # Fast direct shooting of 1e classical trajectories across pulse for return orders n=1,2,3
        # Then pair (t1_ord, t2_1) at common return time tr!
        n_b = 1200
        tb_grid = np.linspace(0.6 * T0_400, 6.2 * T0_400, n_b)
        # Integrate A(t) and int A(t) dt analytically on fine grid
        t_fine = np.linspace(0.0, 8.0 * T0_400, 4001)
        A_fine = np.real(p8.A(t_fine))
        dt_f = float(t_fine[1] - t_fine[0])
        X_fine = np.cumsum(A_fine) * dt_f
        X_fine -= X_fine[0]

        ret_orders: Dict[int, List[Tuple[float, float]]] = {1: [], 2: [], 3: []}
        for tb in tb_grid:
            ib = int(np.searchsorted(t_fine, tb))
            if ib >= len(t_fine) - 5:
                continue
            Ab = A_fine[ib]
            Xb = X_fine[ib]
            # Classical trajectory starting at z=0, v=0 has p = -Ab => z(t) = -Ab*(t - tb) + (X(t) - Xb)
            ts = t_fine[ib + 3:]
            zs = -Ab * (ts - tb) + (X_fine[ib + 3:] - Xb)
            # Zero crossings of zs
            sgn_chg = np.where(zs[:-1] * zs[1:] <= 0.0)[0]
            for ord_idx, sc in enumerate(sgn_chg[:3], start=1):
                z0, z1 = zs[sc], zs[sc + 1]
                frac = -z0 / (z1 - z0) if abs(z1 - z0) > 1e-15 else 0.0
                tr_hit = float(ts[sc] + frac * (ts[sc + 1] - ts[sc]))
                if 2.8 * T0_400 <= tr_hit <= 6.2 * T0_400:
                    Ar_hit = float(np.interp(tr_hit, t_fine, A_fine))
                    vr = -Ab + Ar_hit
                    ret_orders[ord_idx].append((tr_hit / T0_400, 0.5 * vr * vr * EV_PER_AU))

        ord1 = 1 if fam == "1+1" else (2 if fam == "1+2" else 3)
        # Bin upper envelope of E1(tr) + E2(tr) + I0_HE_EV on a 0.01 T0 grid
        tr_bins = np.linspace(3.0, 5.8, 281)
        def _bin_max(pairs):
            vals = np.full(len(tr_bins), np.nan)
            if not pairs:
                return vals
            arr = np.asarray(pairs)
            for k, tc in enumerate(tr_bins):
                m = np.abs(arr[:, 0] - tc) <= 0.012
                if np.any(m):
                    vals[k] = float(np.max(arr[m, 1]))
            return vals

        e1_env = _bin_max(ret_orders[ord1])
        e2_env = _bin_max(ret_orders[1])
        e_tot = e1_env + e2_env + I0_HE_EV
        valid = np.isfinite(e_tot)
        t_curve_T0 = tr_bins[valid].tolist()
        E_cl_curve_eV = e_tot[valid].tolist()

        out["families"][fam] = {
            "active_omega_c_re_eV": float(fp["omega_c_re_eV"]),
            "active_half_cycle_m": int(fp["cycle_shift_half"]),
            "half_cycles": hc_list,
            "classical_curve_tr_T0": t_curve_T0,
            "classical_curve_E_eV": E_cl_curve_eV,
        }
    return out


def _band_gabor_stats(
    t_T0: np.ndarray,
    ev: np.ndarray,
    G: np.ndarray,
    e_lo: float,
    e_hi: float,
    G_vee0: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Extract band-integrated temporal profile, peak burst timing, sub-cycle contrast, and full/vee0 ratio."""
    mb = (ev >= e_lo) & (ev <= e_hi)
    prof = np.mean(G[:, mb], axis=1)
    # Restrict timing search to active central pulse [2.5, 6.0] T0
    mt = (t_T0 >= 2.5) & (t_T0 <= 6.0)
    t_sub = t_T0[mt]
    p_sub = prof[mt]
    ipk = int(np.argmax(p_sub))
    t_pk = float(t_sub[ipk])
    p_pk = float(p_sub[ipk])

    # Local sub-cycle maxima (separated by >= 0.35 T0)
    peaks = []
    for i in range(1, len(p_sub) - 1):
        if p_sub[i] > p_sub[i - 1] and p_sub[i] >= p_sub[i + 1] and p_sub[i] >= 0.05 * p_pk:
            peaks.append((float(t_sub[i]), float(p_sub[i])))
    peaks.sort(key=lambda x: -x[1])
    top_peaks = []
    for tp, pp in peaks:
        if all(abs(tp - q[0]) > 0.30 for q in top_peaks):
            top_peaks.append((tp, pp))
        if len(top_peaks) >= 4:
            break

    # Sub-cycle phase-locking contrast: peak / minimum in [t_pk - 0.30, t_pk + 0.30]
    m_loc = (t_sub >= t_pk - 0.30) & (t_sub <= t_pk + 0.30)
    trough = float(np.min(p_sub[m_loc]))
    contrast = p_pk / max(trough, 1e-300)

    # Half-cycle integrated weights near m=7 (4.0..4.4 T0), m=8 (4.4..4.9 T0), m=9 (4.9..5.4 T0)
    w_m7 = float(np.max(prof[(t_T0 >= 3.95) & (t_T0 <= 4.40)]))
    w_m8 = float(np.max(prof[(t_T0 >= 4.45) & (t_T0 <= 4.90)]))
    w_m9 = float(np.max(prof[(t_T0 >= 4.95) & (t_T0 <= 5.40)]))

    out: Dict[str, Any] = {
        "band_eV": [float(e_lo), float(e_hi)],
        "t_peak_T0": t_pk,
        "peak_power": p_pk,
        "mean_central_power": float(np.mean(p_sub)),
        "subcycle_contrast_peak_over_trough": float(contrast),
        "m7_peak_power": w_m7,
        "m8_peak_power": w_m8,
        "m9_peak_power": w_m9,
        "m8_over_m7_ratio": float(w_m8 / max(w_m7, 1e-300)),
        "top_bursts_T0_power": [{"t_T0": tp, "power": pp, "rel_to_max": pp / max(p_pk, 1e-300)} for tp, pp in top_peaks],
    }
    if G_vee0 is not None:
        prof0 = np.mean(G_vee0[:, mb], axis=1)
        p0_pk = float(np.max(prof0[mt]))
        p0_mean = float(np.mean(prof0[mt]))
        out["vee0_peak_power"] = p0_pk
        out["full_over_vee0_peak_ratio"] = float(p_pk / max(p0_pk, 1e-300))
        out["full_over_vee0_mean_ratio"] = float(np.mean(p_sub) / max(p0_mean, 1e-300))
    return out


def _ensure_1d_traces(reuse_traces: bool) -> Dict[str, Tuple[Path, Dict[str, Any]]]:
    """Generate (or reuse) OOM-guarded 1D+1D TDSE raw time traces for C3 and TDSE-M3."""
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("1D_I090_sin2_N8", dict(Nx=801, dx=0.25, E0=0.160000, cycles=8.0, pulse="sin2", dt=0.05, imag_width=45.0, imag_vmax=5.0, sample_every=4)),
        ("1D_I150_sin2_N8", dict(Nx=961, dx=0.25, E0=0.206741, cycles=8.0, pulse="sin2", dt=0.04, imag_width=50.0, imag_vmax=5.0, sample_every=4)),
        ("1D_I200_sin2_N8", dict(Nx=961, dx=0.25, E0=0.238724, cycles=8.0, pulse="sin2", dt=0.04, imag_width=50.0, imag_vmax=5.0, sample_every=4)),
        ("1D_I090_trap_N16", dict(Nx=801, dx=0.25, E0=0.160000, cycles=16.0, ramp=1.0, pulse="trapezoid", dt=0.05, imag_width=45.0, imag_vmax=5.0, sample_every=4)),
    ]
    out: Dict[str, Tuple[Path, Dict[str, Any]]] = {}
    for key, kw in jobs:
        csv_p = TRACES_DIR / f"{key}.csv"
        meta_p = TRACES_DIR / f"{key}.meta.json"
        if reuse_traces and csv_p.exists() and meta_p.exists():
            print(f"  [C3 Trace] Reusing cached {csv_p.name}", flush=True)
            out[key] = (csv_p, json.loads(meta_p.read_text(encoding="utf-8")))
            continue
        _require_mem(f"TDSE_1D_{key}")
        print(f"  [C3 Trace] Running OOM-guarded bin/tdse2e_1d1d for {key} ...", flush=True)
        res = run_tdse2e_1d1d(
            Z=2.0, a2=0.50, b2=0.328, vee_scale=1.0, omega=OMEGA_400,
            imag_order=4, imag_steps=900, imag_dt=0.04, ent_every=0,
            trace_csv=csv_p, label=f"p4_c3_{key}", **kw,
        )
        meta_p.write_text(json.dumps(_sanitize_json(res), indent=2) + "\n", encoding="utf-8")
        print(
            f"    -> {key}: E0={res['imag_final_energy']:.5f}, norm={res['final_norm']:.4f}, "
            f"wall={res['oom_guard']['wall_time_sec']:.1f}s",
            flush=True,
        )
        out[key] = (csv_p, res)
    return out


def run_control_c3_and_tdse_m2_m3(reuse_traces: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    print("\n=== Running C3 (Gabor Dissection) + TDSE-M2 + TDSE-M3 ===", flush=True)
    _require_mem("C3")
    t0 = time.perf_counter()

    sigma_t = 1.0 / (3.0 * OMEGA_400)  # 2.926328452 a.u.
    t_grid_8cyc = np.linspace(1.0, 7.0, 241)  # 0.025 T0 step -> crisp sub-cycle timing

    # 1. Exact 8-cycle sin^2 classical + complex quantum-orbit return curves
    return_curves = {
        "I090": _compute_8cyc_return_curves(0.160000),
        "I150": _compute_8cyc_return_curves(0.206741),
        "I200": _compute_8cyc_return_curves(0.238724),
    }

    # 2. Archived 3D+3D TDSE traces + TDSE-M2 complete metadata & SER deficit audit
    spec_3d = [
        ("3D_52ch_I090_full", 0.90, 0.160000, BENCH_3D_DIR / "step3_3dhe_clean" / "he3d_52ch_I090_full.json", BENCH_3D_DIR / "step3_3dhe_clean" / "he3d_52ch_I090_full.csv"),
        ("3D_52ch_I090_vee0", 0.90, 0.160000, BENCH_3D_DIR / "step3_3dhe_clean" / "he3d_52ch_I090_vee0.json", BENCH_3D_DIR / "step3_3dhe_clean" / "he3d_52ch_I090_vee0.csv"),
        ("3D_88ch_I090_full", 0.90, 0.160000, BENCH_3D_DIR / "step3_3dhe_conv" / "he3d_88ch_I090_full.json", BENCH_3D_DIR / "step3_3dhe_conv" / "he3d_88ch_I090_full.csv"),
        ("3D_52ch_I090_dr128", 0.90, 0.160000, BENCH_3D_DIR / "step3_3dhe_conv" / "he3d_52ch_I090_dr128.json", BENCH_3D_DIR / "step3_3dhe_conv" / "he3d_52ch_I090_dr128.csv"),
        ("3D_52ch_I150_full", 1.50, 0.206741, BENCH_3D_DIR / "step3_3dhe_highI" / "he3d_52ch_I150_full.json", BENCH_3D_DIR / "step3_3dhe_highI" / "he3d_52ch_I150_full.csv"),
        ("3D_52ch_I150_vee0", 1.50, 0.206741, BENCH_3D_DIR / "step3_3dhe_highI" / "he3d_52ch_I150_vee0.json", BENCH_3D_DIR / "step3_3dhe_highI" / "he3d_52ch_I150_vee0.csv"),
        ("3D_88ch_I150_full", 1.50, 0.206741, BENCH_3D_DIR / "step3_3dhe_conv" / "he3d_88ch_I150_full.json", BENCH_3D_DIR / "step3_3dhe_conv" / "he3d_88ch_I150_full.csv"),
        ("3D_52ch_I200_full", 2.00, 0.238724, BENCH_3D_DIR / "step3_3dhe_I200" / "he3d_52ch_I200_full.json", BENCH_3D_DIR / "step3_3dhe_I200" / "he3d_52ch_I200_full.csv"),
        ("3D_52ch_I200_vee0", 2.00, 0.238724, BENCH_3D_DIR / "step3_3dhe_I200" / "he3d_52ch_I200_vee0.json", BENCH_3D_DIR / "step3_3dhe_I200" / "he3d_52ch_I200_vee0.csv"),
    ]
    ser_bench = json.loads((RESULTS_DIR / "ser_benchmark.json").read_text(encoding="utf-8"))
    sae_ser_map = {
        0.90: float(next(r["tdse_3d_sae_knee_eV"] for r in ser_bench["tdse_3d_sae_comparison"] if r["label"] == "3D_SAE_I090")),
        1.50: float(next(r["tdse_3d_sae_knee_eV"] for r in ser_bench["tdse_3d_sae_comparison"] if r["label"] == "3D_SAE_I150")),
        2.00: float(next(r["tdse_3d_sae_knee_eV"] for r in ser_bench["tdse_3d_sae_comparison"] if r["label"] == "3D_SAE_I200")),
    }

    gabor_3d_mats: Dict[str, np.ndarray] = {}
    ev_gabor: Optional[np.ndarray] = None
    tdse_m2_metadata: List[Dict[str, Any]] = []

    for lbl, I15, E0_v, jp, cp in spec_3d:
        meta = json.loads(jp.read_text(encoding="utf-8"))
        d = load_trace_csv(cp)
        acc_col = "acc_z" if "acc_z" in d else "a_z"
        ev_sp, sp = hhg_hann2_spectrum(d["t"], d[acc_col])
        cu = extract_unified_ser_der_cutoffs(ev_sp, sp, E0=E0_v, omega=OMEGA_400, floor_thr=3e-15)
        sae_ser = sae_ser_map[I15]
        tdse_m2_metadata.append({
            "label": lbl,
            "intensity_1e15_Wcm2": I15,
            "E0_au": E0_v,
            "lmax": int(meta.get("lmax", -1)),
            "Lmax": int(meta.get("Lmax", -1)),
            "Kmax": int(meta.get("Kmax", -1)),
            "n_chan": int(meta.get("n_chan", -1)),
            "Nr": int(meta.get("Nr", -1)),
            "dr_au": float(meta.get("dr", float("nan"))),
            "Rmax_au": float(meta.get("Nr", 0)) * float(meta.get("dr", 0.0)),
            "total_elements": int(meta.get("total_unknowns", -1)),
            "vee_scale": float(meta.get("vee_scale", float("nan"))),
            "imag_final_energy_au": float(meta.get("imag_final_energy", float("nan"))),
            "final_norm": float(meta.get("final_norm", float("nan"))),
            "ser_3d_2e_eV": cu["ser_eV"],
            "ser_3d_2e_unc_eV": cu["ser_unc_eV"],
            "ser_3d_sae_eV": sae_ser,
            "ser_deficit_vs_sae_eV": cu["ser_eV"] - sae_ser,
            "der_3d_2e_eV": cu["der_eV"] if "vee0" not in lbl else float("nan"),
            "der_3d_2e_unc_eV": cu["der_unc_eV"] if "vee0" not in lbl else float("nan"),
        })
        if lbl != "3D_52ch_I090_dr128":
            ev_gabor, G = _compute_gabor_spectrogram(d["t"], d[acc_col], sigma_t, t_grid_8cyc, ev_max=360.0, ev_step=1.0)
            gabor_3d_mats[lbl] = G

    # 3. Matched 1D+1D TDSE raw traces
    traces_1d = _ensure_1d_traces(reuse_traces=reuse_traces)
    gabor_1d_mats: Dict[str, np.ndarray] = {}
    tdse_1d_verif: Dict[str, Any] = {}
    for key, E0_v in (("1D_I090_sin2_N8", 0.160000), ("1D_I150_sin2_N8", 0.206741), ("1D_I200_sin2_N8", 0.238724)):
        cp, meta = traces_1d[key]
        d = load_trace_csv(cp)
        ev_sp, sp = hhg_hann2_spectrum(d["t"], d["acc"])
        cu = extract_unified_ser_der_cutoffs(ev_sp, sp, E0=E0_v, omega=OMEGA_400, floor_thr=1e-16)
        tdse_1d_verif[key] = {"final_norm": float(meta["final_norm"]), **cu}
        ev_gabor, G1 = _compute_gabor_spectrogram(d["t"], d["acc"], sigma_t, t_grid_8cyc, ev_max=360.0, ev_step=1.0)
        gabor_1d_mats[key] = G1

    # 4. Quantitative Gabor band-timing dissection across 3D & 1D
    assert ev_gabor is not None
    bands_by_I = {
        "I090": [
            ("ser_plateau", 50.0, 68.0),
            ("der_1p3_band", 145.0, 168.0),
            ("der_1p1_band", 172.0, 192.0),
        ],
        "I150": [
            ("ser_plateau", 75.0, 98.0),
            ("der_1p3_band", 200.0, 225.0),
            ("der_1p1_shoulder", 230.0, 255.0),
        ],
        "I200": [
            ("ser_plateau", 95.0, 120.0),
            ("der_1p3_band", 245.0, 265.0),
            ("der_1p1_band_285_318", 285.0, 318.0),
            ("der_high_295_315", 295.0, 315.0),
            ("der_tail_315_335", 315.0, 335.0),
        ],
    }
    gabor_band_dissection: Dict[str, Any] = {}
    for itag, ds_specs in (
        ("I090", [("3D_52ch", gabor_3d_mats["3D_52ch_I090_full"], gabor_3d_mats["3D_52ch_I090_vee0"]), ("3D_88ch", gabor_3d_mats["3D_88ch_I090_full"], gabor_3d_mats["3D_52ch_I090_vee0"]), ("1D_TDSE", gabor_1d_mats["1D_I090_sin2_N8"], None)]),
        ("I150", [("3D_52ch", gabor_3d_mats["3D_52ch_I150_full"], gabor_3d_mats["3D_52ch_I150_vee0"]), ("3D_88ch", gabor_3d_mats["3D_88ch_I150_full"], gabor_3d_mats["3D_52ch_I150_vee0"]), ("1D_TDSE", gabor_1d_mats["1D_I150_sin2_N8"], None)]),
        ("I200", [("3D_52ch", gabor_3d_mats["3D_52ch_I200_full"], gabor_3d_mats["3D_52ch_I200_vee0"]), ("1D_TDSE", gabor_1d_mats["1D_I200_sin2_N8"], None)]),
    ):
        gabor_band_dissection[itag] = {}
        for dlabel, Gmat, G0 in ds_specs:
            gabor_band_dissection[itag][dlabel] = {}
            for bname, elo, ehi in bands_by_I[itag]:
                gabor_band_dissection[itag][dlabel][bname] = _band_gabor_stats(t_grid_8cyc, ev_gabor, Gmat, elo, ehi, G_vee0=G0)

    # 5. TDSE-M3: N_c=16 trapezoidal early-cycle windowing + pulse_shape_tdse_spectra.npz floor audit
    cp_t16, meta_t16 = traces_1d["1D_I090_trap_N16"]
    d_t16 = load_trace_csv(cp_t16)
    t_t16, acc_t16 = d_t16["t"], d_t16["acc"]
    norm_t16 = d_t16["norm"] if "norm" in d_t16 else None

    trap16_windows: List[Dict[str, Any]] = []
    for c_lo, c_hi in ((0.0, 6.0), (0.0, 8.0), (0.0, 10.0), (0.0, 12.0), (0.0, 16.0), (2.0, 8.0), (8.0, 15.0)):
        m = (t_t16 >= c_lo * T0_400) & (t_t16 <= c_hi * T0_400)
        ev_w, sp_w = hhg_hann2_spectrum(t_t16[m], acc_t16[m])
        cu_w = extract_unified_ser_der_cutoffs(ev_w, sp_w, E0=0.160000, omega=OMEGA_400, floor_thr=1e-16)
        n_end = float(norm_t16[m][-1]) if norm_t16 is not None else float("nan")
        n_start = float(norm_t16[m][0]) if norm_t16 is not None else float("nan")
        trap16_windows.append({
            "window_cycles": [c_lo, c_hi],
            "norm_start": n_start,
            "norm_end": n_end,
            **cu_w,
        })

    # Gabor spectrogram on N_c=16 trapezoid to track cycle-by-cycle DER energy progression
    t_grid_16cyc = np.linspace(1.0, 15.0, 281)
    ev_g16, G_t16 = _compute_gabor_spectrogram(t_t16, acc_t16, sigma_t, t_grid_16cyc, ev_max=220.0, ev_step=1.0)
    # Cycle-by-cycle spectral centroid & power in [145, 175] eV vs [165, 185] eV
    trap16_cycle_evolution = []
    for cyc in range(2, 15):
        mc = (t_grid_16cyc >= cyc) & (t_grid_16cyc < cyc + 1.0)
        m145 = (ev_g16 >= 145.0) & (ev_g16 <= 165.0)
        m165 = (ev_g16 >= 165.0) & (ev_g16 <= 185.0)
        p_145 = float(np.mean(G_t16[np.ix_(mc, m145)]))
        p_165 = float(np.mean(G_t16[np.ix_(mc, m165)]))
        n_c = float(np.interp((cyc + 0.5) * T0_400, t_t16, norm_t16)) if norm_t16 is not None else float("nan")
        trap16_cycle_evolution.append({
            "cycle_index": cyc,
            "mid_norm": n_c,
            "mean_power_145_165_eV": p_145,
            "mean_power_165_185_eV": p_165,
            "high_over_mid_ratio": p_165 / max(p_145, 1e-300),
        })

    # Audit pulse_shape_tdse_spectra.npz floor behavior (I090_sin2/gaussian/trapezoid N=4,8,16)
    p_npz = np.load(RESULTS_DIR / "pulse_shape_tdse_spectra.npz")
    pulse_npz_audit = []
    for sh in ("sin2", "trapezoid", "gaussian"):
        for nc in (4, 8, 16):
            ktag = f"I090_{sh}_N{nc}"
            ev_p = p_npz[f"ev_{ktag}"]
            sp_p = p_npz[f"S_norm_{ktag}"]
            m140 = (ev_p >= 140.0) & (ev_p <= 160.0)
            m220 = (ev_p >= 220.0) & (ev_p <= 260.0)
            pulse_npz_audit.append({
                "key": ktag,
                "median_140_160_eV": float(np.median(sp_p[m140])),
                "max_140_160_eV": float(np.max(sp_p[m140])),
                "median_220_260_floor": float(np.median(sp_p[m220])),
                "snr_140_160_over_floor": float(np.median(sp_p[m140]) / max(float(np.median(sp_p[m220])), 1e-300)),
            })

    # 6. Save compact downsampled Gabor arrays + exact 8-cycle return curves to p4_gabor_data.npz
    npz_dict: Dict[str, Any] = {
        "sigma_t_au": np.array(sigma_t, dtype=np.float64),
        "t_grid_8cyc_T0": t_grid_8cyc.astype(np.float32),
        "ev_grid_eV": ev_gabor.astype(np.float32),
        "t_grid_16cyc_T0": t_grid_16cyc.astype(np.float32),
        "ev_grid_16cyc_eV": ev_g16.astype(np.float32),
        "log10_G_1D_I090_trap_N16": np.log10(np.maximum(G_t16, 1e-30)).astype(np.float32),
    }
    for k, Gmat in gabor_3d_mats.items():
        npz_dict[f"log10_G_{k}"] = np.log10(np.maximum(Gmat, 1e-30)).astype(np.float32)
    for k, Gmat in gabor_1d_mats.items():
        npz_dict[f"log10_G_{k}"] = np.log10(np.maximum(Gmat, 1e-30)).astype(np.float32)
    for itag, rc in return_curves.items():
        for fam, fd in rc["families"].items():
            ftag = fam.replace("+", "p")
            npz_dict[f"curve_{itag}_{ftag}_tr_T0"] = np.asarray(fd["classical_curve_tr_T0"], dtype=np.float32)
            npz_dict[f"curve_{itag}_{ftag}_E_eV"] = np.asarray(fd["classical_curve_E_eV"], dtype=np.float32)
            npz_dict[f"caustic_{itag}_{ftag}_tr_T0"] = np.asarray([h["tr_T0"] for h in fd["half_cycles"]], dtype=np.float32)
            npz_dict[f"caustic_{itag}_{ftag}_E_eV"] = np.asarray([h["omega_c_re_eV"] for h in fd["half_cycles"]], dtype=np.float32)
            npz_dict[f"caustic_{itag}_{ftag}_rel_yield"] = np.asarray([h["rel_yield"] for h in fd["half_cycles"]], dtype=np.float32)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GABOR_NPZ_OUT, **npz_dict)
    print(
        f"  [C3] Done in {time.perf_counter()-t0:.1f}s | Saved {GABOR_NPZ_OUT.name} "
        f"({GABOR_NPZ_OUT.stat().st_size / 1024.0:.1f} KiB) | "
        f"3D I200 52ch [285-318] t_peak={gabor_band_dissection['I200']['3D_52ch']['der_1p1_band_285_318']['t_peak_T0']:.3f} T0 "
        f"(full/vee0={gabor_band_dissection['I200']['3D_52ch']['der_1p1_band_285_318']['full_over_vee0_peak_ratio']:.1e})",
        flush=True,
    )

    c3_out = {
        "sigma_t_au": sigma_t,
        "gabor_npz_file": "results/zerg_audit/p4_gabor_data.npz",
        "return_curves_8cyc_sin2": return_curves,
        "tdse_1d_regenerated_verification": tdse_1d_verif,
        "gabor_band_dissection": gabor_band_dissection,
    }
    tdse_m2_out = {
        "archived_3d_benchmarks_metadata": tdse_m2_metadata,
        "ser_3d_sae_reference_eV": sae_ser_map,
    }
    tdse_m3_out = {
        "trap_N16_I090_early_vs_full_windows": trap16_windows,
        "trap_N16_I090_cycle_evolution": trap16_cycle_evolution,
        "pulse_shape_npz_floor_audit": pulse_npz_audit,
    }
    return c3_out, tdse_m2_out, tdse_m3_out


# ============================================================================
# C4: Negative alpha_I Verification & Keldysh Validity Audit (SM Table S2)
# ============================================================================
def _decompose_kin_integral_L_contour(a_birth: complex, a_ret: complex, n_gl: int = 96) -> Dict[str, float]:
    """
    Exact decomposition of Re[int_{a_birth}^{a_ret} 2 (k - sin alpha)^2 d alpha] along the
    exact L-shaped contour:
      Leg 1 (sub-barrier vertical):  a_birth -> Re(a_birth)       (d alpha = -i dy, purely imaginary)
      Leg 2 (real continuum):        Re(a_birth) -> Re(a_ret)     (d alpha = dx, purely real)
      Leg 3 (return vertical):       Re(a_ret) -> a_ret           (d alpha = +i dy, purely imaginary)
    On EVERY leg, splits Re[2 v^2 d alpha] into +(Re v)^2 vs -(Im v)^2 and cross-terms,
    verifying exact agreement with closed-form Re[K_CW(a_birth, a_ret)] to < 1e-12.
    """
    k = k_stationary_cw(a_birth, a_ret)
    gx, gw = np.polynomial.legendre.leggauss(n_gl)

    def _leg(z0: complex, z1: complex) -> Dict[str, float]:
        mid = 0.5 * (z0 + z1)
        half = 0.5 * (z1 - z0)
        zs = mid + half * gx
        dz = half * gw
        v = k - np.sin(zs)
        vr, vi = np.real(v), np.imag(v)
        # 2 * (vr^2 - vi^2 + 2i vr vi) * (dz_r + i dz_i)
        dzr, dzi = np.real(dz), np.imag(dz)
        pos_re_v2 = float(np.sum(2.0 * (vr * vr) * dzr))
        neg_im_v2 = float(np.sum(-2.0 * (vi * vi) * dzr))
        imag_dz_cross = float(np.sum(-4.0 * vr * vi * dzi))
        tot = float(np.real(np.sum(2.0 * (v * v) * dz)))
        return {
            "total_re": tot,
            "from_plus_Re_v2": pos_re_v2,
            "from_minus_Im_v2": neg_im_v2,
            "from_imag_dalpha_cross": imag_dz_cross,
        }

    z_b_re = complex(float(np.real(a_birth)), 0.0)
    z_r_re = complex(float(np.real(a_ret)), 0.0)
    leg1 = _leg(a_birth, z_b_re)
    leg2 = _leg(z_b_re, z_r_re)
    leg3 = _leg(z_r_re, a_ret)
    # Also straight-line contour for direct Re[v^2] decomposition
    leg_straight = _leg(a_birth, a_ret)

    k_exact = float(np.real(int_kin_cw_dimless(a_birth, a_ret, k=k)))
    L_sum = leg1["total_re"] + leg2["total_re"] + leg3["total_re"]
    err = abs(L_sum - k_exact)
    assert err < 1e-11, f"L-contour K_CW mismatch: {err}"

    return {
        "K_cw_re_exact": k_exact,
        "L_contour_sum": L_sum,
        "L_contour_abs_err": err,
        "sub_barrier_leg_re": leg1["total_re"],
        "real_continuum_leg_re": leg2["total_re"],
        "real_continuum_plus_Re_v2": leg2["from_plus_Re_v2"],
        "real_continuum_minus_Im_v2": leg2["from_minus_Im_v2"],
        "return_leg_re": leg3["total_re"],
        "straight_plus_Re_v2": leg_straight["from_plus_Re_v2"],
        "straight_minus_Im_v2": leg_straight["from_minus_Im_v2"],
        "straight_imag_dalpha_cross": leg_straight["from_imag_dalpha_cross"],
    }


def run_control_c4() -> Dict[str, Any]:
    print("\n=== Running C4: Negative alpha_I Verification & Keldysh Validity Audit ===", flush=True)
    _require_mem("C4")
    t0 = time.perf_counter()

    rows: List[Dict[str, Any]] = []
    max_fd4_rel_err = 0.0
    negative_rows: List[Dict[str, Any]] = []

    for sp_name, wl_nm, I_15 in TABLE_S2_ROWS:
        ip1_ev, ip2_ev = SPECIES_DB_EV[sp_name]
        i0_ev = ip1_ev + ip2_ev
        w_au = omega_au_from_wavelength_nm(wl_nm)
        I_wcm2 = I_15 * 1e15
        E0_au = math.sqrt(I_wcm2 / I_AU_WCM2)
        Up_au = (E0_au * E0_au) / (4.0 * w_au * w_au)
        Up_eV = Up_au * EV_PER_AU
        r1 = ip1_ev / Up_eV
        r2 = ip2_ev / Up_eV
        gamma1 = math.sqrt(0.5 * r1)
        gamma2 = math.sqrt(0.5 * r2)
        regime = "tunneling" if gamma1 < 1.0 else ("intermediate" if gamma1 <= 2.0 else "multiphoton")

        fam_out: Dict[str, Any] = {}
        for fam in ("1+2", "1+3", "1+1"):
            sol_c = solve_der_caustic(r1, r2, family=fam, tol=1e-14)
            om_probe_eV = i0_ev + 0.85 * (sol_c["omega_c_re_up"] * Up_eV - i0_ev)
            a_ana = compute_dipole_phase_alpha_I(
                I_wcm2=I_wcm2, omega_ev=om_probe_eV, omega_laser_au=w_au,
                Ip1_ev=ip1_ev, Ip2_ev=ip2_ev, family=fam, branch="short", fd_check=False,
            )
            a1, a2, ar = a_ana["alpha_1"], a_ana["alpha_2"], a_ana["alpha_r"]

            # 4-point centered finite difference of -d(Re Phi_2e)/dI at h = 1e-4 * I
            h_I = 1e-4 * I_wcm2
            phis = []
            for mult in (-2.0, -1.0, +1.0, +2.0):
                p_m = compute_dipole_phase_alpha_I(
                    I_wcm2=I_wcm2 + mult * h_I, omega_ev=om_probe_eV, omega_laser_au=w_au,
                    Ip1_ev=ip1_ev, Ip2_ev=ip2_ev, family=fam, branch="short", guess=(a1, a2, ar),
                )
                phis.append(float(np.real(p_m["Phi_au"])))
            dRePhi_dI = (-phis[3] + 8.0 * phis[2] - 8.0 * phis[1] + phis[0]) / (12.0 * h_I)
            alpha_fd4 = -dRePhi_dI * 1e13
            alpha_val = float(a_ana["alpha_I_1e13_cm2_per_W"])
            rel_err = abs(alpha_val - alpha_fd4) / max(abs(alpha_val), 1e-12)
            max_fd4_rel_err = max(max_fd4_rel_err, rel_err)
            assert rel_err < 1e-7, f"C4 FD4 mismatch on {sp_name} {wl_nm}nm {fam}: {rel_err}"

            # L-contour sub-barrier vs real continuum decomposition for e1 and e2
            d1 = _decompose_kin_integral_L_contour(a1, ar)
            d2 = _decompose_kin_integral_L_contour(a2, ar)
            pref = 1e13 / (4.0 * (w_au ** 3) * I_AU_WCM2)

            entry = {
                "om_probe_eV": om_probe_eV,
                "caustic_re_eV": sol_c["omega_c_re_up"] * Up_eV,
                "alpha_I_analytic_1e13": alpha_val,
                "alpha_I_fd4_1e13": alpha_fd4,
                "fd4_rel_err": rel_err,
                "alpha_from_sub_barrier_legs_1e13": pref * (d1["sub_barrier_leg_re"] + d2["sub_barrier_leg_re"]),
                "alpha_from_real_continuum_plus_Rev2_1e13": pref * (d1["real_continuum_plus_Re_v2"] + d2["real_continuum_plus_Re_v2"]),
                "alpha_from_real_continuum_minus_Imv2_1e13": pref * (d1["real_continuum_minus_Im_v2"] + d2["real_continuum_minus_Im_v2"]),
                "alpha_from_return_legs_1e13": pref * (d1["return_leg_re"] + d2["return_leg_re"]),
                "K1_decomp": d1,
                "K2_decomp": d2,
                "Im_alpha_1": float(a1.imag),
                "Im_alpha_2": float(a2.imag),
            }
            fam_out[fam] = entry
            if alpha_val < 0.0:
                negative_rows.append({
                    "species": sp_name, "wavelength_nm": wl_nm, "I_1e15": I_15, "family": fam,
                    "r1": r1, "r2": r2, "gamma1": gamma1, "gamma2": gamma2,
                    "alpha_I_analytic_1e13": alpha_val, "alpha_I_fd4_1e13": alpha_fd4,
                    "fd4_rel_err": rel_err,
                    "alpha_plus_Rev2_1e13": entry["alpha_from_real_continuum_plus_Rev2_1e13"],
                    "alpha_sub_barrier_1e13": entry["alpha_from_sub_barrier_legs_1e13"],
                    "alpha_minus_Imv2_continuum_1e13": entry["alpha_from_real_continuum_minus_Imv2_1e13"],
                    "alpha_return_leg_1e13": entry["alpha_from_return_legs_1e13"],
                })

        rows.append({
            "species": sp_name,
            "wavelength_nm": wl_nm,
            "intensity_1e15_Wcm2": I_15,
            "Up_eV": Up_eV,
            "r1": r1,
            "r2": r2,
            "keldysh_gamma1": gamma1,
            "keldysh_gamma2": gamma2,
            "keldysh_regime": regime,
            "families": fam_out,
        })

    neg_summary = ", ".join(
        f"{r['species']} {r['wavelength_nm']:.0f}nm {r['family']}: {r['alpha_I_analytic_1e13']:.4f}"
        for r in negative_rows
    )
    print(
        f"  [C4] Done in {time.perf_counter()-t0:.2f}s | 45/45 rows verified | max FD4 rel err = {max_fd4_rel_err:.2e} | "
        f"negative alpha_I rows = {len(negative_rows)} ({neg_summary})",
        flush=True,
    )
    return {
        "n_rows_verified": len(rows) * 3,
        "max_fd4_rel_err": max_fd4_rel_err,
        "negative_alpha_I_cases": negative_rows,
        "table_s2_full_audit": rows,
    }


# ============================================================================
# C5: Cross-Paper Elliptical 2e-SFA Reconciliation (Paper IV vs Paper II)
# ============================================================================
def _solve_elliptical_1e_caustic(
    r: float, eps: float, guess: Optional[Tuple[complex, complex]] = None, tol: float = 1e-13
) -> Dict[str, Any]:
    """Exact 2D elliptically polarized CW 1e-SFA complex fold caustic (constant peak intensity)."""
    eps_v = float(eps)
    s_e = 1.0 / math.sqrt(1.0 + eps_v * eps_v)
    se2 = eps_v * s_e

    if guess is None:
        base = solve_ser_caustic(r, return_order=1)
        ai, ar = base["alpha_i"], base["alpha_r"]
        if eps_v > 0.0:
            n_st = max(2, int(math.ceil(eps_v / 0.05)))
            for k in range(1, n_st + 1):
                sub = _solve_elliptical_1e_caustic(r, eps_v * k / n_st, guess=(ai, ar), tol=tol)
                ai, ar = sub["alpha_i"], sub["alpha_r"]
            return sub
    else:
        ai, ar = map(complex, guess)

    def _eval(z):
        a1, a2 = z[0], z[1]
        tau = a2 - a1
        c1, s1 = np.cos(a1), np.sin(a1)
        c2, s2 = np.cos(a2), np.sin(a2)
        kx = -s_e * (c2 - c1) / tau
        ky = -se2 * (s2 - s1) / tau
        ubx, uby = kx - s_e * s1, ky + se2 * c1
        urx, ury = kx - s_e * s2, ky + se2 * c2
        e1x, e1y = s_e * c1, se2 * s1
        e2x, e2y = s_e * c2, se2 * s2

        f1 = 2.0 * (ubx * ubx + uby * uby) + r
        om = 2.0 * (urx * urx + ury * ury) + r
        M = np.array(
            [
                [4.0 * (ubx * (ubx / tau - e1x) + uby * (uby / tau - e1y)), -4.0 * (ubx * urx + uby * ury) / tau],
                [-4.0 * (ubx * urx + uby * ury) / tau, 4.0 * (urx * (urx / tau + e2x) + ury * (ury / tau + e2y))],
            ],
            dtype=np.complex128,
        )
        scale_d = max(16.0 * math.sqrt(max(r, 1e-8) / 2.0), 1.0)
        F = np.array([f1, np.linalg.det(M) / scale_d], dtype=np.complex128)

        ix = (2.0 * kx * kx + s_e * s_e) * tau + 4.0 * kx * s_e * (c2 - c1) - 0.5 * s_e * s_e * (np.sin(2.0 * a2) - np.sin(2.0 * a1))
        iy = (2.0 * ky * ky + se2 * se2) * tau + 4.0 * ky * se2 * (s2 - s1) + 0.5 * se2 * se2 * (np.sin(2.0 * a2) - np.sin(2.0 * a1))
        S_tot = ix + iy + r * tau
        phi_re = float(np.real(om)) * a2 - S_tot
        return F, om, phi_re

    z = np.array([ai, ar], dtype=np.complex128)
    h = 1e-6
    for _ in range(80):
        F, om, phi_re = _eval(z)
        if float(np.max(np.abs(F))) < tol:
            break
        J = np.zeros((2, 2), dtype=np.complex128)
        for j in range(2):
            dz = np.zeros(2, dtype=np.complex128)
            dz[j] = h
            J[:, j] = (_eval(z + dz)[0] - _eval(z - dz)[0]) / (2.0 * h)
        step = np.linalg.solve(J, F)
        sn = float(np.max(np.abs(step)))
        z -= (1.0 if sn <= 0.3 else 0.3 / sn) * step

    F, om, phi_re = _eval(z)
    assert float(np.max(np.abs(F))) < 1e-9, f"1e elliptical caustic failed at eps={eps_v}: |F|={np.abs(F)}"
    return {
        "eps": eps_v,
        "alpha_i": complex(z[0]),
        "alpha_r": complex(z[1]),
        "omega_c_re_up": float(np.real(om)),
        "im_phi_c_dimless": float(np.imag(phi_re)),
    }


def _analytic_beta_1e(r: float) -> float:
    c0 = solve_ser_caustic(r, return_order=1)
    aj, ar = c0["alpha_i"], c0["alpha_r"]
    tau = ar - aj
    kx = -(np.cos(ar) - np.cos(aj)) / tau
    ky = -(np.sin(ar) - np.sin(aj)) / tau
    ub, ur = kx - np.sin(aj), kx - np.sin(ar)
    wb, wr = ky + np.cos(aj), ky + np.cos(ar)
    beta = 2.0 * (wr * wr - ur * ur) + (ur / (tau * np.cos(aj) - ub)) * (2.0 * wb * wb + r)
    return float(np.real(beta))


def _fit_alpha_multipoint(eps_vals: Sequence[float], d_im_phys_vals: Sequence[float]) -> float:
    """Exact Paper II fit_alpha_multipoint: -ln(Y/Y0) = 2*d_im_phys = alpha * eps^2 => least-squares slope."""
    e2 = np.asarray(eps_vals, dtype=np.float64) ** 2
    y = 2.0 * np.asarray(d_im_phys_vals, dtype=np.float64)
    return float(np.sum(e2 * y) / np.sum(e2 * e2))


def run_control_c5() -> Dict[str, Any]:
    print("\n=== Running C5: Cross-Paper Elliptical 2e-SFA Reconciliation (P4 vs P2) ===", flush=True)
    _require_mem("C5")
    t0 = time.perf_counter()

    p4_ellip = json.loads((RESULTS_DIR / "ellipticity_caustics_sm.json").read_text(encoding="utf-8"))
    p2_diag = json.loads(P2_DIAG_JSON.read_text(encoding="utf-8"))
    p2_pd = p2_diag["pillar_d_quantum_elliptical_sfa_and_sc_sensitivity"]

    eps_all = [0.0, 0.005, 0.01, 0.02, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25, 0.30]
    eps_p4_set = {0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25}
    eps_p2_fit = {0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30}

    cases = [
        ("P4_I090_E0_0p160000", 0.160000, OMEGA_400),
        ("P2_I090_E0_0p160141", 0.160141, 0.1139083788875),
        ("P4_I150_E0_0p206741", 0.206741, OMEGA_400),
        ("P4_I200_E0_0p238724", 0.238724, OMEGA_400),
    ]

    reconciliation: Dict[str, Any] = {}
    for clbl, E0_v, w_v in cases:
        Up_au = (E0_v * E0_v) / (4.0 * w_v * w_v)
        Up_eV = Up_au * EV_PER_AU
        scale = Up_au / w_v
        r1, r2 = IP1_HE_EV / Up_eV, IP2_HE_EV / Up_eV

        # 1e SER scan
        ser_rows = []
        g1e = None
        for ev in eps_all:
            s = _solve_elliptical_1e_caustic(r1, ev, guess=g1e)
            g1e = (s["alpha_i"], s["alpha_r"])
            ser_rows.append(s)
        im0_ser = ser_rows[0]["im_phi_c_dimless"]
        ser_dim = {r["eps"]: scale * (r["im_phi_c_dimless"] - im0_ser) for r in ser_rows}
        alpha_ser_0005 = 2.0 * ser_dim[0.005] / (0.005 ** 2)
        alpha_ser_001 = 2.0 * ser_dim[0.01] / (0.01 ** 2)
        alpha_ser_fit025 = _fit_alpha_multipoint([e for e in eps_all if e in eps_p4_set], [ser_dim[e] for e in eps_all if e in eps_p4_set])
        alpha_ser_fit030 = _fit_alpha_multipoint([e for e in eps_all if e in eps_p2_fit], [ser_dim[e] for e in eps_all if e in eps_p2_fit])
        beta_ser = _analytic_beta_1e(r1)

        ser_block = {
            "caustic_eps0_eV": ser_rows[0]["omega_c_re_up"] * Up_eV,
            "beta_eps_analytic_up": beta_ser,
            "shift_at_eps025_eV": (next(r for r in ser_rows if r["eps"] == 0.25)["omega_c_re_up"] - ser_rows[0]["omega_c_re_up"]) * Up_eV,
            "alpha_curv_eps0005": alpha_ser_0005,
            "alpha_curv_eps001": alpha_ser_001,
            "alpha_fit_0_0p25": alpha_ser_fit025,
            "alpha_fit_0_0p30": alpha_ser_fit030,
            "eps_half_curv_eps001": math.sqrt(math.log(2.0) / alpha_ser_001),
            "eps_half_fit_0_0p25": math.sqrt(math.log(2.0) / alpha_ser_fit025),
            "eps_half_fit_0_0p30": math.sqrt(math.log(2.0) / alpha_ser_fit030),
        }

        fam_blocks: Dict[str, Any] = {}
        for fam in ("1+1", "1+2", "1+3"):
            rows2 = []
            g2 = None
            for ev in eps_all:
                s2 = solve_elliptical_2e_caustic(r1, r2, ev, family=fam, guess=g2)
                g2 = (s2["alpha_1"], s2["alpha_2"], s2["alpha_r"])
                rows2.append(s2)
            im0_2 = rows2[0]["im_phi_c_dimless"]
            d2_map = {r["eps"]: scale * (r["im_phi_c_dimless"] - im0_2) for r in rows2}
            a_0005 = 2.0 * d2_map[0.005] / (0.005 ** 2)
            a_001 = 2.0 * d2_map[0.01] / (0.01 ** 2)
            a_fit025 = _fit_alpha_multipoint([e for e in eps_all if e in eps_p4_set], [d2_map[e] for e in eps_all if e in eps_p4_set])
            a_fit030 = _fit_alpha_multipoint([e for e in eps_all if e in eps_p2_fit], [d2_map[e] for e in eps_all if e in eps_p2_fit])
            beta_2 = float(np.real(analytic_ellipticity_beta(r1, r2, family=fam)))
            fam_blocks[fam] = {
                "caustic_eps0_eV": rows2[0]["omega_c_re_up"] * Up_eV,
                "beta_eps_analytic_up": beta_2,
                "shift_at_eps025_eV": (next(r for r in rows2 if r["eps"] == 0.25)["omega_c_re_up"] - rows2[0]["omega_c_re_up"]) * Up_eV,
                "shift_at_eps030_eV": (next(r for r in rows2 if r["eps"] == 0.30)["omega_c_re_up"] - rows2[0]["omega_c_re_up"]) * Up_eV,
                "alpha_curv_eps0005": a_0005,
                "alpha_curv_eps001": a_001,
                "alpha_fit_0_0p25": a_fit025,
                "alpha_fit_0_0p30": a_fit030,
                "eps_half_curv_eps001": math.sqrt(math.log(2.0) / a_001),
                "eps_half_fit_0_0p25": math.sqrt(math.log(2.0) / a_fit025),
                "eps_half_fit_0_0p30": math.sqrt(math.log(2.0) / a_fit030),
                "ratio_alpha_DER_over_SER_curv001": a_001 / alpha_ser_001,
                "ratio_alpha_DER_over_SER_fit025": a_fit025 / alpha_ser_fit025,
                "ratio_alpha_DER_over_SER_fit030": a_fit030 / alpha_ser_fit030,
            }

        reconciliation[clbl] = {
            "E0_au": E0_v,
            "omega_au": w_v,
            "I_Wcm2": (E0_v ** 2) * I_AU_WCM2,
            "Up_eV": Up_eV,
            "r1": r1,
            "r2": r2,
            "ser_1e": ser_block,
            "der_2e": fam_blocks,
        }

    # Exact digit-by-digit verification against Paper IV Table S7 & Paper II Table S6
    p4_i090_ref = next(s for s in p4_ellip["he_400nm_scans"] if s["case"] == "He_400nm_I090")["families"]
    p4_diffs = {
        fam: abs(reconciliation["P4_I090_E0_0p160000"]["der_2e"][fam]["alpha_curv_eps001"] - p4_i090_ref[fam]["alpha_DER_caustic_quad"])
        for fam in ("1+1", "1+2", "1+3")
    }
    p2_diffs = {
        "SER_1e": abs(reconciliation["P2_I090_E0_0p160141"]["ser_1e"]["alpha_fit_0_0p30"] - p2_pd["quantum_1e_sfa_elliptical"]["caustic_tracking_alpha_fit030"]),
        **{
            fam: abs(reconciliation["P2_I090_E0_0p160141"]["der_2e"][fam]["alpha_fit_0_0p30"] - p2_pd["quantum_2e_sfa_elliptical"][fam]["caustic_tracking_alpha_fit030"])
            for fam in ("1+1", "1+2", "1+3")
        },
    }
    assert max(p4_diffs.values()) < 1e-9, f"P4 ellipticity mismatch: {p4_diffs}"
    assert max(p2_diffs.values()) < 1e-6, f"P2 ellipticity mismatch: {p2_diffs}"

    # Explicit decomposition of the P2 vs P4 alpha gap into (a) E0=0.160141 vs 0.160000 and (b) fit [0,0.30] vs eps->0 curvature
    gap_decomp = {}
    for fam in ("1+1", "1+2", "1+3"):
        a_p4 = reconciliation["P4_I090_E0_0p160000"]["der_2e"][fam]["alpha_curv_eps001"]
        a_p4_e2 = reconciliation["P2_I090_E0_0p160141"]["der_2e"][fam]["alpha_curv_eps001"]
        a_p2 = reconciliation["P2_I090_E0_0p160141"]["der_2e"][fam]["alpha_fit_0_0p30"]
        gap_decomp[fam] = {
            "P4_E0_0p160000_curv001": a_p4,
            "P2_E0_0p160141_curv001": a_p4_e2,
            "P2_E0_0p160141_fit030": a_p2,
            "delta_from_E0_only": a_p4_e2 - a_p4,
            "delta_from_fit030_window_quartic": a_p2 - a_p4_e2,
            "total_P2_minus_P4": a_p2 - a_p4,
        }

    print(
        f"  [C5] Done in {time.perf_counter()-t0:.2f}s | max diff vs P4={max(p4_diffs.values()):.2e}, "
        f"max diff vs P2={max(p2_diffs.values()):.2e}",
        flush=True,
    )
    return {
        "reconciliation_cases": reconciliation,
        "exact_diff_vs_paper4_json": p4_diffs,
        "exact_diff_vs_paper2_json": p2_diffs,
        "p2_minus_p4_alpha_gap_decomposition": gap_decomp,
    }


# ============================================================================
# Coordinator #57 Additions: SFA-m1 (Higher Families) & SFA-m2 (Fig 2d sigma_t)
# ============================================================================
def run_sfa_m1_m2() -> Dict[str, Any]:
    print("\n=== Running SFA-m1 (Higher Classical Families) & SFA-m2 (Fig 2d sigma_t) ===", flush=True)
    t0 = time.perf_counter()

    # SFA-m1: Exact CW classical cutoffs for (1+1), (1+2), (1+3), (1+4), (1+5), (2+2), (3+3)
    # Seed each (n1+n2) from 1e classical return orders shifted to common return phase ~4.45 rad
    def _solve_1e_cl(n_ord: int) -> Tuple[float, float, float]:
        # Shoot 1e classical CW orbit for return order n_ord: find birth a_i in (0, pi/2) maximizing 2*(sin a_r - sin a_i)^2
        a_grid = np.linspace(0.01, 1.45, 3000)
        best = (-1.0, 0.0, 0.0)
        for ai in a_grid:
            # Find n_ord-th zero of f(ar) = cos(ar) - cos(ai) + (ar - ai)*sin(ai) for ar > ai
            ar_g = np.linspace(ai + 0.5, ai + (n_ord + 1.5) * math.pi, 1200)
            fv = np.cos(ar_g) - math.cos(ai) + (ar_g - ai) * math.sin(ai)
            sc = np.where(fv[:-1] * fv[1:] <= 0.0)[0]
            if len(sc) >= n_ord:
                idx = int(sc[n_ord - 1])
                ar = float(ar_g[idx] - fv[idx] * (ar_g[idx + 1] - ar_g[idx]) / (fv[idx + 1] - fv[idx]))
                kap = 2.0 * (math.sin(ar) - math.sin(ai)) ** 2
                if kap > best[0]:
                    best = (kap, float(ai), ar)
        return best

    cl_1e = {n: _solve_1e_cl(n) for n in (1, 2, 3, 4, 5)}
    higher_families: List[Dict[str, Any]] = []
    for label, n1, n2 in (
        ("1+1", 1, 1), ("1+2", 2, 1), ("1+3", 3, 1),
        ("1+4", 4, 1), ("1+5", 5, 1), ("2+2", 2, 2), ("3+3", 3, 3),
    ):
        _, ai1, ar1 = cl_1e[n1]
        _, ai2, ar2 = cl_1e[n2]
        # Shift electron 1 by -(n1 - 1)*pi and electron 2 by -(n2 - 1)*pi so both return near ar ~ 4.4 rad
        a1_seed = ai1 - (n1 - 1) * math.pi
        a2_seed = ai2 - (n2 - 1) * math.pi
        ar_seed = 0.5 * ((ar1 - (n1 - 1) * math.pi) + (ar2 - (n2 - 1) * math.pi))
        s1 = -1.0 if math.cos(a1_seed) >= 0.0 else 1.0
        s2 = -1.0 if math.cos(a2_seed) >= 0.0 else 1.0
        a1, a2, ar = _newton_2e_cw_fold(complex(a1_seed), complex(a2_seed), complex(ar_seed), 0.0, 0.0, s1, s2, tol=1e-14)
        a1r, a2r, arr = float(a1.real), float(a2.real), float(ar.real)
        u1r = math.sin(a1r) - math.sin(arr)
        u2r = math.sin(a2r) - math.sin(arr)
        kap = 2.0 * (u1r * u1r + u2r * u2r)
        F1_0 = 1.0 + u1r / ((arr - a1r) * math.cos(a1r))
        F2_0 = 1.0 + u2r / ((arr - a2r) * math.cos(a2r))
        higher_families.append({
            "family": label,
            "return_orders": [n1, n2],
            "alpha_1_rad": a1r,
            "alpha_2_rad": a2r,
            "alpha_r_rad": arr,
            "kappa_up": kap,
            "sum_decoupled_1e_kappa_up": cl_1e[n1][0] + cl_1e[n2][0],
            "desync_deficit_up": (cl_1e[n1][0] + cl_1e[n2][0]) - kap,
            "F1_zero_analytic": F1_0,
            "F2_zero_analytic": F2_0,
        })

    # SFA-m2: Exact Fig. 2(d) sigma_t sweep (He 400nm I=1.50, 1+1 and 1+3)
    # Report BOTH the exact Campaign B plot window [Re(Omega_c)-2.0 Up, Re(Omega_c)+1.5 Up]
    # (explaining 28.06x, 276.58x, and 233.47 -> 200.35 -> 203.84 eV) AND the unclipped wide window!
    E0_15 = 0.206741
    Up_15_eV = ((E0_15 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    r1_15, r2_15 = IP1_HE_EV / Up_15_eV, IP2_HE_EV / Up_15_eV
    sigma_list_wide = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0]
    sigma_list_campb = [0.0, 0.5, 1.5, 4.0, 10.0]
    sigma_sweep_wide: Dict[str, List[Dict[str, Any]]] = {}
    sigma_sweep_campb: Dict[str, List[Dict[str, Any]]] = {}
    for fam in ("1+1", "1+3"):
        c_f = solve_der_caustic(r1_15, r2_15, fam)
        # 1. Exact Campaign B window reproduction
        om_g_cb = np.linspace(c_f["omega_c_re_up"] - 2.0, c_f["omega_c_re_up"] + 1.5, 91)
        rows_cb = []
        s0_cb = None
        for sig in sigma_list_campb:
            cv = compute_four_branch_uniform_convolution(
                om_g_cb, E0_15, OMEGA_400, IP1_HE_AU, IP2_HE_AU, sigma_t_au=sig, family=fam, n_conv=240,
            )
            ev, S = cv["omega_eV"], cv["S_conv"]
            ipk = int(np.argmax(S))
            s_max = float(S[ipk])
            if s0_cb is None:
                s0_cb = s_max
            rows_cb.append({
                "sigma_t_au": sig,
                "window_eV": [float(ev[0]), float(ev[-1])],
                "peak_eV": float(ev[ipk]),
                "pinned_at_left_edge": bool(ipk == 0),
                "max_S_unnorm": s_max,
                "suppression_factor_vs_sig0": float(s0_cb / max(s_max, 1e-300)),
            })
        sigma_sweep_campb[fam] = rows_cb

        # 2. Unclipped wide window capturing the full lower 2*Omega_peak^(1) fold
        om_lo = (155.0 if fam == "1+3" else 180.0) / Up_15_eV
        om_hi = (c_f["omega_c_re_up"] * Up_15_eV + 25.0) / Up_15_eV
        om_g = np.linspace(om_lo, om_hi, 241)
        rows_s = []
        s0_max = None
        for sig in sigma_list_wide:
            cv = compute_four_branch_uniform_convolution(
                om_g, E0_15, OMEGA_400, IP1_HE_AU, IP2_HE_AU, sigma_t_au=sig, family=fam, n_conv=480,
            )
            ev = cv["omega_eV"]
            S = cv["S_conv"]
            ipk = int(np.argmax(S))
            s_max = float(S[ipk])
            if s0_max is None:
                s0_max = s_max
            rows_s.append({
                "sigma_t_au": sig,
                "window_eV": [float(ev[0]), float(ev[-1])],
                "peak_eV": float(ev[ipk]),
                "max_S_unnorm": s_max,
                "suppression_factor_vs_sig0": float(s0_max / max(s_max, 1e-300)),
            })
        sigma_sweep_wide[fam] = rows_s

    c1_ser = solve_ser_caustic(r1_15, return_order=1)
    c3_ser = solve_ser_caustic(r1_15, return_order=3)
    print(
        f"  [SFA-m1/m2] Done in {time.perf_counter()-t0:.2f}s | "
        f"kappa: 1+4={higher_families[3]['kappa_up']:.4f}, 1+5={higher_families[4]['kappa_up']:.4f}, 3+3={higher_families[6]['kappa_up']:.4f} | "
        f"sig=10 suppression (CampB window): 1+1={sigma_sweep_campb['1+1'][-1]['suppression_factor_vs_sig0']:.2f}x, "
        f"1+3={sigma_sweep_campb['1+3'][-1]['suppression_factor_vs_sig0']:.2f}x | "
        f"(unclipped): 1+1={sigma_sweep_wide['1+1'][9]['suppression_factor_vs_sig0']:.2f}x, "
        f"1+3={sigma_sweep_wide['1+3'][9]['suppression_factor_vs_sig0']:.2f}x",
        flush=True,
    )
    return {
        "sfa_m1_higher_classical_families": higher_families,
        "sfa_m2_fig2d_sigma_t_sweep": {
            "two_times_ser_1e_caustic_n1_eV": 2.0 * c1_ser["omega_c_re_up"] * Up_15_eV,
            "two_times_ser_1e_caustic_n3_eV": 2.0 * c3_ser["omega_c_re_up"] * Up_15_eV,
            "campaign_b_window_reproduction": sigma_sweep_campb,
            "unclipped_wide_window_sweeps": sigma_sweep_wide,
        },
    }


# ============================================================================
# Tidy Summary CSV Export
# ============================================================================
def _write_summary_csv(payload: Dict[str, Any]) -> None:
    rows: List[Dict[str, Any]] = []

    if "C1_eikonal_and_coupled_trajectories" in payload:
        c1 = payload["C1_eikonal_and_coupled_trajectories"]
        for r in c1["leibniz_endpoint_decomposition"]["intensity_sweep_lam1"]:
            rows.append({
                "control": "C1_leibniz",
                "case": f"{r['intensity_tag']}_{r['family']}_lam1",
                "metric": "Vee_endpoint_vs_total_eV",
                "val_primary": r["vee_decomp"]["V_ee_endpoint_tr_eV"],
                "val_secondary": r["vee_decomp"]["leibniz_total_eV"],
                "val_ref": r["vee_decomp"]["interior_dtr_impulse_eV"],
                "err_or_diff": r["vee_decomp"]["abs_err_vs_fd_eV"],
                "note": f"E_rel={r['volkov_rel_kinetic_E_eV']:.2f} eV",
            })
        for r in c1["coupled_2e_trajectories"]["lambda_ee_sweep_I150"]:
            rows.append({
                "control": "C1_coupled_lam",
                "case": f"I150_lam{r['lambda_ee']:.2f}_{r['family']}",
                "metric": "E_H_1D_full_vs_3D_full_eV",
                "val_primary": r["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"],
                "val_secondary": r["coupled_3d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"],
                "val_ref": r["tdse_1d_der_eV"],
                "err_or_diff": r["coupled_1d_Z0_Vee"]["tight_z_le_2p5"]["E_H_eV"],
                "note": f"volkov_8c={r['volkov_8cyc_eV']:.2f}, eik_8c={r['eikonal_shifted_8cyc_eV']:.2f}",
            })
        for r in c1["coupled_2e_trajectories"]["intensity_sweep_lam1"]:
            rows.append({
                "control": "C1_coupled_I",
                "case": f"{r['intensity_tag']}_{r['family']}_8cyc",
                "metric": "E_H_1D_Z0_vs_3D_full_eV",
                "val_primary": r["sin2_8cyc_1d_Z0_Vee"]["tight_z_le_2p5"]["E_H_eV"],
                "val_secondary": r["sin2_8cyc_3d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"],
                "val_ref": r["tdse_3d_der_eV"],
                "err_or_diff": r["tdse_1d_der_eV"],
                "note": f"volkov_8c={r['volkov_8cyc_sin2_eV']:.2f}",
            })

    if "C2_nonfactorized_dyson_and_vertices" in payload:
        c2 = payload["C2_nonfactorized_dyson_and_vertices"]
        for r in c2["dyson_ordered_1p1_audit"]:
            rows.append({
                "control": "C2_dyson_1p1",
                "case": r["intensity_tag"],
                "metric": "dyson_peak_and_stokes_ratio",
                "val_primary": r["features_dyson_ordered"]["peak_eV"],
                "val_secondary": r["dyson_stokes_amp_ratio_Mord_over_Mfac"],
                "val_ref": r["features_factorized"]["peak_eV"],
                "err_or_diff": r["dyson_vs_airy_scaled_med_mag_err"],
                "note": f"knee_shift={r['dyson_minus_fac_knee_shift_eV']:+.3f} eV",
            })
        for r in c2["momentum_vertex_nonfactorized_audit"]:
            rows.append({
                "control": "C2_vertex",
                "case": f"{r['intensity_tag']}_{r['family']}_{r['vertex_label']}",
                "metric": "airy_vs_direct_med_mag_err",
                "val_primary": r["airy_vs_direct_med_mag_err"],
                "val_secondary": r["direct_features"]["two_line_knee_eV"],
                "val_ref": r["caustic_re_eV"],
                "err_or_diff": r["knee_shift_vs_const_eV"],
                "note": f"peak_shift={r['peak_shift_vs_const_eV']:+.3f} eV",
            })

    if "C3_gabor_orbit_dissection" in payload:
        gd = payload["C3_gabor_orbit_dissection"]["gabor_band_dissection"]
        for itag, dmap in gd.items():
            for dlabel, bmap in dmap.items():
                for bname, stats in bmap.items():
                    rows.append({
                        "control": "C3_gabor",
                        "case": f"{itag}_{dlabel}_{bname}",
                        "metric": "t_peak_T0_and_contrast",
                        "val_primary": stats["t_peak_T0"],
                        "val_secondary": stats["subcycle_contrast_peak_over_trough"],
                        "val_ref": stats.get("full_over_vee0_peak_ratio", float("nan")),
                        "err_or_diff": stats["m8_over_m7_ratio"],
                        "note": f"band={stats['band_eV']}",
                    })

    if "C4_negative_alphaI_and_keldysh" in payload:
        for r in payload["C4_negative_alphaI_and_keldysh"]["table_s2_full_audit"]:
            for fam, fd in r["families"].items():
                rows.append({
                    "control": "C4_alphaI",
                    "case": f"{r['species']}_{int(r['wavelength_nm'])}nm_{fam}",
                    "metric": "alpha_I_1e13_and_gamma1",
                    "val_primary": fd["alpha_I_analytic_1e13"],
                    "val_secondary": r["keldysh_gamma1"],
                    "val_ref": fd["alpha_I_fd4_1e13"],
                    "err_or_diff": fd["fd4_rel_err"],
                    "note": f"regime={r['keldysh_regime']}, gamma2={r['keldysh_gamma2']:.2f}",
                })

    if "C5_cross_paper_ellipticity" in payload:
        rc = payload["C5_cross_paper_ellipticity"]["reconciliation_cases"]
        for clbl, cd in rc.items():
            rows.append({
                "control": "C5_ellip",
                "case": f"{clbl}_SER_1e",
                "metric": "alpha_curv001_vs_fit030",
                "val_primary": cd["ser_1e"]["alpha_curv_eps001"],
                "val_secondary": cd["ser_1e"]["alpha_fit_0_0p30"],
                "val_ref": cd["ser_1e"]["beta_eps_analytic_up"],
                "err_or_diff": cd["ser_1e"]["eps_half_fit_0_0p30"],
                "note": f"E0={cd['E0_au']:.6f}",
            })
            for fam, fd in cd["der_2e"].items():
                rows.append({
                    "control": "C5_ellip",
                    "case": f"{clbl}_{fam}",
                    "metric": "alpha_curv001_vs_fit030",
                    "val_primary": fd["alpha_curv_eps001"],
                    "val_secondary": fd["alpha_fit_0_0p30"],
                    "val_ref": fd["ratio_alpha_DER_over_SER_fit030"],
                    "err_or_diff": fd["beta_eps_analytic_up"],
                    "note": f"eps_half_fit030={fd['eps_half_fit_0_0p30']:.5f}",
                })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["control", "case", "metric", "val_primary", "val_secondary", "val_ref", "err_or_diff", "note"]
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> int:
    parser = argparse.ArgumentParser(description="Project 4 C1-C5 deep referee physics controls.")
    parser.add_argument(
        "--reuse-traces",
        action="store_true",
        help="Reuse cached OOM-guarded 1D+1D TDSE raw traces in results/zerg_audit/traces/ if present.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated subset of controls to run: c1,c2,c3,c4,c5,sfa (default: all).",
    )
    args = parser.parse_args()

    apply_thread_env_in_process()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    wanted = {"c1", "c2", "c3", "c4", "c5", "sfa"} if args.only == "all" else {s.strip().lower() for s in args.only.split(",")}

    est = estimate_array_bytes([((1000, 400), np.complex128)], safety_factor=4.0)
    payload: Dict[str, Any] = {
        "schema_version": "p4_deep_controls_v1",
        "script": "src/p4_deep_controls.py",
        "controls_executed": sorted(wanted),
    }

    with OOMGuard(
        label="p4_deep_controls",
        estimated_bytes=est,
        min_mem_available_kb=MIN_MEM_AVAILABLE_P4_KB,
    ) as guard:
        if "c1" in wanted:
            payload["C1_eikonal_and_coupled_trajectories"] = run_control_c1()
            gc.collect()
        if "c2" in wanted:
            payload["C2_nonfactorized_dyson_and_vertices"] = run_control_c2()
            gc.collect()
        if "c3" in wanted:
            c3_res, m2_res, m3_res = run_control_c3_and_tdse_m2_m3(reuse_traces=args.reuse_traces)
            payload["C3_gabor_orbit_dissection"] = c3_res
            payload["TDSE_M2_3d_basis_and_ser_audit"] = m2_res
            payload["TDSE_M3_trap16_and_pulse_floor_audit"] = m3_res
            gc.collect()
        if "c4" in wanted:
            payload["C4_negative_alphaI_and_keldysh"] = run_control_c4()
            gc.collect()
        if "c5" in wanted:
            payload["C5_cross_paper_ellipticity"] = run_control_c5()
            gc.collect()
        if "sfa" in wanted:
            payload["SFA_m1_m2_higher_families_and_sigma_t"] = run_sfa_m1_m2()
            gc.collect()

    elapsed = time.perf_counter() - t_start
    rss_final = get_rss_report()
    assert rss_final["within_limits"], f"OOM guardrail exceeded: {rss_final}"

    c3_child_peaks = []
    if TRACES_DIR.exists():
        for mp in sorted(TRACES_DIR.glob("*.meta.json")):
            m = json.loads(mp.read_text(encoding="utf-8"))
            c3_child_peaks.append(float(m.get("oom_guard", {}).get("rss", {}).get("children_peak_rss_mib", 0.0)))
            c3_child_peaks.append(float(m.get("oom_guard", {}).get("rss", {}).get("self_peak_rss_mib", 0.0)))
    cached_tdse_peak_mib = max(c3_child_peaks) if c3_child_peaks else 0.0

    payload["passed"] = True
    payload["wall_time_sec"] = elapsed
    payload["oom_guard"] = {
        "min_mem_available_kb_enforced": MIN_MEM_AVAILABLE_P4_KB,
        "guard_report": guard.report,
        "rss": rss_final,
        "tdse_1d_child_peak_rss_mib": max(float(rss_final["children_peak_rss_mib"]), cached_tdse_peak_mib),
        "combined_peak_rss_incl_tdse_mib": float(rss_final["self_peak_rss_mib"]) + max(float(rss_final["children_peak_rss_mib"]), cached_tdse_peak_mib),
    }

    JSON_OUT.write_text(json.dumps(_sanitize_json(payload), indent=2) + "\n", encoding="utf-8")
    _write_summary_csv(payload)

    print(
        f"\n=== P4 DEEP CONTROLS COMPLETE in {elapsed:.1f}s ===\n"
        f"Peak Python ru_maxrss: {rss_final['self_ru_maxrss_mib']:.2f} MiB (VmHWM: {rss_final['self_peak_rss_mib']:.2f} MiB) | "
        f"Peak Child ru_maxrss: {rss_final['children_peak_rss_mib']:.2f} MiB | "
        f"Combined Peak RSS: {rss_final['combined_peak_rss_mib']:.2f} MiB\n"
        f"Saved -> {JSON_OUT}, {CSV_OUT}"
        + (f", {GABOR_NPZ_OUT}" if GABOR_NPZ_OUT.exists() else ""),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
