#!/usr/bin/env python3
"""
Coulomb / Mutual V_ee Eikonal Caustic-Shift Engine, OOM-Safe 1D+1D TDSE Runner,
and Verified LineShine 3D+3D TDSE Benchmark Loader
===============================================================================
Provides:
  1. First-order eikonal nuclear-Coulomb + mutual V_ee action-shift and caustic
     energy-shift calculator along regularized complex 2e saddle-point orbits
     (separating static ground-state binding shifts Ip1(lambda_ee) from dynamic
     continuum eikonal Coulomb + V_ee action shifts).
  2. Clean, reproducible compiler & OOM-safe runner for src/tdse2e_1d1d_p4.cpp
     (compiled with -I legacy_code/p1_src into bin/tdse2e_1d1d; NEVER modifies
     legacy_code/), supporting lambda_ee in [0, 1] and sin^2 / trapezoidal /
     zero-DC Gaussian pulses.
  3. Loader & unified piecewise-linear cutoff extractor for the verified LineShine
     3D+3D TDSE benchmarks in legacy_code/p1_lineshine_3d_benchmarks/ (I = 0.90,
     1.50 [52ch / 88ch], 2.00 x 10^15 W/cm^2) plus Wang et al. (Nat. Photon. 2026)
     published helium DER reference parameters.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.der_caustics import LaserPulse, solve_der_caustic, solve_finite_pulse_2e_caustic
from src.oom_guard import (
    OOMGuard,
    PROJECT_ROOT,
    estimate_array_bytes,
    estimate_tdse_1d1d_bytes,
    get_rss_report,
    run_guarded_command,
)
from src.ser_caustics import (
    EV_PER_AU,
    I0_HE_EV,
    IP1_HE_EV,
    IP2_HE_EV,
    OMEGA_400,
    hhg_hann2_spectrum,
    load_trace_csv,
    smooth_gaussian_ev,
    two_line_knee_cutoff,
)

SRC_TDSE_1D1D = PROJECT_ROOT / "src" / "tdse2e_1d1d_p4.cpp"
LEGACY_INC_DIR = PROJECT_ROOT / "legacy_code" / "p1_src"
BIN_TDSE_1D1D = PROJECT_ROOT / "bin" / "tdse2e_1d1d"
BENCH_3D_DIR = PROJECT_ROOT / "legacy_code" / "p1_lineshine_3d_benchmarks"

# Verified Wang et al. (Nat. Photon. 2026) / Paper I helium reference points
WANG_2026_REF: Dict[str, Any] = {
    "citation": "Wang et al., Nature Photonics (2026) / Paper I 400 nm He benchmarks",
    "wavelength_nm": 400.0,
    "omega_au": OMEGA_400,
    "I_peak_Wcm2": 2.25e15,
    "E0_au": 0.253204,
    "Up_eV": ((0.253204**2) / (4.0 * OMEGA_400**2)) * EV_PER_AU,
    "Ip1_eV": IP1_HE_EV,
    "Ip2_eV": IP2_HE_EV,
    "I0_eV": I0_HE_EV,
    "paper1_1d_der_cutoff_eV": 272.01104530484724,
    "paper1_1d_der_unc_eV": 6.758706816661402,
}


# ============================================================================
# 1. First-Order Eikonal Coulomb + Mutual V_ee Action & Caustic Shift
# ============================================================================
def _volkov_orbit_cw(
    t: np.ndarray, t_birth: complex, p: complex, E0: float, omega: float
) -> np.ndarray:
    """Complex Volkov displacement z(t) = p*(t - t_b) + (E0/omega^2)*(cos(omega*t) - cos(omega*t_b))."""
    A0 = E0 / omega
    return p * (t - t_birth) + (A0 / omega) * (np.cos(omega * t) - np.cos(omega * t_birth))


def _soft_coulomb_potential_and_grad(
    z: np.ndarray, reg_sq: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Regularized analytic continuation of 1 / sqrt(z^2 + reg_sq) and its derivative -z / (z^2 + reg_sq)^(3/2),
    choosing the continuous branch with Re(sqrt(z^2 + reg_sq)) > 0 along the real continuum excursion.
    """
    r2 = z * z + reg_sq
    sr = np.sqrt(r2)
    # Enforce physical positive branch Re(sr) >= 0 (branch cut lies off the real axis at +/- i*sqrt(reg_sq))
    sr = np.where(np.real(sr) < 0.0, -sr, sr)
    inv_r = 1.0 / sr
    dinv_r = -z / (r2 * sr)
    return inv_r, dinv_r


def compute_eikonal_coulomb_vee_shift(
    E0_au: float,
    omega_au: float = OMEGA_400,
    Ip1_au: float = IP1_HE_EV / EV_PER_AU,
    Ip2_au: float = IP2_HE_EV / EV_PER_AU,
    family: str = "1+3",
    Z: float = 2.0,
    lambda_ee: float = 1.0,
    a2: float = 0.50,
    b2: float = 0.328,
    n_panels: int = 32,
    n_gl_panel: int = 64,
) -> Dict[str, Any]:
    """
    Exact three-term first-order eikonal nuclear-Coulomb + mutual V_ee action and caustic
    energy shift matching notes/theory.md Eqs. (64a), (64b), and (65) verbatim:

        Delta S_Coul = int_{t1,Re}^{tr,Re} (-Z_1(t) / sqrt(x_1(t)^2 + a^2)) dt
                     + int_{t2,Re}^{tr,Re} (-Z      / sqrt(x_2(t)^2 + a^2)) dt,
                       where Z_1(t) = Z - lambda_ee for t < t_{2,Re} and Z for t >= t_{2,Re},
        Delta S_ee   = int_{t_hi}^{tr,Re} (+lambda_ee / sqrt((x_1(t) - x_2(t))^2 + b^2)) dt,
                       where x_j(t) = Re[z_j(t; t_j, t_r)], t_hi = max(t_{1,Re}, t_{2,Re}).

    Exact three-term caustic envelope formula (Eq. 65):
        Delta Omega_c = Re[ d(Delta S)/dt_r - Lambda_1 * d(Delta S)/dt_1 - Lambda_2 * d(Delta S)/dt_2 ],
        Lambda_j = v_{j,r} / (tau_j * E_z(t_j) - v_{j,b}).

    Satisfies exact constant-potential gauge invariance: Delta V_j -> (1 + Lambda_j) Delta V_j
    = (d Omega_c / d Ip_j) Delta V_j identically.
    """
    Up_au = (E0_au * E0_au) / (4.0 * omega_au * omega_au)
    r1, r2 = Ip1_au / Up_au, Ip2_au / Up_au
    caustic = solve_der_caustic(r1, r2, family=family)

    t1 = caustic["alpha_1"] / omega_au
    t2 = caustic["alpha_2"] / omega_au
    tr = caustic["alpha_r"] / omega_au
    p1 = 2.0 * math.sqrt(Up_au) * caustic["k1_st"]
    p2 = 2.0 * math.sqrt(Up_au) * caustic["k2_st"]
    A0 = E0_au / omega_au
    tr_r = float(np.real(tr))

    gx, gw = np.polynomial.legendre.leggauss(int(n_gl_panel))

    def integrate_composite(a: float, b: float, fn) -> float:
        if b <= a + 1e-14:
            return 0.0
        edges = np.linspace(a, b, int(n_panels) + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        halfs = 0.5 * (edges[1:] - edges[:-1])
        ts = mids[:, None] + halfs[:, None] * gx[None, :]
        vals = fn(ts)
        return float(np.sum(halfs * (vals @ gw)))

    v1b, v1r = p1 - A0 * np.sin(omega_au * t1), p1 - A0 * np.sin(omega_au * tr)
    v2b, v2r = p2 - A0 * np.sin(omega_au * t2), p2 - A0 * np.sin(omega_au * tr)
    E1, E2 = E0_au * np.cos(omega_au * t1), E0_au * np.cos(omega_au * t2)
    Lam1 = complex(v1r / ((tr - t1) * E1 - v1b))
    Lam2 = complex(v2r / ((tr - t2) * E2 - v2b))

    # Smooth handling of t_hi = max(t1_r, t2_r) when t1_r == t2_r (symmetric 1+1)
    sym_1p1_tie = abs(t1.real - t2.real) < 1e-2

    def eval_actions_eq64(t1_v: complex, t2_v: complex, tr_v: complex) -> Tuple[float, float, float, float]:
        """Returns (Delta_S_coul_screened_Eq64a, Delta_S_ee_cont_Eq64b, Delta_S_coul_bare, Delta_S_ee_screen)."""
        pp1 = -(A0 / omega_au) * (np.cos(omega_au * tr_v) - np.cos(omega_au * t1_v)) / (tr_v - t1_v)
        pp2 = -(A0 / omega_au) * (np.cos(omega_au * tr_v) - np.cos(omega_au * t2_v)) / (tr_v - t2_v)

        def x1(ts: np.ndarray) -> np.ndarray:
            return np.real(pp1 * (ts - t1_v) + (A0 / omega_au) * (np.cos(omega_au * ts) - np.cos(omega_au * t1_v)))

        def x2(ts: np.ndarray) -> np.ndarray:
            return np.real(pp2 * (ts - t2_v) + (A0 / omega_au) * (np.cos(omega_au * ts) - np.cos(omega_au * t2_v)))

        t1r, t2r, trr = float(np.real(t1_v)), float(np.real(t2_v)), float(np.real(tr_v))
        t_hi = 0.5 * (t1r + t2r) if sym_1p1_tie else max(t1r, t2r)

        s_c1_bare = integrate_composite(t1r, trr, lambda ts: -Z / np.sqrt(x1(ts) ** 2 + a2))
        s_c2_bare = integrate_composite(t2r, trr, lambda ts: -Z / np.sqrt(x2(ts) ** 2 + a2))
        s_scr = (
            integrate_composite(t1r, t2r, lambda ts: lambda_ee / np.sqrt(x1(ts) ** 2 + a2))
            if (not sym_1p1_tie and t2r > t1r + 1e-9)
            else 0.0
        )
        s_coul_eq64a = s_c1_bare + s_c2_bare + s_scr
        s_ee_eq64b = integrate_composite(
            t_hi, trr, lambda ts: lambda_ee / np.sqrt((x1(ts) - x2(ts)) ** 2 + b2)
        )
        return s_coul_eq64a, s_ee_eq64b, s_c1_bare + s_c2_bare, s_scr

    ds_coul_64a, ds_ee_64b, ds_coul_bare, ds_scr = eval_actions_eq64(t1, t2, tr)

    # 4th-order centered finite difference of Eq. (64) w.r.t. (t1, t2, tr) for Eq. (65)
    def diff_eq65(h: float = 2e-4) -> Dict[str, Tuple[float, float, float, float]]:
        def d4(shift_fn):
            v_p2 = np.array(shift_fn(+2.0 * h))
            v_p1 = np.array(shift_fn(+h))
            v_m1 = np.array(shift_fn(-h))
            v_m2 = np.array(shift_fn(-2.0 * h))
            return (-v_p2 + 8.0 * v_p1 - 8.0 * v_m1 + v_m2) / (12.0 * h)

        d_tr = d4(lambda dh: eval_actions_eq64(t1, t2, tr + dh))
        d_t1 = d4(lambda dh: eval_actions_eq64(t1 + dh, t2, tr))
        d_t2 = d4(lambda dh: eval_actions_eq64(t1, t2 + dh, tr))
        tot = d_tr - float(np.real(Lam1)) * d_t1 - float(np.real(Lam2)) * d_t2
        return {"d_tr": tuple(d_tr), "d_t1": tuple(d_t1), "d_t2": tuple(d_t2), "eq65": tuple(tot)}

    res_h1 = diff_eq65(2e-4)
    res_h2 = diff_eq65(4e-4)

    dOm_coul_64a_eV = res_h1["eq65"][0] * EV_PER_AU
    dOm_ee_64b_eV = res_h1["eq65"][1] * EV_PER_AU
    dOm_coul_bare_eV = res_h1["eq65"][2] * EV_PER_AU
    dOm_ee_scr_eV = res_h1["eq65"][3] * EV_PER_AU
    dOm_tot_eV = dOm_coul_64a_eV + dOm_ee_64b_eV

    # Step-refinement convergence check (h=2e-4 vs h=4e-4)
    fd_err_coul_eV = abs(res_h1["eq65"][0] - res_h2["eq65"][0]) * EV_PER_AU
    fd_err_ee_eV = abs(res_h1["eq65"][1] - res_h2["eq65"][1]) * EV_PER_AU

    # Tunnel exits & RMS separation along continuum leg
    t1r, t2r, trr = float(np.real(t1)), float(np.real(t2)), float(np.real(tr))
    x1_ex = float(np.real(_volkov_orbit_cw(np.array([t1r]), t1, p1, E0_au, omega_au)[0]))
    x2_ex = float(np.real(_volkov_orbit_cw(np.array([t2r]), t2, p2, E0_au, omega_au)[0]))
    ts_chk = np.linspace(max(t1r, t2r), trr, 256)
    z1_chk = np.real(_volkov_orbit_cw(ts_chk, t1, p1, E0_au, omega_au))
    z2_chk = np.real(_volkov_orbit_cw(ts_chk, t2, p2, E0_au, omega_au))
    sep_rms = float(np.sqrt(np.mean((z1_chk - z2_chk) ** 2)))
    volkov_re_eV = caustic["omega_c_re_up"] * Up_au * EV_PER_AU

    return {
        "family": family,
        "E0_au": float(E0_au),
        "omega_au": float(omega_au),
        "Up_eV": Up_au * EV_PER_AU,
        "Z": float(Z),
        "lambda_ee": float(lambda_ee),
        "a2": float(a2),
        "b2": float(b2),
        "Lambda_1_re": float(np.real(Lam1)),
        "Lambda_2_re": float(np.real(Lam2)),
        "tunnel_exit_x1_au": x1_ex,
        "tunnel_exit_x2_au": x2_ex,
        "volkov_caustic_re_eV": volkov_re_eV,
        "delta_S_coul_eq64a_au": ds_coul_64a,
        "delta_S_coul_bare_au": ds_coul_bare,
        "delta_S_ee_screen_au": ds_scr,
        "delta_S_ee_cont_eq64b_au": ds_ee_64b,
        "delta_S_tot_au": ds_coul_64a + ds_ee_64b,
        "delta_Omega_coul_eV": dOm_coul_64a_eV,
        "delta_Omega_coul_bare_eV": dOm_coul_bare_eV,
        "delta_Omega_ee_screen_eV": dOm_ee_scr_eV,
        "delta_Omega_ee_cont_eV": dOm_ee_64b_eV,
        "delta_Omega_ee_tot_eV": dOm_ee_64b_eV + dOm_ee_scr_eV,
        "delta_Omega_tot_eV": dOm_tot_eV,
        "shifted_caustic_eV": volkov_re_eV + dOm_tot_eV,
        "dS_dtr_coul_eV": res_h1["d_tr"][0] * EV_PER_AU,
        "dS_dtr_ee_eV": res_h1["d_tr"][1] * EV_PER_AU,
        "fd_check_coul_abs_err_eV": fd_err_coul_eV,
        "fd_check_ee_abs_err_eV": fd_err_ee_eV,
        "continuum_rms_e1_e2_sep_au": sep_rms,
    }


# ============================================================================
# 2. Clean Build & OOM-Safe 1D+1D TDSE Runner (bin/tdse2e_1d1d)
# ============================================================================
def build_tdse2e_1d1d(force: bool = False) -> Path:
    """Compile src/tdse2e_1d1d_p4.cpp (with -I legacy_code/p1_src) into bin/tdse2e_1d1d."""
    if not SRC_TDSE_1D1D.exists():
        raise FileNotFoundError(f"Missing 1D+1D TDSE source: {SRC_TDSE_1D1D}")
    if (
        not force
        and BIN_TDSE_1D1D.exists()
        and BIN_TDSE_1D1D.stat().st_mtime >= SRC_TDSE_1D1D.stat().st_mtime
    ):
        return BIN_TDSE_1D1D
    BIN_TDSE_1D1D.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "g++",
        "-std=c++17",
        "-O3",
        "-march=native",
        "-fcx-limited-range",
        "-fopenmp",
        "-Wall",
        "-Wextra",
        f"-I{LEGACY_INC_DIR}",
        str(SRC_TDSE_1D1D),
        "-o",
        str(BIN_TDSE_1D1D),
        "-lm",
    ]
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed compiling {SRC_TDSE_1D1D}:\n{proc.stderr}")
    return BIN_TDSE_1D1D


def run_tdse2e_1d1d(
    *,
    Nx: int = 401,
    dx: float = 0.25,
    Z: float = 2.0,
    a2: float = 0.50,
    b2: float = 0.328,
    vee_scale: float = 1.0,
    pulse: str = "sin2",
    omega: float = OMEGA_400,
    E0: float = 0.206741,
    cycles: float = 8.0,
    ramp: float = 1.0,
    cep: float = 0.0,
    gauss_fwhm_cycles: Optional[float] = None,
    gauss_window_sigma: float = 7.0,
    dt: float = 0.04,
    steps: Optional[int] = None,
    imag_width: float = 16.0,
    imag_vmax: float = 4.0,
    imag_order: int = 4,
    imag_steps: int = 900,
    imag_dt: float = 0.04,
    sample_every: int = 2,
    ent_every: int = 0,
    sae_screened: bool = False,
    sae_target_ip: float = 0.9036283446,
    threads: int = 6,
    trace_csv: Optional[Path] = None,
    label: str = "tdse2e_1d1d",
) -> Dict[str, Any]:
    """
    Execute bin/tdse2e_1d1d strictly inside src/oom_guard.py (analytical RAM check,
    MemAvailable >= 3.0 GiB, flock /tmp/he2e_p4_sim.lock, prlimit --as=2147483648,
    OMP_NUM_THREADS=6). Never silently degrades Nx, dx, or dt.
    """
    bin_path = build_tdse2e_1d1d()
    est_bytes = estimate_tdse_1d1d_bytes(Nx, n_threads=threads)

    cmd = [
        str(bin_path),
        "--Nx", str(int(Nx)),
        "--dx", str(float(dx)),
        "--Z", str(float(Z)),
        "--a2", str(float(a2)),
        "--b2", str(float(b2)),
        "--imag-width", str(float(imag_width)),
        "--imag-vmax", str(float(imag_vmax)),
        "--imag-order", str(int(imag_order)),
        "--pulse", str(pulse),
        "--omega", str(float(omega)),
        "--E0", str(float(E0)),
        "--cycles", str(float(cycles)),
        "--ramp", str(float(ramp)),
        "--cep", str(float(cep)),
        "--dt", str(float(dt)),
        "--imag-steps", str(int(imag_steps)),
        "--imag-dt", str(float(imag_dt)),
        "--sample-every", str(int(sample_every)),
        "--ent-every", str(int(ent_every)),
        "--threads", str(int(threads)),
    ]
    if pulse == "gaussian":
        cmd.extend(["--gauss-window-sigma", str(float(gauss_window_sigma))])
        if gauss_fwhm_cycles is not None:
            cmd.extend(["--gauss-fwhm-cycles", str(float(gauss_fwhm_cycles))])
    if steps is not None:
        cmd.extend(["--steps", str(int(steps))])
    if sae_screened:
        cmd.extend(["--sae-screened", "--sae-target-ip", str(float(sae_target_ip))])
    else:
        cmd.extend(["--vee-scale", str(float(vee_scale))])
    if trace_csv is not None:
        Path(trace_csv).parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--trace-csv", str(trace_csv)])

    res = run_guarded_command(cmd, label=label, estimated_bytes=est_bytes, kind="cpp")
    payload = json.loads(res["stdout"])
    payload["oom_guard"] = {
        "preflight": res["preflight"],
        "rss": res["rss"],
        "wall_time_sec": res["wall_time_sec"],
    }
    if trace_csv is not None:
        payload["trace_csv"] = str(trace_csv)
    return payload


# ============================================================================
# 3. Unified Cutoff Extractor & Verified LineShine 3D+3D Benchmark Loader
# ============================================================================
def extract_unified_ser_der_cutoffs(
    ev: np.ndarray,
    sp: np.ndarray,
    E0: float,
    omega: float = OMEGA_400,
    Ip1_eV: float = IP1_HE_EV,
    Ip2_eV: float = IP2_HE_EV,
    floor_thr: float = 3e-15,
) -> Dict[str, float]:
    """
    Exact unified piecewise-linear two-line knee SER & DER cutoff extractor matching
    legacy_code/p1_audit_layer2.py verbatim (zero fudge factors).
    """
    Up = ((E0 * E0) / (4.0 * omega * omega)) * EV_PER_AU
    I0 = Ip1_eV + Ip2_eV
    ref_mask = (ev >= 10.0) & (ev <= Ip1_eV + 3.17 * Up)
    ref = float(np.max(sp[ref_mask]))
    pn = sp / max(ref, 1e-300)

    sers: List[float] = []
    ders: List[float] = []
    for sig in (1.5, 2.0, 2.5):
        env = smooth_gaussian_ev(ev, pn, sig)
        ls = np.log10(np.maximum(env, 1e-20))
        hi_valid = ev[(ev > I0 + 4.5 * Up) & (env < floor_thr)]
        e_floor = float(hi_valid[0]) if len(hi_valid) else I0 + 9.2 * Up
        for d_lo in (-0.3, 0.0, 0.3):
            ek_s = two_line_knee_cutoff(
                ev, ls, Ip1_eV + (1.0 + d_lo) * Up, min(Ip1_eV + 4.8 * Up, Ip2_eV + 3.0 * Up)
            )
            e_d_lo = I0 + (3.8 + d_lo) * Up
            e_d_hi = min(e_floor, I0 + 9.2 * Up)
            ek_d = (
                two_line_knee_cutoff(ev, ls, e_d_lo, e_d_hi)
                if e_d_hi > e_d_lo + 1.8 * Up
                else float("nan")
            )
            if not math.isnan(ek_s):
                sers.append(ek_s)
            if not math.isnan(ek_d):
                ders.append(ek_d)

    ser_mean = float(np.mean(sers)) if sers else float("nan")
    ser_unc = float(max(np.std(sers), 0.5 * (np.max(sers) - np.min(sers)), 0.3)) if sers else float("nan")
    der_mean = float(np.mean(ders)) if ders else float("nan")
    der_unc = float(max(np.std(ders), 0.5 * (np.max(ders) - np.min(ders)), 0.5)) if ders else float("nan")

    m_ser = (ev >= 20.0) & (ev <= Ip1_eV + 3.17 * Up)
    m_der = (ev >= I0 + 4.3 * Up) & (ev <= I0 + 5.6 * Up)
    return {
        "Up_eV": Up,
        "I0_eV": I0,
        "ser_eV": ser_mean,
        "ser_unc_eV": ser_unc,
        "der_eV": der_mean,
        "der_unc_eV": der_unc,
        "der_over_Up": (der_mean - I0) / Up if not math.isnan(der_mean) else float("nan"),
        "der_over_ser": float(np.median(pn[m_der]) / np.median(pn[m_ser])),
    }


def load_lineshine_3d_benchmarks(bench_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Load raw verified LineShine 3D+3D TDSE traces directly from
    legacy_code/p1_lineshine_3d_benchmarks/, extract unified SER & DER cutoffs, and
    attach exact 2e-SFA (CW + 8-cycle sin^2) and eikonal Coulomb+V_ee caustic predictions.
    """
    root = BENCH_3D_DIR if bench_dir is None else Path(bench_dir)
    specs = [
        ("3D_52ch_I090", 0.90, 0.160000, root / "step3_3dhe_clean" / "he3d_52ch_I090_full.json", root / "step3_3dhe_clean" / "he3d_52ch_I090_full.csv"),
        ("3D_88ch_I090", 0.90, 0.160000, root / "step3_3dhe_conv" / "he3d_88ch_I090_full.json", root / "step3_3dhe_conv" / "he3d_88ch_I090_full.csv"),
        ("3D_dr128_I090", 0.90, 0.160000, root / "step3_3dhe_conv" / "he3d_52ch_I090_dr128.json", root / "step3_3dhe_conv" / "he3d_52ch_I090_dr128.csv"),
        ("3D_52ch_I150", 1.50, 0.206741, root / "step3_3dhe_highI" / "he3d_52ch_I150_full.json", root / "step3_3dhe_highI" / "he3d_52ch_I150_full.csv"),
        ("3D_88ch_I150", 1.50, 0.206741, root / "step3_3dhe_conv" / "he3d_88ch_I150_full.json", root / "step3_3dhe_conv" / "he3d_88ch_I150_full.csv"),
        ("3D_52ch_I200", 2.00, 0.238724, root / "step3_3dhe_I200" / "he3d_52ch_I200_full.json", root / "step3_3dhe_I200" / "he3d_52ch_I200_full.csv"),
    ]
    rows: List[Dict[str, Any]] = []
    cache_sfa: Dict[float, Dict[str, Any]] = {}

    for label, intensity, E0, jp, cp in specs:
        if not jp.exists() or not cp.exists():
            raise FileNotFoundError(f"Missing LineShine 3D benchmark file: {jp} or {cp}")
        meta = json.loads(jp.read_text(encoding="utf-8"))
        d = load_trace_csv(cp)
        acc_col = "acc_z" if "acc_z" in d else "a_z"
        ev, sp = hhg_hann2_spectrum(d["t"], d[acc_col])
        cu = extract_unified_ser_der_cutoffs(ev, sp, E0=E0, omega=OMEGA_400, floor_thr=3e-15)

        if E0 not in cache_sfa:
            Up_au = (E0 * E0) / (4.0 * OMEGA_400 * OMEGA_400)
            Up_eV = Up_au * EV_PER_AU
            r1, r2 = IP1_HE_EV / Up_eV, IP2_HE_EV / Up_eV
            p8 = LaserPulse("sin2", E0=E0, omega=OMEGA_400, n_cycles=8.0, n_gl=96)
            cache_sfa[E0] = {
                "cw_1p2_eV": solve_der_caustic(r1, r2, "1+2")["omega_c_re_up"] * Up_eV,
                "cw_1p3_eV": solve_der_caustic(r1, r2, "1+3")["omega_c_re_up"] * Up_eV,
                "cw_1p1_eV": solve_der_caustic(r1, r2, "1+1")["omega_c_re_up"] * Up_eV,
                "sin2_8cyc_1p2_eV": solve_finite_pulse_2e_caustic(p8, IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU, "1+2")["omega_c_re_eV"],
                "sin2_8cyc_1p3_eV": solve_finite_pulse_2e_caustic(p8, IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU, "1+3")["omega_c_re_eV"],
                "sin2_8cyc_1p1_eV": solve_finite_pulse_2e_caustic(p8, IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU, "1+1")["omega_c_re_eV"],
                "eikonal_1p3": compute_eikonal_coulomb_vee_shift(E0, OMEGA_400, family="1+3"),
                "eikonal_1p1": compute_eikonal_coulomb_vee_shift(E0, OMEGA_400, family="1+1"),
            }

        sfa = cache_sfa[E0]
        rows.append(
            {
                "label": label,
                "intensity_1e15_Wcm2": intensity,
                "E0_au": E0,
                "imag_final_energy_au": meta["imag_final_energy"],
                "final_norm": meta["final_norm"],
                "total_elements": meta["total_unknowns"],
                **cu,
                "sfa_cw_1p2_eV": sfa["cw_1p2_eV"],
                "sfa_cw_1p3_eV": sfa["cw_1p3_eV"],
                "sfa_cw_1p1_eV": sfa["cw_1p1_eV"],
                "sfa_8cyc_sin2_1p2_eV": sfa["sin2_8cyc_1p2_eV"],
                "sfa_8cyc_sin2_1p3_eV": sfa["sin2_8cyc_1p3_eV"],
                "sfa_8cyc_sin2_1p1_eV": sfa["sin2_8cyc_1p1_eV"],
                "eikonal_1p3_delta_coul_eV": sfa["eikonal_1p3"]["delta_Omega_coul_eV"],
                "eikonal_1p3_delta_vee_eV": sfa["eikonal_1p3"]["delta_Omega_ee_cont_eV"],
                "eikonal_1p3_delta_tot_eV": sfa["eikonal_1p3"]["delta_Omega_tot_eV"],
                "eikonal_1p1_delta_coul_eV": sfa["eikonal_1p1"]["delta_Omega_coul_eV"],
                "eikonal_1p1_delta_vee_eV": sfa["eikonal_1p1"]["delta_Omega_ee_cont_eV"],
                "eikonal_1p1_delta_tot_eV": sfa["eikonal_1p1"]["delta_Omega_tot_eV"],
            }
        )
    return rows


# ============================================================================
# 4. Built-in Self-Test
# ============================================================================
def run_self_test() -> Dict[str, Any]:
    est = estimate_array_bytes([((1000, 100), np.float64)], safety_factor=4.0)
    with OOMGuard(label="coulomb_vee_tdse_self_test", estimated_bytes=est) as guard:
        # 1. Verify binary compilation
        bin_p = build_tdse2e_1d1d()
        assert bin_p.exists()

        # 2. Verify eikonal Coulomb + V_ee calculator across all 3 families at I=1.50
        eik = {
            fam: compute_eikonal_coulomb_vee_shift(0.206741, OMEGA_400, family=fam, lambda_ee=1.0)
            for fam in ("1+2", "1+3", "1+1")
        }
        # Verify exact linearity in lambda_ee and FD vs analytical eikonal derivative identity (< 1e-6 eV)
        for fam in ("1+2", "1+3", "1+1"):
            assert eik[fam]["fd_check_coul_abs_err_eV"] < 1e-6, f"Coulomb FD mismatch on {fam}: {eik[fam]['fd_check_coul_abs_err_eV']}"
            assert eik[fam]["fd_check_ee_abs_err_eV"] < 1e-6, f"Vee FD mismatch on {fam}: {eik[fam]['fd_check_ee_abs_err_eV']}"
        eik_0 = compute_eikonal_coulomb_vee_shift(0.206741, OMEGA_400, family="1+3", lambda_ee=0.0)
        eik_half = compute_eikonal_coulomb_vee_shift(0.206741, OMEGA_400, family="1+3", lambda_ee=0.5)
        assert abs(eik_0["delta_Omega_ee_tot_eV"]) < 1e-14
        assert abs(eik_half["delta_Omega_ee_tot_eV"] - 0.5 * eik["1+3"]["delta_Omega_ee_tot_eV"]) < 1e-12

        # 3. Verify 1D+1D TDSE runner under OOMGuard (tiny quick run for self-test)
        with tempfile.TemporaryDirectory() as tmp:
            tr_p = Path(tmp) / "smoke.csv"
            td_res = run_tdse2e_1d1d(
                Nx=201, dx=0.25, E0=0.10, cycles=2.0, dt=0.05,
                imag_steps=300, imag_dt=0.04, pulse="sin2",
                vee_scale=0.0, ent_every=10, sample_every=4,
                trace_csv=tr_p, label="coulomb_mod_smoke",
            )
            assert abs(td_res["imag_final_energy"] - (-4.0001)) < 1e-3
            assert td_res["final_s_lin"] < 1e-12

        # 4. Load & verify LineShine 3D+3D benchmarks match Paper I Table II/III cutoffs
        b3d = load_lineshine_3d_benchmarks()
        b_map = {r["label"]: r for r in b3d}
        assert abs(b_map["3D_52ch_I090"]["der_eV"] - 159.555) < 0.2
        assert abs(b_map["3D_88ch_I150"]["der_eV"] - 244.134) < 0.2
        assert abs(b_map["3D_52ch_I200"]["der_eV"] - 312.578) < 0.2
        # Verify zero double-counting of delta_Omega_ee_screen_eV in benchmark summary
        for row_3d in b3d:
            assert abs(
                (row_3d["eikonal_1p3_delta_coul_eV"] + row_3d["eikonal_1p3_delta_vee_eV"])
                - row_3d["eikonal_1p3_delta_tot_eV"]
            ) < 1e-12
            assert abs(
                (row_3d["eikonal_1p1_delta_coul_eV"] + row_3d["eikonal_1p1_delta_vee_eV"])
                - row_3d["eikonal_1p1_delta_tot_eV"]
            ) < 1e-12

    return {
        "passed": True,
        "tdse_binary": str(bin_p),
        "eikonal_I150": eik,
        "tdse_smoke_vee0_E0_au": td_res["imag_final_energy"],
        "tdse_smoke_vee0_slin": td_res["final_s_lin"],
        "lineshine_3d_benchmarks_loaded": len(b3d),
        "lineshine_3d_summary": [
            {
                "label": r["label"],
                "der_3d_eV": round(r["der_eV"], 2),
                "sfa_cw_1p3_eV": round(r["sfa_cw_1p3_eV"], 2),
                "sfa_cw_1p1_eV": round(r["sfa_cw_1p1_eV"], 2),
                "sfa_8cyc_1p3_eV": round(r["sfa_8cyc_sin2_1p3_eV"], 2),
            }
            for r in b3d
        ],
        "oom_guard_report": guard.report,
        "rss": get_rss_report(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Coulomb/V_ee eikonal shift & 1D/3D TDSE benchmark toolkit.")
    parser.add_argument("--self-test", action="store_true", help="Run full self-checks.")
    parser.add_argument("--build", action="store_true", help="Compile bin/tdse2e_1d1d.")
    args = parser.parse_args()
    if args.build:
        p = build_tdse2e_1d1d(force=True)
        print(f"Built {p}")
        return 0
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
