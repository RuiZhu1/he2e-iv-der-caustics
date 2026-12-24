#!/usr/bin/env python3
"""
PRL Round-1 Referee Evidence-Escalation Numerical Control Tests (M1 & M2)
=========================================================================
Generates `results/referee_r1_controls.json` strictly inside `src/oom_guard.py`
using the verified `src/ser_caustics.py`, `src/der_caustics.py`, and
`src/coulomb_vee_tdse.py` solvers without modifying any existing result files.

Controls implemented:
  1. M1.1 — Exact TDSE two-line log-knee calibration directly on analytical 2e
     CFU Airy spectra (and verification of 1e SER Airy knee in ser_benchmark.json)
     across He 400 nm, I in {0.90, 1.50, 2.00, 2.25} x 10^15 W/cm^2, families
     {1+1, 1+2, 1+3}, dynamic-range floors {1e-2 .. 1e-6}, and both raw dipole
     S_unif and dipole-acceleration Omega^4 * S_unif spectra.
  2. M1.2 — First-order eikonal regularization sensitivity sweep across
     a^2 in {0.05, 0.25, 0.50, 1.00} a.u.^2, b_eff^2 in {0.328, 1, 2, 4, 8, 16} a.u.^2,
     and four physically bracketed 3D transverse wavepacket-spreading scales
     (tunnel-exit birth width, returning quantum-bridge variance, direct |tau| scale,
     and unconditioned PPT ballistic half-excursion variance).
  3. M2   — Complete competing half-cycle tunneling-weight tables and threshold
     sensitivity across {1e-1, 1e-2, 1e-3, 1e-4} for:
       (a) 8-cycle sin^2 (1+3) lambda_ee in {0, 0.25, 0.50, 0.75, 1.0} at I=1.50,
       (b) N_c=4 sin^2, Gaussian, and trapezoidal (1+3) & (1+1) at I=0.90, 1.50.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.coulomb_vee_tdse import compute_eikonal_coulomb_vee_shift
from src.der_caustics import (
    LaserPulse,
    compute_der_uniform_airy_spectrum,
    solve_der_caustic,
    solve_finite_pulse_2e_caustic,
)
from src.oom_guard import OOMGuard, estimate_array_bytes, get_rss_report
from src.ser_caustics import (
    EV_PER_AU,
    I0_HE_EV,
    IP1_HE_AU,
    IP1_HE_EV,
    IP2_HE_EV,
    OMEGA_400,
    compute_ser_uniform_airy_spectrum,
    extract_ser_cutoff_from_spectrum,
    smooth_gaussian_ev,
    solve_ser_caustic,
    two_line_knee_cutoff,
)

IP2_HE_AU = IP2_HE_EV / EV_PER_AU

RESULTS_DIR = PROJECT_ROOT / "results"
OUT_JSON = RESULTS_DIR / "referee_r1_controls.json"

INTENSITIES: List[Tuple[str, float, float]] = [
    ("I090", 0.90, 0.160000),
    ("I150", 1.50, 0.206741),
    ("I200", 2.00, 0.238724),
    ("I225", 2.25, 0.253204),
]
FAMILIES: Tuple[str, ...] = ("1+1", "1+3", "1+2")


def _extract_2e_two_line_knee(
    ev: np.ndarray,
    sp: np.ndarray,
    Up_eV: float,
    I0_eV: float,
    caustic_re_eV: float,
    airy_peak_eV: float,
    floor_rel: float,
    window_mode: str = "tdse_unified",
) -> Dict[str, Any]:
    """
    Apply the exact TDSE two-line log-power knee algorithm (`smooth_gaussian_ev` over
    sigma in {1.5, 2.0, 2.5} eV and `two_line_knee_cutoff` over d_lo in {-0.3, 0.0, +0.3} Up)
    directly to an analytical 2e CFU Airy spectrum truncated at relative dynamic-range floor
    `floor_rel` below the 2e Airy peak.
    """
    pk_mask = (ev >= airy_peak_eV - 3.0) & (ev <= airy_peak_eV + 3.0)
    pk_ref = float(np.max(sp[pk_mask])) if np.any(pk_mask) else float(np.max(sp))
    pn = sp / max(pk_ref, 1e-300)

    knees: List[float] = []
    e_hi_vals: List[float] = []
    e_lo_vals: List[float] = []

    for sig in (1.5, 2.0, 2.5):
        env = smooth_gaussian_ev(ev, pn, sig)
        ls = np.log10(np.maximum(env, 1e-20))
        hi_valid = ev[(ev > airy_peak_eV) & (env < floor_rel)]
        e_floor = float(hi_valid[0]) if len(hi_valid) else float(ev[-1])
        e_d_hi = min(e_floor, I0_eV + 9.2 * Up_eV, float(ev[-1]))
        e_hi_vals.append(e_d_hi)

        for d_lo in (-0.3, 0.0, 0.3):
            if window_mode == "tdse_unified":
                # Exact TDSE formula from src/coulomb_vee_tdse.py:extract_unified_ser_der_cutoffs
                e_d_lo = max(float(ev[0]), I0_eV + (3.8 + d_lo) * Up_eV)
            elif window_mode == "caustic_anchored":
                # Plateau-anchored window [Re(Omega_c) - (1.8 + d_lo)*Up, e_floor] for apples-to-apples
                # comparison across all families (especially 1+2 whose caustic is lower)
                e_d_lo = max(float(ev[0]), caustic_re_eV - (1.8 - d_lo) * Up_eV)
            else:
                raise ValueError(f"Unknown window_mode={window_mode!r}")

            if e_d_lo >= airy_peak_eV - 2.0:
                continue
            if e_d_hi <= e_d_lo + 1.0 * Up_eV:
                continue
            e_lo_vals.append(e_d_lo)
            ek = two_line_knee_cutoff(ev, ls, e_d_lo, e_d_hi)
            if not math.isnan(ek):
                knees.append(ek)

    if not knees:
        return {
            "floor_rel": float(floor_rel),
            "knee_eV": float("nan"),
            "knee_unc_eV": float("nan"),
            "n_valid_fits": 0,
            "e_lo_mean_eV": float("nan"),
            "e_hi_mean_eV": float(np.mean(e_hi_vals)) if e_hi_vals else float("nan"),
        }

    mean_k = float(np.mean(knees))
    unc_k = float(max(np.std(knees), 0.5 * (np.max(knees) - np.min(knees)), 0.5))
    return {
        "floor_rel": float(floor_rel),
        "knee_eV": mean_k,
        "knee_unc_eV": unc_k,
        "n_valid_fits": len(knees),
        "e_lo_mean_eV": float(np.mean(e_lo_vals)),
        "e_hi_mean_eV": float(np.mean(e_hi_vals)),
    }


def _crossing_past_peak(ev: np.ndarray, sp: np.ndarray, peak_eV: float, frac: float) -> float:
    pk_i = int(np.argmin(np.abs(ev - peak_eV)))
    tail_s = sp[pk_i:] / max(float(sp[pk_i]), 1e-300)
    tail_e = ev[pk_i:]
    idx = np.where(tail_s <= frac)[0]
    if len(idx) == 0 or idx[0] == 0:
        return float("nan")
    k1 = int(idx[0])
    k0 = k1 - 1
    t = (frac - tail_s[k0]) / (tail_s[k1] - tail_s[k0])
    return float(tail_e[k0] + t * (tail_e[k1] - tail_e[k0]))


def run_m1_1_airy_knee_calibration() -> Dict[str, Any]:
    """
    Control M1.1:
      (a) Verify exact 1e SER `airy_two_line_knee_eV` in results/ser_benchmark.json and
          decompose why it lies slightly above Re(Omega_c) at I=1.50, 2.00.
      (b) Calibrate the exact TDSE two-line log-knee estimator directly on analytical 2e
          CFU Airy spectra (both bare dipole |M_unif|^2 and dipole-acceleration Omega^4 |M_unif|^2)
          across He 400 nm, I in {0.90, 1.50, 2.00, 2.25}, families {1+1, 1+2, 1+3},
          and dynamic-range floors {1e-2, 1e-3, 1e-4, 1e-5, 1e-6}.
    """
    # --- Part (a): 1e SER Airy knee verification against results/ser_benchmark.json ---
    ser_bench = json.loads((RESULTS_DIR / "ser_benchmark.json").read_text(encoding="utf-8"))
    ser_rows_ref = {r["label"]: r for r in ser_bench["tdse_3d_sae_comparison"]}
    ser_1e_verification: List[Dict[str, Any]] = []

    for tag, E0_v in (("3D_SAE_I090", 0.160000), ("3D_SAE_I150", 0.206741), ("3D_SAE_I200", 0.238724)):
        ref = ser_rows_ref[tag]
        Up_au = (E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)
        Up_eV = Up_au * EV_PER_AU
        ip_sae_eV = float(ref["Ip_sae_grid_eV"])
        ip_sae_au = ip_sae_eV / EV_PER_AU
        r_sae = ip_sae_eV / Up_eV

        om_grid = np.linspace(r_sae + 0.60, r_sae + 4.90, 260)
        sp_airy = compute_ser_uniform_airy_spectrum(
            om_grid, E0_au=E0_v, omega_au=OMEGA_400, Ip_au=ip_sae_au, dipole_model="prefactor_3d"
        )
        ev = sp_airy["omega_eV"]
        s_unif = sp_airy["S_unif"]
        s_acc = s_unif * (ev / float(np.real(sp_airy["omega_c_eV"]))) ** 4

        # Reproduce exact ser_benchmark.json 1e Airy knee (hi = ip_sae_eV + 4.8*Up_eV, n_knots=160)
        def _ser_knee_160(sp_in: np.ndarray) -> float:
            ref_m = (ev >= 10.0) & (ev <= ip_sae_eV + 3.17 * Up_eV)
            pn_in = sp_in / max(float(np.max(sp_in[ref_m])), 1e-300)
            hi_in = ip_sae_eV + 4.8 * Up_eV
            ks_in: List[float] = []
            for sig in (1.5, 2.0, 2.5):
                env_in = smooth_gaussian_ev(ev, pn_in, sig)
                ls_in = np.log10(np.maximum(env_in, 1e-20))
                for d_lo in (-0.3, 0.0, 0.3):
                    lo_in = ip_sae_eV + (1.0 + d_lo) * Up_eV
                    m_in = (ev >= lo_in) & (ev <= hi_in)
                    x, y = ev[m_in], ls_in[m_in]
                    best_sse, best_ek = 1e99, float("nan")
                    for ek in np.linspace(lo_in + 0.12 * (hi_in - lo_in), hi_in - 0.15 * (hi_in - lo_in), 160):
                        X = np.column_stack([np.ones_like(x), np.minimum(x - ek, 0.0), np.maximum(x - ek, 0.0)])
                        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                        if coef[2] >= coef[1] - 0.020:
                            continue
                        sse = float(np.sum((y - X @ coef) ** 2))
                        if sse < best_sse:
                            best_sse, best_ek = sse, float(ek)
                    if not math.isnan(best_ek):
                        ks_in.append(best_ek)
            return float(np.mean(ks_in))

        knee_repro_val = _ser_knee_160(s_unif)
        knee_acc_val = _ser_knee_160(s_acc)
        repro_err = abs(knee_repro_val - float(ref["airy_two_line_knee_eV"]))
        assert repro_err < 1e-10, f"1e Airy knee reproduction mismatch on {tag}: {repro_err}"

        # Diagnose the exact e_lo, e_hi, and dynamic range of the 1e SAE two-line knee fit
        e_lo_ctr = ip_sae_eV + 1.0 * Up_eV
        e_hi_used = ip_sae_eV + 4.8 * Up_eV
        pk_val = float(np.max(s_unif[(ev >= sp_airy["omega_airy_peak_eV"] - 2.0) & (ev <= sp_airy["omega_airy_peak_eV"] + 2.0)]))
        s_at_hi = float(np.interp(e_hi_used, ev, s_unif))
        decades_drop = math.log10(max(pk_val / max(s_at_hi, 1e-300), 1.0))
        cau_re = float(np.real(sp_airy["omega_c_eV"]))
        da_ev = float(np.real(sp_airy["delta_airy_analytic_eV"]))

        # Also evaluate 1e knee vs relative dynamic-range floor cuts
        by_floor_1e = []
        for fl in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            pn = s_unif / max(pk_val, 1e-300)
            ks = []
            for sig in (1.5, 2.0, 2.5):
                env = smooth_gaussian_ev(ev, pn, sig)
                ls = np.log10(np.maximum(env, 1e-20))
                hi_v = ev[(ev > sp_airy["omega_airy_peak_eV"]) & (env < fl)]
                eh = float(hi_v[0]) if len(hi_v) else float(ev[-1])
                for d_lo in (-0.3, 0.0, 0.3):
                    el = max(float(ev[0]), ip_sae_eV + (1.0 + d_lo) * Up_eV)
                    ek = two_line_knee_cutoff(ev, ls, el, eh)
                    if not math.isnan(ek):
                        ks.append(ek)
            km = float(np.mean(ks)) if ks else float("nan")
            by_floor_1e.append({
                "floor_rel": fl,
                "knee_eV": km,
                "knee_minus_caustic_eV": km - cau_re,
                "zeta_knee_eff": (km - cau_re) / da_ev,
            })

        ser_1e_verification.append({
            "label": tag,
            "intensity_1e15_Wcm2": float(ref["intensity_1e15_Wcm2"]),
            "Up_eV": Up_eV,
            "caustic_re_sae_eV": cau_re,
            "delta_airy_eV": da_ev,
            "airy_peak_eV": float(sp_airy["omega_airy_peak_eV"]),
            "airy_half_max_eV": float(sp_airy["omega_half_max_eV"]),
            "airy_quarter_max_eV": float(sp_airy["omega_quarter_max_eV"]),
            "airy_two_line_knee_eV": knee_repro_val,
            "airy_two_line_knee_acc_Omega4_eV": knee_acc_val,
            "ser_benchmark_ref_abs_err_eV": repro_err,
            "knee_minus_caustic_eV": knee_repro_val - cau_re,
            "knee_minus_peak_eV": knee_repro_val - float(sp_airy["omega_airy_peak_eV"]),
            "zeta_knee_eff": (knee_repro_val - cau_re) / da_ev,
            "fit_e_lo_center_eV": e_lo_ctr,
            "fit_e_hi_eV": e_hi_used,
            "fit_tail_span_above_caustic_eV": e_hi_used - cau_re,
            "fit_tail_span_in_Delta_Ai": (e_hi_used - cau_re) / da_ev,
            "fit_tail_decades_below_peak": decades_drop,
            "tdse_3d_sae_knee_eV": float(ref["tdse_3d_sae_knee_eV"]),
            "knee_by_floor_rel": by_floor_1e,
        })

    # --- Part (b): 2e DER CFU Airy two-line knee calibration ---
    der_2e_calibration: List[Dict[str, Any]] = []
    floors = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)

    for itag, I15, E0_v in INTENSITIES:
        Up_au = (E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)
        Up_eV = Up_au * EV_PER_AU
        r1_v, r2_v = IP1_HE_EV / Up_eV, IP2_HE_EV / Up_eV

        for fam in FAMILIES:
            c2e = solve_der_caustic(r1_v, r2_v, family=fam, tol=1e-14)
            cau_re_up = c2e["omega_c_re_up"]
            cau_re_eV = cau_re_up * Up_eV

            # Dense uniform 2e CFU Airy grid spanning full TDSE DER fit window [I0 + 3.2 Up, caustic + 2.8 Up]
            om_lo = min(cau_re_up - 2.6, (I0_HE_EV / Up_eV) + 3.2)
            om_lo = max(om_lo, r1_v + r2_v + 0.8)
            om_hi = cau_re_up + 2.8
            om_grid = np.linspace(om_lo, om_hi, 320)

            sp = compute_der_uniform_airy_spectrum(
                om_grid,
                E0_au=E0_v,
                omega_au=OMEGA_400,
                Ip1_au=IP1_HE_AU,
                Ip2_au=IP2_HE_AU,
                family=fam,
                dipole_model="prefactor_3d",
                include_direct_sfa=False,
            )
            ev = sp["omega_eV"]
            s_unif = sp["S_unif"]
            s_acc = s_unif * (ev / cau_re_eV) ** 4

            da_ev = float(np.real(sp["delta_airy_analytic_eV"]))
            pk_ev = float(sp["omega_airy_peak_eV"])
            hm_ev = _crossing_past_peak(ev, s_unif, pk_ev, 0.50)
            qm_ev = _crossing_past_peak(ev, s_unif, pk_ev, 0.25)

            # Dipole-acceleration Airy peak (slightly upshifted by Omega^4 slope)
            m_pk_acc = (ev >= cau_re_eV - 2.5 * da_ev) & (ev <= cau_re_eV + 0.3 * da_ev)
            idx_pk_acc = np.where(m_pk_acc)[0]
            pk_acc_ev = float(ev[idx_pk_acc[int(np.argmax(s_acc[idx_pk_acc]))]])

            by_floor_dipole_tdse: List[Dict[str, Any]] = []
            by_floor_acc_tdse: List[Dict[str, Any]] = []
            by_floor_dipole_anchored: List[Dict[str, Any]] = []

            for fl in floors:
                kd = _extract_2e_two_line_knee(ev, s_unif, Up_eV, I0_HE_EV, cau_re_eV, pk_ev, fl, "tdse_unified")
                kd["knee_minus_caustic_eV"] = kd["knee_eV"] - cau_re_eV
                kd["knee_minus_peak_eV"] = kd["knee_eV"] - pk_ev
                kd["zeta_knee_eff"] = (kd["knee_eV"] - cau_re_eV) / da_ev
                by_floor_dipole_tdse.append(kd)

                ka = _extract_2e_two_line_knee(ev, s_acc, Up_eV, I0_HE_EV, cau_re_eV, pk_acc_ev, fl, "tdse_unified")
                ka["knee_minus_caustic_eV"] = ka["knee_eV"] - cau_re_eV
                ka["knee_minus_peak_eV"] = ka["knee_eV"] - pk_acc_ev
                ka["zeta_knee_eff"] = (ka["knee_eV"] - cau_re_eV) / da_ev
                by_floor_acc_tdse.append(ka)

                k_anc = _extract_2e_two_line_knee(ev, s_unif, Up_eV, I0_HE_EV, cau_re_eV, pk_ev, fl, "caustic_anchored")
                k_anc["knee_minus_caustic_eV"] = k_anc["knee_eV"] - cau_re_eV
                k_anc["knee_minus_peak_eV"] = k_anc["knee_eV"] - pk_ev
                k_anc["zeta_knee_eff"] = (k_anc["knee_eV"] - cau_re_eV) / da_ev
                by_floor_dipole_anchored.append(k_anc)

            # Summary at representative TDSE DER dynamic-range floor = 1e-4 (4 decades below DER plateau)
            k_rep_dip = next(x for x in by_floor_dipole_tdse if x["floor_rel"] == 1e-4)
            k_rep_acc = next(x for x in by_floor_acc_tdse if x["floor_rel"] == 1e-4)

            der_2e_calibration.append({
                "intensity_tag": itag,
                "intensity_1e15_Wcm2": I15,
                "E0_au": E0_v,
                "Up_eV": Up_eV,
                "family": fam,
                "caustic_re_eV": cau_re_eV,
                "caustic_im_eV": float(c2e["omega_c_im_up"] * Up_eV),
                "delta_airy_eV": da_ev,
                "airy_peak_eV": pk_ev,
                "airy_peak_acc_Omega4_eV": pk_acc_ev,
                "airy_half_max_eV": hm_ev,
                "airy_quarter_max_eV": qm_ev,
                "airy_two_line_knee_tdse_floor1e4_eV": k_rep_dip["knee_eV"],
                "airy_two_line_knee_tdse_floor1e4_unc_eV": k_rep_dip["knee_unc_eV"],
                "airy_two_line_knee_acc_floor1e4_eV": k_rep_acc["knee_eV"],
                "knee_minus_caustic_floor1e4_eV": k_rep_dip["knee_minus_caustic_eV"],
                "knee_minus_peak_floor1e4_eV": k_rep_dip["knee_minus_peak_eV"],
                "zeta_knee_eff_floor1e4": k_rep_dip["zeta_knee_eff"],
                "by_floor_dipole_tdse_window": by_floor_dipole_tdse,
                "by_floor_acc_Omega4_tdse_window": by_floor_acc_tdse,
                "by_floor_dipole_caustic_anchored": by_floor_dipole_anchored,
            })

    return {
        "description": (
            "Calibration of the exact TDSE piecewise-linear two-line log-power knee extractor on "
            "analytical 1e SER and 2e DER CFU uniform Airy spectra across dynamic-range floors "
            "floor_rel in {1e-2, 1e-3, 1e-4, 1e-5, 1e-6} below the Airy peak."
        ),
        "ser_1e_verification": ser_1e_verification,
        "der_2e_calibration": der_2e_calibration,
    }


def run_m1_2_eikonal_softcore_and_3d_spreading() -> Dict[str, Any]:
    """
    Control M1.2:
      Sweep first-order eikonal Delta_Omega_C(a^2) over a^2 in {0.05, 0.25, 0.50, 1.00} a.u.^2
      and Delta_Omega_ee^cont(b_eff^2) over b_eff^2 in {0.328, 1.0, 2.0, 4.0, 8.0, 16.0} a.u.^2,
      plus four physically motivated 3D transverse wavepacket-spreading models across
      I in {0.90, 1.50, 2.00, 2.25} and families {1+1, 1+3, 1+2}.
    """
    a2_grid = (0.05, 0.25, 0.50, 1.00)
    b2_grid = (0.328, 1.0, 2.0, 4.0, 8.0, 16.0)

    entries: List[Dict[str, Any]] = []

    for itag, I15, E0_v in INTENSITIES:
        Up_au = (E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)
        Up_eV = Up_au * EV_PER_AU
        r1_v, r2_v = IP1_HE_EV / Up_eV, IP2_HE_EV / Up_eV

        for fam in FAMILIES:
            caustic = solve_der_caustic(r1_v, r2_v, family=fam, tol=1e-14)
            t1_au = caustic["alpha_1"] / OMEGA_400
            t2_au = caustic["alpha_2"] / OMEGA_400
            tr_au = caustic["alpha_r"] / OMEGA_400
            tau1_au = tr_au - t1_au
            tau2_au = tr_au - t2_au
            tau1_abs, tau2_abs = abs(tau1_au), abs(tau2_au)
            tau1_im, tau2_im = float(np.imag(t1_au)), float(np.imag(t2_au))
            tau1_re, tau2_re = float(np.real(tau1_au)), float(np.real(tau2_au))

            # Four physically bracketed 3D transverse variance scales b_3D^2 = sigma_{perp,1}^2 + sigma_{perp,2}^2:
            # 1. Tunnel-exit initial transverse width (lower bound before continuum spreading):
            #      sigma_{perp,j,exit}^2 = Im(t_j)  [2D Gaussian width of PPT exit packet]
            sig1_exit_sq, sig2_exit_sq = tau1_im, tau2_im
            b2_3d_exit = sig1_exit_sq + sig2_exit_sq

            # 2. Returning quantum-bridge time-averaged 2D transverse variance (exact Feynman bridge
            #    conditioned on return to core r_perp=0 at t_r: <r_perp^2(t)> = 2 |(t-t_j)(t_r-t)/tau_j|,
            #    time-average over [t_j, t_r] = (1/3)|tau_j| per electron):
            sig1_bridge_sq, sig2_bridge_sq = tau1_abs / 3.0, tau2_abs / 3.0
            b2_3d_bridge = sig1_bridge_sq + sig2_bridge_sq

            # 3. Characteristic excursion-time spreading scale cited in Referee M1.2:
            #      sigma_{perp,j,tau}^2 = |tau_j|
            sig1_tau_sq, sig2_tau_sq = tau1_abs, tau2_abs
            b2_3d_tau = sig1_tau_sq + sig2_tau_sq

            # 4. Unconditioned free PPT ballistic transverse variance at half-excursion (upper bound):
            #      sigma_{perp,j,PPT}^2 = Im(t_j) + (Re(tau_j)/2)^2 / Im(t_j)
            sig1_ppt_sq = tau1_im + ((0.5 * tau1_re) ** 2) / max(tau1_im, 1e-9)
            sig2_ppt_sq = tau2_im + ((0.5 * tau2_re) ** 2) / max(tau2_im, 1e-9)
            b2_3d_ppt = sig1_ppt_sq + sig2_ppt_sq

            # Sweep nuclear soft-core a^2 at fixed b^2 = 0.328
            a2_sweep = []
            coul_ref_050 = None
            for a2_v in a2_grid:
                ek = compute_eikonal_coulomb_vee_shift(
                    E0_v, OMEGA_400, family=fam, a2=a2_v, b2=0.328, lambda_ee=1.0
                )
                if abs(a2_v - 0.50) < 1e-12:
                    coul_ref_050 = ek
                a2_sweep.append({
                    "a2_au2": a2_v,
                    "a_au": math.sqrt(a2_v),
                    "delta_Omega_coul_eV": ek["delta_Omega_coul_eV"],
                    "delta_Omega_coul_bare_eV": ek["delta_Omega_coul_bare_eV"],
                    "delta_Omega_ee_screen_eV": ek["delta_Omega_ee_screen_eV"],
                    "fd_err_coul_eV": ek["fd_check_coul_abs_err_eV"],
                })
            assert coul_ref_050 is not None

            # Sweep mutual-repulsion parameter b_eff^2 at fixed a^2 = 0.50
            b2_sweep = []
            for b2_v in b2_grid:
                ek = compute_eikonal_coulomb_vee_shift(
                    E0_v, OMEGA_400, family=fam, a2=0.50, b2=b2_v, lambda_ee=1.0
                )
                b2_sweep.append({
                    "b_eff_sq_au2": b2_v,
                    "b_eff_au": math.sqrt(b2_v),
                    "delta_Omega_coul_eV": ek["delta_Omega_coul_eV"],
                    "delta_Omega_ee_cont_eV": ek["delta_Omega_ee_cont_eV"],
                    "delta_Omega_tot_eV": ek["delta_Omega_tot_eV"],
                    "fd_err_ee_eV": ek["fd_check_ee_abs_err_eV"],
                })

            # Evaluate the four 3D transverse spreading models (at a^2 = 0.50 and also compact a^2 = 0.05)
            models_3d = {}
            for mname, s1_sq, s2_sq, b2_m, formula in [
                (
                    "exit_birth_lower_bound",
                    sig1_exit_sq,
                    sig2_exit_sq,
                    b2_3d_exit,
                    "sigma_{perp,j}^2 = Im(t_j); b_3D^2 = Im(t_1) + Im(t_2)",
                ),
                (
                    "returning_bridge_2d",
                    sig1_bridge_sq,
                    sig2_bridge_sq,
                    b2_3d_bridge,
                    "sigma_{perp,j}^2 = |tau_j|/3 (2D Feynman bridge average); b_3D^2 = (|tau_1| + |tau_2|)/3",
                ),
                (
                    "direct_tau_scale",
                    sig1_tau_sq,
                    sig2_tau_sq,
                    b2_3d_tau,
                    "sigma_{perp,j}^2 = |tau_j|; b_3D^2 = |tau_1| + |tau_2|",
                ),
                (
                    "free_ppt_half_excursion",
                    sig1_ppt_sq,
                    sig2_ppt_sq,
                    b2_3d_ppt,
                    "sigma_{perp,j}^2 = Im(t_j) + (Re(tau_j)/2)^2 / Im(t_j); b_3D^2 = sigma_{perp,1}^2 + sigma_{perp,2}^2",
                ),
            ]:
                ek_a050 = compute_eikonal_coulomb_vee_shift(
                    E0_v, OMEGA_400, family=fam, a2=0.50, b2=b2_m, lambda_ee=1.0
                )
                ek_a005 = compute_eikonal_coulomb_vee_shift(
                    E0_v, OMEGA_400, family=fam, a2=0.05, b2=b2_m, lambda_ee=1.0
                )
                models_3d[mname] = {
                    "formula": formula,
                    "sigma_perp_1_sq_au2": s1_sq,
                    "sigma_perp_2_sq_au2": s2_sq,
                    "b_3d_sq_au2": b2_m,
                    "b_3d_au": math.sqrt(b2_m),
                    "delta_Omega_ee_cont_eV": ek_a050["delta_Omega_ee_cont_eV"],
                    "delta_Omega_tot_at_a2_050_eV": ek_a050["delta_Omega_tot_eV"],
                    "delta_Omega_tot_at_a2_005_eV": ek_a005["delta_Omega_tot_eV"],
                    "ratio_vs_1d_b2_0328": ek_a050["delta_Omega_ee_cont_eV"] / max(abs(coul_ref_050["delta_Omega_ee_cont_eV"]), 1e-12),
                }

            entries.append({
                "intensity_tag": itag,
                "intensity_1e15_Wcm2": I15,
                "E0_au": E0_v,
                "Up_eV": Up_eV,
                "family": fam,
                "volkov_cw_caustic_re_eV": caustic["omega_c_re_up"] * Up_eV,
                "tau_1_abs_au": tau1_abs,
                "tau_2_abs_au": tau2_abs,
                "tau_1_re_au": tau1_re,
                "tau_2_re_au": tau2_re,
                "im_t1_au": tau1_im,
                "im_t2_au": tau2_im,
                "continuum_rms_sep_1d_au": coul_ref_050["continuum_rms_e1_e2_sep_au"],
                "a2_sweep_at_b2_0328": a2_sweep,
                "b_eff_sq_sweep_at_a2_050": b2_sweep,
                "models_3d_transverse_spreading": models_3d,
            })

    return {
        "description": (
            "First-order eikonal sensitivity sweep over nuclear soft-core a^2 in {0.05, 0.25, 0.50, 1.00} a.u.^2, "
            "repulsion softening b_eff^2 in {0.328, 1.0, 2.0, 4.0, 8.0, 16.0} a.u.^2, and four physically bracketed "
            "3D transverse wavepacket-spreading scales across He 400 nm, I in {0.90, 1.50, 2.00, 2.25}, families {1+1, 1+3, 1+2}."
        ),
        "a2_grid_au2": list(a2_grid),
        "b_eff_sq_grid_au2": list(b2_grid),
        "entries": entries,
    }


def _scan_all_half_cycles(
    pulse: LaserPulse,
    Ip1_au: float,
    Ip2_au: float,
    family: str,
    m_list: Sequence[int],
    thresholds: Sequence[float] = (1e-1, 1e-2, 1e-3, 1e-4),
) -> Dict[str, Any]:
    """Scan every physical half-cycle in m_list and report exact yields and threshold selections."""
    candidates: List[Dict[str, Any]] = []
    for m in m_list:
        try:
            cand = solve_finite_pulse_2e_caustic(
                pulse, Ip1_au, Ip2_au, family=family, cycle_shift_half=int(m), tol=1e-13
            )
            if not math.isfinite(cand["im_phi_au"]) or cand["im_phi_au"] <= 0.0:
                continue
            if pulse.shape in ("sin2", "trapezoid"):
                if cand["t1_au"].real < 0.0 or cand["tr_au"].real > pulse.Tp:
                    continue
            candidates.append(cand)
        except Exception:
            continue

    if not candidates:
        raise RuntimeError(f"No valid half-cycles for {pulse.shape} Nc={pulse.n_cycles} {family}")

    min_im = min(c["im_phi_au"] for c in candidates)
    hc_rows = []
    for c in candidates:
        d_im = c["im_phi_au"] - min_im
        ry = float(math.exp(-2.0 * d_im)) if d_im < 350.0 else 0.0
        c["rel_yield"] = ry
        hc_rows.append({
            "half_cycle_m": int(c["cycle_shift_half"]),
            "t1_re_cycles": float(c["t1_au"].real / pulse.T0),
            "t2_re_cycles": float(c["t2_au"].real / pulse.T0),
            "tr_re_cycles": float(c["tr_au"].real / pulse.T0),
            "omega_c_re_eV": float(c["omega_c_re_eV"]),
            "omega_c_im_eV": float(c["omega_c_im_eV"]),
            "im_phi_inv_au": float(c["im_phi_au"]),
            "delta_im_phi_au": float(d_im),
            "rel_yield": ry,
            "grad_5d_max_abs": float(c["grad_5d_max_abs"]),
            "hessian_5x5_sv_ratio": float(c["hessian_5x5_sv_ratio"]),
        })

    by_thr: Dict[str, Any] = {}
    for thr in thresholds:
        act = [r for r in hc_rows if r["rel_yield"] >= thr]
        if not act:
            act = hc_rows
        best = max(act, key=lambda r: r["omega_c_re_eV"])
        by_thr[f"{thr:.0e}"] = {
            "threshold": thr,
            "selected_m": best["half_cycle_m"],
            "omega_c_re_eV": best["omega_c_re_eV"],
            "im_phi_inv_au": best["im_phi_inv_au"],
            "rel_yield": best["rel_yield"],
            "n_active_half_cycles": len(act),
        }

    kin_best = max(hc_rows, key=lambda r: r["omega_c_re_eV"])
    dom_best = max(hc_rows, key=lambda r: r["rel_yield"])
    return {
        "dominant_yield_m": dom_best["half_cycle_m"],
        "dominant_yield_omega_c_re_eV": dom_best["omega_c_re_eV"],
        "dominant_yield_im_phi_inv_au": dom_best["im_phi_inv_au"],
        "kinematic_max_m": kin_best["half_cycle_m"],
        "kinematic_max_omega_c_re_eV": kin_best["omega_c_re_eV"],
        "kinematic_max_rel_yield": kin_best["rel_yield"],
        "selection_by_threshold": by_thr,
        "half_cycles": hc_rows,
    }


def run_m2_half_cycle_threshold_sensitivity() -> Dict[str, Any]:
    """
    Control M2:
      (a) 8-cycle sin^2 (1+3) lambda_ee in {0.0, 0.25, 0.50, 0.75, 1.0} at I=1.50
          (explaining the +4.62 eV upward kink at lambda_ee = 0.25 -> 0.50).
      (b) N_c=4 sin^2, Gaussian, and trapezoidal pulses for (1+3) and (1+1) at I=0.90, 1.50
          across active thresholds {1e-1, 1e-2, 1e-3, 1e-4}.
    """
    thresholds = (1e-1, 1e-2, 1e-3, 1e-4)

    # --- Part (a): 8-cycle sin^2 (1+3) lambda_ee dial at I=1.50 ---
    camp_c = json.loads((RESULTS_DIR / "coulomb_vee_tdse_comparison.json").read_text(encoding="utf-8"))
    dial_rows_ref = camp_c["tdse_1d1d_lambda_ee_dial_I150"]["rows"]
    E0_15 = 0.206741
    Up_15_eV = ((E0_15 * E0_15) / (4.0 * OMEGA_400 * OMEGA_400)) * EV_PER_AU
    p8 = LaserPulse("sin2", E0=E0_15, omega=OMEGA_400, n_cycles=8.0, n_gl=96)

    lambda_dial_controls: List[Dict[str, Any]] = []
    for row in dial_rows_ref:
        lam = float(row["lambda_ee"])
        ip1_ev = float(row["Ip1_lam_eV"])
        ip2_ev = float(row["Ip2_eV"])
        ip1_au, ip2_au = ip1_ev / EV_PER_AU, ip2_ev / EV_PER_AU

        cw13 = solve_der_caustic(ip1_ev / Up_15_eV, ip2_ev / Up_15_eV, family="1+3", tol=1e-14)
        cw_eV = cw13["omega_c_re_up"] * Up_15_eV
        eik_tot_eV = float(row["sfa_and_eikonal"]["1+3"]["delta_Omega_tot_eV"])

        # Scan full central region m in [4..11] (and verify default solve_finite_pulse_2e_caustic range [5..11])
        scan = _scan_all_half_cycles(p8, ip1_au, ip2_au, "1+3", m_list=list(range(5, 12)), thresholds=thresholds)
        # Verify exact match to Campaign C stored value at threshold 1e-2
        ref_8cyc = float(row["sfa_and_eikonal"]["1+3"]["sin2_8cyc_volkov_eV"])
        assert abs(scan["selection_by_threshold"]["1e-02"]["omega_c_re_eV"] - ref_8cyc) < 1e-8

        # Attach eikonal-shifted energies to each threshold selection
        for k_thr, obj in scan["selection_by_threshold"].items():
            obj["shifted_8cyc_eV"] = obj["omega_c_re_eV"] + eik_tot_eV
            obj["shift_vs_cw_eV"] = obj["omega_c_re_eV"] - cw_eV

        lambda_dial_controls.append({
            "lambda_ee": lam,
            "Ip1_lam_eV": ip1_ev,
            "Ip2_eV": ip2_ev,
            "I0_lam_eV": float(row["I0_lam_eV"]),
            "tdse_der_eV": None if math.isnan(float(row["der_eV"])) else float(row["der_eV"]),
            "tdse_der_unc_eV": None if math.isnan(float(row["der_unc_eV"])) else float(row["der_unc_eV"]),
            "cw_volkov_1p3_eV": cw_eV,
            "eikonal_1p3_delta_tot_eV": eik_tot_eV,
            **scan,
        })

    # --- Part (b): N_c = 4 sin^2, Gaussian, and trapezoidal (1+3) & (1+1) at I=0.90, 1.50 ---
    camp_d = json.loads((RESULTS_DIR / "pulse_shape_caustics.json").read_text(encoding="utf-8"))
    tdse_d_map = {
        (r["intensity_tag"], r["shape"], r["n_cycles"]): r
        for r in camp_d["tdse_1d1d_pulse_shape_comparison"]
    }

    nc4_controls: List[Dict[str, Any]] = []
    for itag, I15, E0_v in (("I090", 0.90, 0.160000), ("I150", 1.50, 0.206741)):
        Up_eV = ((E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)) * EV_PER_AU
        r1_v, r2_v = IP1_HE_EV / Up_eV, IP2_HE_EV / Up_eV

        for sh in ("sin2", "gaussian", "trapezoid"):
            pulse = LaserPulse(sh, E0=E0_v, omega=OMEGA_400, n_cycles=4.0, n_ramp=1.0, n_gl=96)
            m_list = list(range(-3, 4)) if sh == "gaussian" else list(range(1, 7))
            for fam in ("1+3", "1+1"):
                cw = solve_der_caustic(r1_v, r2_v, family=fam, tol=1e-14)
                cw_eV = cw["omega_c_re_up"] * Up_eV
                scan = _scan_all_half_cycles(pulse, IP1_HE_AU, IP2_HE_AU, fam, m_list=m_list, thresholds=thresholds)
                for obj in scan["selection_by_threshold"].values():
                    obj["shift_vs_cw_eV"] = obj["omega_c_re_eV"] - cw_eV

                td_ref = tdse_d_map.get((itag, sh, 4))
                td_der = None
                td_unc = None
                if td_ref is not None and not math.isnan(float(td_ref["tdse_der_eV"])):
                    td_der = float(td_ref["tdse_der_eV"])
                    td_unc = float(td_ref["tdse_der_unc_eV"])

                nc4_controls.append({
                    "intensity_tag": itag,
                    "intensity_1e15_Wcm2": I15,
                    "E0_au": E0_v,
                    "Up_eV": Up_eV,
                    "shape": sh,
                    "n_cycles": 4,
                    "family": fam,
                    "cw_caustic_re_eV": cw_eV,
                    "tdse_1d1d_der_eV": td_der,
                    "tdse_1d1d_der_unc_eV": td_unc,
                    **scan,
                })

    return {
        "description": (
            "Competing half-cycle tunneling-weight tables (using time-origin-invariant "
            "Im Phi_c^inv = Im[Re(Omega_c)*t_r - S_2e] and relative weight Y_hc/Y_max = exp(-2*(Im Phi_c^inv - min))) "
            "and active-threshold sensitivity across {1e-1, 1e-2, 1e-3, 1e-4}."
        ),
        "thresholds": list(thresholds),
        "lambda_ee_dial_8cyc_sin2_1p3_I150": lambda_dial_controls,
        "nc4_pulse_threshold_sensitivity": nc4_controls,
    }


def main() -> int:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    est = estimate_array_bytes([((320, 128), np.complex128)], safety_factor=4.0)

    with OOMGuard(label="referee_r1_controls", estimated_bytes=est) as guard:
        m1_1 = run_m1_1_airy_knee_calibration()
        m1_2 = run_m1_2_eikonal_softcore_and_3d_spreading()
        m2 = run_m2_half_cycle_threshold_sensitivity()

    elapsed = time.perf_counter() - t0
    rss_final = get_rss_report()
    assert rss_final["within_limits"]

    payload = {
        "suite": "PRL Round-1 Referee Evidence-Escalation Control Tests (M1 & M2)",
        "passed": True,
        "script": "src/referee_r1_controls.py",
        "wall_time_sec": elapsed,
        "m1_1_airy_knee_calibration": m1_1,
        "m1_2_eikonal_softcore_and_3d_spreading": m1_2,
        "m2_half_cycle_threshold_sensitivity": m2,
        "oom_guard": {
            "guard_report": guard.report,
            "rss": rss_final,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"=== REFEREE R1 CONTROLS COMPLETE in {elapsed:.2f}s | RSS={rss_final['self_peak_rss_mib']:.2f} MiB -> {OUT_JSON} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
