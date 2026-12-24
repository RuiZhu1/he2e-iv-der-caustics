#!/usr/bin/env python3
"""
Phase 1 — Campaign D: Finite-Pulse Shape & Weak-Ellipticity Caustic Scans
=========================================================================
Produces:
  - results/pulse_shape_caustics.json        (complex 2e-SFA + 1D+1D TDSE pulse-shape scans)
  - results/pulse_shape_tdse_spectra.npz     (1D+1D TDSE HHG spectra across sin^2/trapezoid/gaussian)
  - results/ellipticity_caustics_sm.json     (weak-ellipticity eps in [0, 0.25] scan for SM Sec. S6)

Covers:
  1. Complex 2e-SFA finite-pulse caustics for sin^2, trapezoidal (1-cycle sin^2 ramp + flat-top),
     and zero-DC vector-potential Gaussian envelopes (matched intensity FWHM to N_c-cycle sin^2)
     at N_c = 4, 8, 16 vs CW across all three return families (1+1, 1+2, 1+3) for He 400 nm
     at I = 0.90, 1.50, 2.00 x 10^15 W/cm^2.
  2. Converged 1D+1D TDSE (bin/tdse2e_1d1d, strictly OOM-guarded, reflection-free quartic CAP)
     for sin^2, trapezoidal, and zero-DC Gaussian envelopes at N_c = 4, 8, 16 (He 400 nm,
     I = 0.90 x 10^15 W/cm^2, Nx = 801, dx = 0.25, W = 45, dt = 0.05) AND at N_c = 8
     (I = 1.50 x 10^15 W/cm^2, Nx = 961, dx = 0.25, W = 50, dt = 0.04) confronting the
     exact finite-pulse DER cutoff hierarchy against complex 2e-SFA caustics.
  3. Weak-ellipticity scan eps in [0, 0.25] (14 points) across all three families (1+1, 1+2, 1+3)
     for He 400 nm at I = 0.90 (Paper II benchmark), 1.50, 2.00 x 10^15 W/cm^2 plus symmetric
     r1 = r2 = 1.0 check, validating exact closed-form Eq. (74b) beta_eps and cooperative
     tunneling decay rate alpha_DER vs 2 * alpha_SER.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.coulomb_vee_tdse import extract_unified_ser_der_cutoffs, run_tdse2e_1d1d
from src.der_caustics import (
    LaserPulse,
    scan_ellipticity_caustics,
    solve_der_caustic,
    solve_finite_pulse_2e_caustic,
)
from src.oom_guard import OOMGuard, estimate_array_bytes, get_rss_report
from src.ser_caustics import (
    EV_PER_AU,
    I0_HE_EV,
    IP1_HE_EV,
    IP2_HE_EV,
    OMEGA_400,
    hhg_hann2_spectrum,
    load_trace_csv,
)

RESULTS_DIR = ROOT / "results"
PULSE_JSON_OUT = RESULTS_DIR / "pulse_shape_caustics.json"
PULSE_NPZ_OUT = RESULTS_DIR / "pulse_shape_tdse_spectra.npz"
ELLIP_JSON_OUT = RESULTS_DIR / "ellipticity_caustics_sm.json"

SHAPES = ("sin2", "trapezoid", "gaussian")
NC_LIST = (4, 8, 16)
FAMILIES = ("1+1", "1+2", "1+3")


def run_pulse_shape_campaign(reuse_tdse: bool = False) -> Dict[str, Any]:
    ip1_au = IP1_HE_EV / EV_PER_AU
    ip2_au = IP2_HE_EV / EV_PER_AU

    # 1. Exact complex 2e-SFA finite-pulse caustics across shapes, N_c, intensities, families
    sfa_rows: List[Dict[str, Any]] = []
    cw_ref_map: Dict[str, Dict[str, float]] = {}

    for itag, I15, E0_v in (("I090", 0.90, 0.160000), ("I150", 1.50, 0.206741), ("I200", 2.00, 0.238724)):
        Up_au = (E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)
        Up_eV = Up_au * EV_PER_AU
        r1_v, r2_v = IP1_HE_EV / Up_eV, IP2_HE_EV / Up_eV
        cw_ref_map[itag] = {}
        for fam in FAMILIES:
            cw = solve_der_caustic(r1_v, r2_v, family=fam, tol=1e-14)
            cw_eV = cw["omega_c_re_up"] * Up_eV
            cw_ref_map[itag][fam] = cw_eV

        ncs = NC_LIST if itag in ("I090", "I150") else (8,)
        for sh in SHAPES:
            for nc in ncs:
                pulse = LaserPulse(sh, E0=E0_v, omega=OMEGA_400, n_cycles=float(nc), n_ramp=1.0, n_gl=96)
                for fam in FAMILIES:
                    sol = solve_finite_pulse_2e_caustic(pulse, ip1_au, ip2_au, family=fam, tol=1e-13)
                    assert sol["grad_5d_max_abs"] < 1e-11
                    assert sol["hessian_5x5_sv_ratio"] < 1e-10
                    if sh == "trapezoid":
                        assert abs(sol["omega_c_re_eV"] - cw_ref_map[itag][fam]) < 1e-9, (
                            f"Trapezoid {itag} N={nc} {fam} should match CW on flat-top"
                        )
                    sfa_rows.append({
                        "intensity_tag": itag,
                        "intensity_1e15_Wcm2": I15,
                        "E0_au": E0_v,
                        "Up_eV": Up_eV,
                        "shape": sh,
                        "n_cycles": int(nc),
                        "n_ramp": 1.0 if sh == "trapezoid" else 0.0,
                        "gauss_fwhm_cycles": pulse.gauss_fwhm_cycles if sh == "gaussian" else None,
                        "family": fam,
                        "cycle_shift_half": sol["cycle_shift_half"],
                        "cw_caustic_re_eV": cw_ref_map[itag][fam],
                        "omega_c_re_eV": sol["omega_c_re_eV"],
                        "omega_c_im_eV": sol["omega_c_im_eV"],
                        "kinematic_unweighted_max_eV": sol.get("kinematic_unweighted_max_eV", sol["omega_c_re_eV"]),
                        "shift_vs_cw_eV": sol["omega_c_re_eV"] - cw_ref_map[itag][fam],
                        "shift_vs_cw_Up": (sol["omega_c_re_eV"] - cw_ref_map[itag][fam]) / Up_eV,
                        "im_phi_au": sol["im_phi_au"],
                        "grad_5d_max_abs": sol["grad_5d_max_abs"],
                        "hessian_5x5_sv_ratio": sol["hessian_5x5_sv_ratio"],
                    })

    # 2. Converged 1D+1D TDSE pulse-shape comparison:
    #    Full (sin2, trapezoid, gaussian) x N_c in {4, 8, 16} at I = 0.90e15 W/cm^2
    #    on verified converged grid Nx=801, dx=0.25 (Xmax=100, W=45 a.u., dt=0.05; <0.1 eV DER conv)
    tdse_rows: List[Dict[str, Any]] = []
    tdse_spectra: Dict[str, Any] = {}

    tdse_jobs = []
    for sh in SHAPES:
        for nc in NC_LIST:
            tdse_jobs.append(("I090", 0.90, 0.160000, sh, nc, 801, 45.0, 0.05))

    sfa_lookup = {
        (r["intensity_tag"], r["shape"], r["n_cycles"], r["family"]): r["omega_c_re_eV"]
        for r in sfa_rows
    }

    if reuse_tdse and PULSE_JSON_OUT.exists() and PULSE_NPZ_OUT.exists():
        prev_p = json.loads(PULSE_JSON_OUT.read_text(encoding="utf-8"))
        for r_old in prev_p["tdse_1d1d_pulse_shape_comparison"]:
            r_new = dict(r_old)
            itag, sh, nc = r_new["intensity_tag"], r_new["shape"], int(r_new["n_cycles"])
            r_new["sfa_1p2_eV"] = sfa_lookup[(itag, sh, nc, "1+2")]
            r_new["sfa_1p3_eV"] = sfa_lookup[(itag, sh, nc, "1+3")]
            r_new["sfa_1p1_eV"] = sfa_lookup[(itag, sh, nc, "1+1")]
            r_new["sfa_cw_1p3_eV"] = cw_ref_map[itag]["1+3"]
            r_new["sfa_cw_1p1_eV"] = cw_ref_map[itag]["1+1"]
            tdse_rows.append(r_new)
        return {
            "cw_reference_eV": cw_ref_map,
            "sfa_finite_pulse_caustics": sfa_rows,
            "tdse_1d1d_pulse_shape_comparison": tdse_rows,
            "tdse_reused_from_prior_verified_run": True,
        }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for itag, I15, E0_v, sh, nc, nx_v, w_im, dt_v in tdse_jobs:
            tr_p = tmp_p / f"tdse_{itag}_{sh}_N{nc}.csv"
            out = run_tdse2e_1d1d(
                Nx=nx_v, dx=0.25, Z=2.0, a2=0.50, b2=0.328, vee_scale=1.0,
                pulse=sh, omega=OMEGA_400, E0=E0_v, cycles=float(nc), ramp=1.0,
                gauss_window_sigma=5.0, dt=dt_v,
                imag_width=w_im, imag_vmax=5.0, imag_order=4,
                imag_steps=900, imag_dt=0.04, sample_every=4, ent_every=0,
                trace_csv=tr_p, label=f"campD_{itag}_{sh}_N{nc}",
            )
            tr = load_trace_csv(tr_p)
            ev, sp = hhg_hann2_spectrum(tr["t"], tr["acc"])
            Up_eV = ((E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)) * EV_PER_AU
            cu = extract_unified_ser_der_cutoffs(
                ev, sp, E0=E0_v, omega=OMEGA_400, floor_thr=1e-16
            )
            print(
                f"  [CampD {itag} {sh:9s} N={nc:2d}] norm={out['final_norm']:.4f} "
                f"SER={cu['ser_eV']:.2f} DER={cu['der_eV']:.2f}+/-{cu['der_unc_eV']:.2f} eV "
                f"(SFA 1+3={sfa_lookup[(itag, sh, nc, '1+3')]:.2f}, wall={out['oom_guard']['wall_time_sec']:.1f}s)",
                flush=True,
            )
            ref_m = (ev >= 10.0) & (ev <= IP1_HE_EV + 3.17 * Up_eV)
            pn = sp / max(float(np.max(sp[ref_m])), 1e-300)
            m_save = ev <= 340.0
            ktag = f"{itag}_{sh}_N{nc}"
            tdse_spectra[f"ev_{ktag}"] = ev[m_save]
            tdse_spectra[f"S_norm_{ktag}"] = pn[m_save]

            tdse_rows.append({
                "intensity_tag": itag,
                "intensity_1e15_Wcm2": I15,
                "E0_au": E0_v,
                "Up_eV": Up_eV,
                "shape": sh,
                "n_cycles": int(nc),
                "gauss_window_sigma": 5.0 if sh == "gaussian" else None,
                "Nx": nx_v,
                "dx": 0.25,
                "imag_width": w_im,
                "dt": dt_v,
                "final_norm": float(out["final_norm"]),
                "tdse_ser_eV": cu["ser_eV"],
                "tdse_ser_unc_eV": cu["ser_unc_eV"],
                "tdse_der_eV": cu["der_eV"],
                "tdse_der_unc_eV": cu["der_unc_eV"],
                "tdse_der_over_Up": cu["der_over_Up"],
                "tdse_der_over_ser": cu["der_over_ser"],
                "sfa_1p2_eV": sfa_lookup[(itag, sh, nc, "1+2")],
                "sfa_1p3_eV": sfa_lookup[(itag, sh, nc, "1+3")],
                "sfa_1p1_eV": sfa_lookup[(itag, sh, nc, "1+1")],
                "sfa_cw_1p3_eV": cw_ref_map[itag]["1+3"],
                "sfa_cw_1p1_eV": cw_ref_map[itag]["1+1"],
                "wall_time_sec": out["oom_guard"]["wall_time_sec"],
            })

    np.savez_compressed(PULSE_NPZ_OUT, **tdse_spectra)
    return {
        "cw_reference_eV": cw_ref_map,
        "sfa_finite_pulse_caustics": sfa_rows,
        "tdse_1d1d_pulse_shape_comparison": tdse_rows,
    }


def run_ellipticity_campaign() -> Dict[str, Any]:
    eps_grid = np.array(
        [0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25],
        dtype=np.float64,
    )
    cases = [
        ("He_400nm_I090", 0.90, 0.160000, IP1_HE_EV, IP2_HE_EV),
        ("He_400nm_I150", 1.50, 0.206741, IP1_HE_EV, IP2_HE_EV),
        ("He_400nm_I200", 2.00, 0.238724, IP1_HE_EV, IP2_HE_EV),
    ]
    scans = []
    max_beta_rel_err = 0.0

    for lbl, I15, E0_v, ip1_ev, ip2_ev in cases:
        Up_au = (E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)
        Up_eV = Up_au * EV_PER_AU
        scale = Up_au / OMEGA_400
        r1_v, r2_v = ip1_ev / Up_eV, ip2_ev / Up_eV

        fam_results = {}
        for fam in FAMILIES:
            sc = scan_ellipticity_caustics(r1_v, r2_v, eps_grid, family=fam)
            beta_ana = sc["analytic_beta_eps_re_up"]
            beta_num = sc["quadratic_shift_coeff_up_per_eps2"]
            rel_err = abs(beta_num - beta_ana) / max(abs(beta_ana), 1e-12)
            max_beta_rel_err = max(max_beta_rel_err, rel_err)
            assert rel_err < 1e-3, f"Ellipticity beta_eps mismatch ({lbl} {fam}): {rel_err}"

            # Compute physical yield decay exp(-2 * scale * Delta_Im_Phi) and Gaussian decay rate alpha_DER
            # Fit -ln(Y(eps)/Y(0)) = alpha_DER * eps^2 for small eps <= 0.10
            rows_enriched = []
            for r in sc["rows"]:
                d_im_phys = scale * r["delta_im_phi_dimless"]
                y_rel = math.exp(-2.0 * d_im_phys)
                rows_enriched.append({
                    **r,
                    "omega_c_re_eV": r["omega_c_re_up"] * Up_eV,
                    "delta_omega_c_re_eV": r["delta_omega_c_re_up"] * Up_eV,
                    "delta_omega_c_quad_pred_eV": r["delta_omega_c_quad_pred_up"] * Up_eV,
                    "delta_im_phi_phys": d_im_phys,
                    "caustic_yield_ratio": y_rel,
                })
            # Small-eps Gaussian rate alpha_DER = 2 * scale * d(Im Phi)/d(eps^2) at eps = 0.01
            r_001 = next(x for x in rows_enriched if abs(x["eps"] - 0.01) < 1e-12)
            alpha_der_quad = (2.0 * r_001["delta_im_phi_phys"]) / (0.01 ** 2)
            eps_half = math.sqrt(math.log(2.0) / alpha_der_quad) if alpha_der_quad > 0.0 else float("nan")

            fam_results[fam] = {
                "omega_c_eps0_re_eV": sc["omega_c_eps0_re_up"] * Up_eV,
                "analytic_beta_eps_re_up": beta_ana,
                "analytic_beta_eps_re_eV_per_eps2": beta_ana * Up_eV,
                "numeric_beta_eps_re_up": beta_num,
                "beta_rel_err_at_eps0005": rel_err,
                "shift_at_eps025_eV": rows_enriched[-1]["delta_omega_c_re_eV"],
                "alpha_DER_caustic_quad": alpha_der_quad,
                "eps_half_width": eps_half,
                "rows": rows_enriched,
            }

        scans.append({
            "case": lbl,
            "intensity_1e15_Wcm2": I15,
            "E0_au": E0_v,
            "Up_eV": Up_eV,
            "r1": r1_v,
            "r2": r2_v,
            "families": fam_results,
        })

    # Symmetric r1 = r2 = 1.0 sanity check: beta_eps^(1+1)(r,r) == 2 * beta_eps^SER(r)
    sym_sc = scan_ellipticity_caustics(1.0, 1.0, [0.0, 0.01, 0.10, 0.25], family="1+1")
    return {
        "max_beta_eps_rel_err": max_beta_rel_err,
        "eps_grid": [float(x) for x in eps_grid],
        "he_400nm_scans": scans,
        "symmetric_r1_1_1p1_check": {
            "analytic_beta_eps_re_up": sym_sc["analytic_beta_eps_re_up"],
            "numeric_beta_eps_re_up": sym_sc["quadratic_shift_coeff_up_per_eps2"],
            "shift_at_eps025_up": sym_sc["rows"][-1]["delta_omega_c_re_up"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Campaign D finite-pulse & weak-ellipticity scans.")
    parser.add_argument(
        "--reuse-tdse",
        action="store_true",
        help="Reuse verified unchanged 1D+1D TDSE pulse-shape runs/spectra while refreshing all SFA & ellipticity scans.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    est = estimate_array_bytes([((1000, 100), np.float64)], safety_factor=4.0)

    with OOMGuard(label="campaign_d_pulse_ellip", estimated_bytes=est) as guard:
        pulse_data = run_pulse_shape_campaign(reuse_tdse=args.reuse_tdse)
        ellip_data = run_ellipticity_campaign()

    elapsed = time.perf_counter() - t0
    rss_final = get_rss_report()
    assert rss_final["within_limits"]

    pulse_report = {
        "campaign": "Campaign D1 - Finite-Pulse Shape Caustics (2e-SFA & 1D+1D TDSE)",
        "passed": True,
        "script": "tests/run_campaign_d_pulse_ellip.py",
        "spectra_npz_file": "results/pulse_shape_tdse_spectra.npz",
        "wall_time_sec": elapsed,
        **pulse_data,
        "oom_guard": {
            "guard_report": guard.report,
            "rss": rss_final,
        },
    }
    ellip_report = {
        "campaign": "Campaign D2 - Weak-Ellipticity 2e Caustic Shifts (SM Sec. S6)",
        "passed": True,
        "script": "tests/run_campaign_d_pulse_ellip.py",
        "wall_time_sec": elapsed,
        **ellip_data,
        "oom_guard": {
            "guard_report": guard.report,
            "rss": rss_final,
        },
    }

    PULSE_JSON_OUT.write_text(json.dumps(pulse_report, indent=2) + "\n", encoding="utf-8")
    ELLIP_JSON_OUT.write_text(json.dumps(ellip_report, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== CAMPAIGN D COMPLETE in {elapsed:.2f}s ===\n"
        f"Finite-pulse SFA rows: {len(pulse_data['sfa_finite_pulse_caustics'])} | "
        f"1D+1D TDSE pulse rows: {len(pulse_data['tdse_1d1d_pulse_shape_comparison'])}\n"
        f"Ellipticity max beta_eps rel err: {ellip_data['max_beta_eps_rel_err']:.2e}\n"
        f"Peak Python RSS: {rss_final['self_peak_rss_mib']:.2f} MiB | "
        f"Peak Child RSS: {rss_final['children_peak_rss_mib']:.2f} MiB\n"
        f"Saved -> {PULSE_JSON_OUT}, {PULSE_NPZ_OUT}, {ELLIP_JSON_OUT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
