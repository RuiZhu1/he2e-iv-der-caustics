#!/usr/bin/env python3
"""
Phase 1 — Campaign A: Universal (r1, eta) Caustic Maps & Real Atomic Species Survey
===================================================================================
Produces:
  - results/caustic_universal_maps.npz   (full 2D complex/real grids for 1+1, 1+2, 1+3)
  - results/caustic_universal_maps.json  (summaries, canonical F1/F2, species tables, RSS log)

Covers:
  1. Universal 2D homotopy maps across r1 in [0.05, 3.0] (33 pts) x eta in [1.0, 3.0] (21 pts)
     for all three simultaneous-return families (1+1, 1+2, 1+3).
  2. Canonical path-averaged marginal decomposition (F1, F2, F_eff) (notes/theory.md Eq. 43)
     and Two-Airy Desynchronization Theorem accuracy (Eq. 61) across (r1, eta).
  3. Real atomic species maps: He, Ne, Ar, Be, Mg across lambda = 400, 600, 800 nm
     (both physically realistic per-species intensity triads and matched r1 = 0.5, 1.0 slices),
     recording exact 1+1, 1+2, 1+3 caustics, F1, F2, F_eff, Airy scale Delta_Airy, and alpha_I.

All calculations run strictly inside src/oom_guard.py.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.der_caustics import (
    SPECIES_DB_EV,
    compute_canonical_F1_F2,
    compute_dipole_phase_alpha_I,
    omega_au_from_wavelength_nm,
    solve_der_caustic,
    solve_der_classical_cutoff,
    sweep_universal_caustic_map,
    two_airy_desynchronization_prediction,
)
from src.oom_guard import OOMGuard, estimate_array_bytes, get_rss_report
from src.ser_caustics import EV_PER_AU, I_AU_WCM2

RESULTS_DIR = ROOT / "results"
NPZ_OUT = RESULTS_DIR / "caustic_universal_maps.npz"
JSON_OUT = RESULTS_DIR / "caustic_universal_maps.json"

# Physically realistic strong-field intensity grids per species (in 10^15 W/cm^2),
# spanning sub-BSI to near-BSI regimes across 400, 600, 800 nm.
SPECIES_INTENSITIES_1E15: Dict[str, List[float]] = {
    "He": [0.90, 1.50, 2.00, 2.25],
    "Ne": [0.50, 1.00, 1.50],
    "Ar": [0.15, 0.30, 0.60],
    "Be": [0.02, 0.05, 0.10],
    "Mg": [0.01, 0.03, 0.06],
}
WAVELENGTHS_NM = [400.0, 600.0, 800.0]
FAMILIES = ("1+1", "1+2", "1+3")


def main() -> int:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    r1_grid = np.unique(
        np.concatenate([
            np.geomspace(0.05, 0.50, 13),
            np.linspace(0.50, 3.00, 21),
        ])
    )
    eta_grid = np.linspace(1.0, 3.0, 21)

    est = estimate_array_bytes(
        [((len(r1_grid), len(eta_grid), 12), np.complex128)],
        safety_factor=4.0,
    )

    npz_payload: Dict[str, Any] = {
        "r1_grid": r1_grid,
        "eta_grid": eta_grid,
    }
    classical_summary: Dict[str, Any] = {}
    map_summary: Dict[str, Any] = {}
    canonical_subgrid_rows: List[Dict[str, Any]] = []
    desync_summary: Dict[str, Any] = {}

    with OOMGuard(label="campaign_a_universal_maps", estimated_bytes=est) as guard:
        # 1. Universal 2D maps for 1+1, 1+2, 1+3
        for fam in FAMILIES:
            cl = solve_der_classical_cutoff(family=fam, tol=1e-14)
            classical_summary[fam] = cl

            mp = sweep_universal_caustic_map(r1_grid, eta_grid, family=fam, tol=1e-14)
            assert mp["max_grad_5d"] < 1e-12, f"5D grad too large on {fam}: {mp['max_grad_5d']}"
            assert mp["max_hessian_5x5_sv_ratio"] < 1e-12, f"5x5 sv ratio too large on {fam}"

            tag = fam.replace("+", "p")
            npz_payload[f"omega_c_up_{tag}"] = mp["omega_c_up"]
            npz_payload[f"F_eff_{tag}"] = mp["F_eff"]
            npz_payload[f"dReOm_dr1_{tag}"] = mp["dReOm_dr1"]
            npz_payload[f"dReOm_dr2_{tag}"] = mp["dReOm_dr2"]
            npz_payload[f"alpha_1_{tag}"] = mp["alpha_1"]
            npz_payload[f"alpha_2_{tag}"] = mp["alpha_2"]
            npz_payload[f"alpha_r_{tag}"] = mp["alpha_r"]
            npz_payload[f"im_phi_dimless_{tag}"] = mp["im_phi_dimless"]

            # Verify Two-Airy Desynchronization accuracy across a representative subgrid
            desync_errs = []
            desync_deficits = []
            for r1_d in (0.10, 0.50, 1.00, 2.00):
                for eta_d in (1.0, 1.5, 2.0, 2.21324, 3.0):
                    dp = two_airy_desynchronization_prediction(r1_d, r1_d * eta_d, family=fam)
                    desync_errs.append(dp["desync_abs_err_up"])
                    desync_deficits.append(dp["desync_deficit_exact_up"])
            desync_summary[fam] = {
                "max_desync_abs_err_up": float(max(desync_errs)),
                "median_desync_abs_err_up": float(np.median(desync_errs)),
                "max_desync_deficit_up": float(max(desync_deficits)),
            }

            map_summary[fam] = {
                "kappa_classical_up": cl["kappa_up"],
                "F1_zero_analytic": cl["F1_zero_analytic"],
                "F2_zero_analytic": cl["F2_zero_analytic"],
                "F_eff_eta1_zero_analytic": cl["F_eff_eta1_zero_analytic"],
                "F_eff_min": float(np.min(mp["F_eff"])),
                "F_eff_max": float(np.max(mp["F_eff"])),
                "F_eff_at_r005_eta1": float(mp["F_eff"][0, 0]),
                "F_eff_at_r005_eta3": float(mp["F_eff"][0, -1]),
                "F_eff_at_r1_eta1": float(mp["F_eff"][int(np.argmin(np.abs(r1_grid - 1.0))), 0]),
                "F_eff_at_r1_eta2": float(mp["F_eff"][int(np.argmin(np.abs(r1_grid - 1.0))), int(np.argmin(np.abs(eta_grid - 2.0)))]),
                "F_eff_at_r3_eta3": float(mp["F_eff"][-1, -1]),
                "max_grad_5d": mp["max_grad_5d"],
                "max_hessian_5x5_sv_ratio": mp["max_hessian_5x5_sv_ratio"],
            }

        # Confirm strict ordering F_eff^(1+1) > F_eff^(1+3) > F_eff^(1+2) across the entire (r1, eta) domain
        fe11 = npz_payload["F_eff_1p1"]
        fe13 = npz_payload["F_eff_1p3"]
        fe12 = npz_payload["F_eff_1p2"]
        ordering_11_gt_13_all = bool(np.all(fe11 > fe13))
        ordering_13_gt_12_all = bool(np.all(fe13 > fe12))
        assert ordering_11_gt_13_all and ordering_13_gt_12_all, "Expected F_eff(1+1) > F_eff(1+3) > F_eff(1+2) everywhere!"

        # 2. Canonical path-averaged (F1, F2, F_eff) decomposition (Eq. 43) on representative (r1, eta) slices
        max_canonical_id_err = 0.0
        for fam in FAMILIES:
            for r1_s in (0.05, 0.25, 0.50, 1.00, 2.00, 3.00):
                for eta_s in (1.0, 1.5, 2.0, 2.21324, 3.0):
                    r2_s = r1_s * eta_s
                    cf = compute_canonical_F1_F2(r1_s, r2_s, family=fam, n_gl=24)
                    max_canonical_id_err = max(max_canonical_id_err, cf["identity_abs_err_up"])
                    assert cf["identity_abs_err_up"] < 1e-11
                    canonical_subgrid_rows.append({
                        "family": fam,
                        "r1": r1_s,
                        "eta": eta_s,
                        "r2": r2_s,
                        "F1": cf["F1"],
                        "F2": cf["F2"],
                        "F_eff": cf["F_eff"],
                        "identity_abs_err_up": cf["identity_abs_err_up"],
                    })

        # 3. Real atomic species survey: He, Ne, Ar, Be, Mg across lambda = 400, 600, 800 nm
        species_rows: List[Dict[str, Any]] = []
        species_matched_r1_rows: List[Dict[str, Any]] = []

        for sp_name, (ip1_ev, ip2_ev) in SPECIES_DB_EV.items():
            eta_sp = ip2_ev / ip1_ev
            i0_ev = ip1_ev + ip2_ev
            for wl_nm in WAVELENGTHS_NM:
                w_au = omega_au_from_wavelength_nm(wl_nm)
                for I_15 in SPECIES_INTENSITIES_1E15[sp_name]:
                    I_wcm2 = I_15 * 1e15
                    E0_au = math.sqrt(I_wcm2 / I_AU_WCM2)
                    Up_au = (E0_au * E0_au) / (4.0 * w_au * w_au)
                    Up_eV = Up_au * EV_PER_AU
                    r1_v = ip1_ev / Up_eV
                    r2_v = ip2_ev / Up_eV

                    fam_data: Dict[str, Any] = {}
                    for fam in FAMILIES:
                        sol = solve_der_caustic(r1_v, r2_v, family=fam, tol=1e-14)
                        cf = compute_canonical_F1_F2(r1_v, r2_v, family=fam, n_gl=24)
                        delta_airy_eV = abs((w_au ** (2.0 / 3.0)) * (Up_au ** (1.0 / 3.0)) * sol["c_airy_dimless"]) * EV_PER_AU
                        # Dipole-phase slope alpha_I at 0.90 of caustic kinetic energy (plateau/near-cutoff short branch)
                        om_probe_eV = i0_ev + 0.85 * (sol["omega_c_re_up"] * Up_eV - i0_ev)
                        try:
                            a_info = compute_dipole_phase_alpha_I(
                                I_wcm2=I_wcm2,
                                omega_ev=om_probe_eV,
                                omega_laser_au=w_au,
                                Ip1_ev=ip1_ev,
                                Ip2_ev=ip2_ev,
                                family=fam,
                                branch="short",
                                fd_check=False,
                            )
                            alpha_short_1e13 = a_info["alpha_I_1e13_cm2_per_W"]
                        except Exception:
                            alpha_short_1e13 = float("nan")

                        fam_data[fam] = {
                            "classical_eV": sol["kappa_classical_up"] * Up_eV + i0_ev,
                            "caustic_re_eV": sol["omega_c_re_up"] * Up_eV,
                            "caustic_im_eV": sol["omega_c_im_up"] * Up_eV,
                            "quantum_extension_eV": sol["omega_c_re_up"] * Up_eV - (sol["kappa_classical_up"] * Up_eV + i0_ev),
                            "F1": cf["F1"],
                            "F2": cf["F2"],
                            "F_eff": cf["F_eff"],
                            "delta_airy_eV": float(delta_airy_eV),
                            "im_phi_phys": float((Up_au / w_au) * sol["im_phi_c_dimless"]),
                            "alpha_I_short_85pct_1e13": alpha_short_1e13,
                            "grad_5d_max_abs": sol["grad_5d_max_abs"],
                            "hessian_5x5_sv_ratio": sol["hessian_5x5_sv_ratio"],
                        }

                    species_rows.append({
                        "species": sp_name,
                        "Ip1_eV": ip1_ev,
                        "Ip2_eV": ip2_ev,
                        "I0_eV": i0_ev,
                        "eta": eta_sp,
                        "wavelength_nm": wl_nm,
                        "omega_au": w_au,
                        "intensity_1e15_Wcm2": I_15,
                        "E0_au": E0_au,
                        "Up_eV": Up_eV,
                        "r1": r1_v,
                        "r2": r2_v,
                        "keldysh_gamma1": math.sqrt(0.5 * r1_v),
                        "families": fam_data,
                    })

                # Matched r1 = 0.50 and r1 = 1.00 across all 5 species & 3 wavelengths
                for r1_target in (0.50, 1.00):
                    Up_eV = ip1_ev / r1_target
                    Up_au = Up_eV / EV_PER_AU
                    E0_au = 2.0 * w_au * math.sqrt(Up_au)
                    I_15 = (E0_au * E0_au * I_AU_WCM2) / 1e15
                    r2_v = r1_target * eta_sp
                    f_block = {}
                    for fam in FAMILIES:
                        sol = solve_der_caustic(r1_target, r2_v, family=fam, tol=1e-14)
                        cf = compute_canonical_F1_F2(r1_target, r2_v, family=fam, n_gl=24)
                        delta_airy_eV = abs((w_au ** (2.0 / 3.0)) * (Up_au ** (1.0 / 3.0)) * sol["c_airy_dimless"]) * EV_PER_AU
                        f_block[fam] = {
                            "caustic_re_eV": sol["omega_c_re_up"] * Up_eV,
                            "classical_eV": sol["kappa_classical_up"] * Up_eV + i0_ev,
                            "F1": cf["F1"],
                            "F2": cf["F2"],
                            "F_eff": cf["F_eff"],
                            "delta_airy_eV": float(delta_airy_eV),
                        }
                    species_matched_r1_rows.append({
                        "species": sp_name,
                        "eta": eta_sp,
                        "wavelength_nm": wl_nm,
                        "r1_target": r1_target,
                        "r2": r2_v,
                        "Up_eV": Up_eV,
                        "intensity_1e15_Wcm2": I_15,
                        "families": f_block,
                    })

    np.savez_compressed(NPZ_OUT, **npz_payload)
    elapsed = time.perf_counter() - t0
    rss_final = get_rss_report()
    assert rss_final["within_limits"]

    report = {
        "campaign": "Campaign A - Universal (r1, eta) & Real Atomic Species Caustic Maps",
        "passed": True,
        "script": "tests/run_campaign_a_universal_maps.py",
        "npz_file": "results/caustic_universal_maps.npz",
        "wall_time_sec": elapsed,
        "grid_parameters": {
            "r1_min": float(r1_grid[0]),
            "r1_max": float(r1_grid[-1]),
            "n_r1": int(len(r1_grid)),
            "eta_min": float(eta_grid[0]),
            "eta_max": float(eta_grid[-1]),
            "n_eta": int(len(eta_grid)),
            "families": list(FAMILIES),
            "species": list(SPECIES_DB_EV.keys()),
            "wavelengths_nm": WAVELENGTHS_NM,
        },
        "global_invariants": {
            "ordering_F_eff_1p1_gt_1p3_gt_1p2_everywhere": ordering_11_gt_13_all and ordering_13_gt_12_all,
            "max_canonical_F1_F2_identity_err_up": max_canonical_id_err,
        },
        "classical_limits": classical_summary,
        "universal_map_summary": map_summary,
        "two_airy_desync_summary": desync_summary,
        "canonical_F1_F2_subgrid": canonical_subgrid_rows,
        "species_survey": species_rows,
        "species_matched_r1_survey": species_matched_r1_rows,
        "oom_guard": {
            "guard_report": guard.report,
            "rss": rss_final,
        },
    }
    JSON_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== CAMPAIGN A COMPLETE in {elapsed:.2f}s ===\n"
        f"Grid: {len(r1_grid)}x{len(eta_grid)} x 3 families | Species rows: {len(species_rows)} + {len(species_matched_r1_rows)} matched-r1\n"
        f"Ordering F_eff(1+1)>F_eff(1+3)>F_eff(1+2): {ordering_11_gt_13_all and ordering_13_gt_12_all} | "
        f"max canonical id err: {max_canonical_id_err:.2e}\n"
        f"Peak Python RSS: {rss_final['self_peak_rss_mib']:.2f} MiB | Saved -> {NPZ_OUT}, {JSON_OUT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
