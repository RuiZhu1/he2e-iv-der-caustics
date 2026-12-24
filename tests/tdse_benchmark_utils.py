#!/usr/bin/env python3
"""
Read-only loaders and standardized HHG spectral / cutoff extraction utilities
for Project 4 (`he2e-iv-der-caustics`) verification against verified Paper I
LineShine 3D+3D / 3D SAE / 1D+1D TDSE benchmarks in `legacy_code/`.

Exact conventions match `legacy_code/p1_audit_layer2.py` and
`legacy_code/p1_audit_swarm_numerics.py` (atomic units: hbar = m_e = e = 1).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LEGACY_BENCH = ROOT / "legacy_code" / "p1_lineshine_3d_benchmarks"

EV_PER_AU = 27.211386245988
I_AU_WCM2 = 3.5094452e16
OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
IP1_HE_EV = 24.5874
IP2_HE_EV = 54.4178
I0_HE_EV = IP1_HE_EV + IP2_HE_EV

# Verified 3D Tong-Lin SAE He (qprop1e, dim=34, dr=0.16, dt=0.01, 8-cycle sin^2 400 nm)
LEGACY_3D_SAE_SPECS: List[Dict[str, Any]] = [
    {
        "label": "3D_SAE_I090",
        "intensity_1e15": 0.90,
        "E0_au": 0.160000,
        "omega_au": OMEGA_400,
        "csv": LEGACY_BENCH / "step3_3dhe_clean" / "he3d_sae_I090.csv",
        "json": LEGACY_BENCH / "step3_3dhe_clean" / "he3d_sae_I090.json",
    },
    {
        "label": "3D_SAE_I150",
        "intensity_1e15": 1.50,
        "E0_au": 0.206741,
        "omega_au": OMEGA_400,
        "csv": LEGACY_BENCH / "step3_3dhe_highI" / "he3d_sae_I150.csv",
        "json": LEGACY_BENCH / "step3_3dhe_highI" / "he3d_sae_I150.json",
    },
    {
        "label": "3D_SAE_I200",
        "intensity_1e15": 2.00,
        "E0_au": 0.238724,
        "omega_au": OMEGA_400,
        "csv": LEGACY_BENCH / "step3_3dhe_I200" / "he3d_sae_I200.csv",
        "json": LEGACY_BENCH / "step3_3dhe_I200" / "he3d_sae_I200.json",
    },
]

# Verified 3D+3D Full Helium LineShine benchmarks (8-cycle sin^2 400 nm)
LEGACY_3D_FULL_SPECS: List[Dict[str, Any]] = [
    {
        "label": "3D_52ch_I090",
        "intensity_1e15": 0.90,
        "E0_au": 0.160000,
        "n_chan": 52,
        "csv": LEGACY_BENCH / "step3_3dhe_clean" / "he3d_52ch_I090_full.csv",
        "json": LEGACY_BENCH / "step3_3dhe_clean" / "he3d_52ch_I090_full.json",
    },
    {
        "label": "3D_88ch_I090",
        "intensity_1e15": 0.90,
        "E0_au": 0.160000,
        "n_chan": 88,
        "csv": LEGACY_BENCH / "step3_3dhe_conv" / "he3d_88ch_I090_full.csv",
        "json": LEGACY_BENCH / "step3_3dhe_conv" / "he3d_88ch_I090_full.json",
    },
    {
        "label": "3D_52ch_I150",
        "intensity_1e15": 1.50,
        "E0_au": 0.206741,
        "n_chan": 52,
        "csv": LEGACY_BENCH / "step3_3dhe_highI" / "he3d_52ch_I150_full.csv",
        "json": LEGACY_BENCH / "step3_3dhe_highI" / "he3d_52ch_I150_full.json",
    },
    {
        "label": "3D_88ch_I150",
        "intensity_1e15": 1.50,
        "E0_au": 0.206741,
        "n_chan": 88,
        "csv": LEGACY_BENCH / "step3_3dhe_conv" / "he3d_88ch_I150_full.csv",
        "json": LEGACY_BENCH / "step3_3dhe_conv" / "he3d_88ch_I150_full.json",
    },
    {
        "label": "3D_52ch_I200",
        "intensity_1e15": 2.00,
        "E0_au": 0.238724,
        "n_chan": 52,
        "csv": LEGACY_BENCH / "step3_3dhe_I200" / "he3d_52ch_I200_full.csv",
        "json": LEGACY_BENCH / "step3_3dhe_I200" / "he3d_52ch_I200_full.json",
    },
]


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_trace_csv(path: Path) -> Dict[str, np.ndarray]:
    """Load TDSE trace CSV, dropping any final fractional time step."""
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) > 3:
        t0, t1 = float(rows[0]["t"]), float(rows[1]["t"])
        tm2, tm1 = float(rows[-2]["t"]), float(rows[-1]["t"])
        if (tm1 - tm2) < 0.9 * (t1 - t0):
            rows = rows[:-1]
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0]}


def hhg_hann2_spectrum(t: np.ndarray, acc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Hann^2 (sin^4) windowed dipole-acceleration HHG spectrum |a(Omega)|^2."""
    dt = float(t[1] - t[0])
    w = np.hanning(len(acc)) ** 2
    y = (acc - float(np.mean(acc))) * w
    nfft = 1 << (len(acc) * 4 - 1).bit_length()
    sp = np.abs(np.fft.rfft(y, n=nfft)) ** 2
    ev = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt) * EV_PER_AU
    return ev, sp


def smooth_gaussian_linear(ev: np.ndarray, sp: np.ndarray, sigma_ev: float = 2.0) -> np.ndarray:
    """Linear-power Gaussian smoothing preserving harmonic plateau envelope."""
    de = float(ev[1] - ev[0])
    half = max(1, int(round(3.5 * sigma_ev / de)))
    x = np.arange(-half, half + 1, dtype=np.float64) * de
    k = np.exp(-0.5 * (x / sigma_ev) ** 2)
    k /= np.sum(k)
    return np.convolve(np.maximum(sp, 1e-30), k, mode="same")


def two_line_knee(
    ev: np.ndarray,
    log_s: np.ndarray,
    e_min: float,
    e_max: float,
    n_knots: int = 160,
    min_slope_drop: float = 0.020,
) -> float:
    """Continuous piecewise-linear two-line breakpoint knee in log10(S) vs photon energy."""
    m = (ev >= e_min) & (ev <= e_max)
    x, y = ev[m], log_s[m]
    if len(x) < 12:
        return float("nan")
    best_sse = 1e99
    best_ek = float("nan")
    knots = np.linspace(e_min + 0.12 * (e_max - e_min), e_max - 0.15 * (e_max - e_min), n_knots)
    for ek in knots:
        u1 = np.minimum(x - ek, 0.0)
        u2 = np.maximum(x - ek, 0.0)
        X = np.column_stack([np.ones_like(x), u1, u2])
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        if coef[2] >= coef[1] - min_slope_drop:
            continue
        sse = float(np.sum((y - X @ coef) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_ek = float(ek)
    return best_ek


def extract_ser_cutoff_from_spectrum(
    ev: np.ndarray,
    sp: np.ndarray,
    Up_ev: float,
    Ip_ev: float,
    e_upper_cap: float | None = None,
) -> Dict[str, float]:
    """Extract standardized piecewise-linear SER knee + uncertainty across smoothing/window grid."""
    ref_mask = (ev >= 10.0) & (ev <= Ip_ev + 3.17 * Up_ev)
    ref = float(np.max(sp[ref_mask]))
    pn = sp / max(ref, 1e-300)
    knees: List[float] = []
    hi = Ip_ev + 4.8 * Up_ev if e_upper_cap is None else min(Ip_ev + 4.8 * Up_ev, e_upper_cap)
    for sig in (1.5, 2.0, 2.5):
        env = smooth_gaussian_linear(ev, pn, sig)
        ls = np.log10(np.maximum(env, 1e-20))
        for d_lo in (-0.3, 0.0, 0.3):
            lo = Ip_ev + (1.0 + d_lo) * Up_ev
            ek = two_line_knee(ev, ls, lo, hi)
            if not math.isnan(ek):
                knees.append(ek)
    if not knees:
        return {"ser_knee_eV": float("nan"), "ser_knee_unc_eV": float("nan"), "n_fits": 0}
    mean_k = float(np.mean(knees))
    unc_k = float(max(np.std(knees), 0.5 * (np.max(knees) - np.min(knees)), 0.3))
    # Also compute -10 dB (0.10x) drop relative to plateau median [Ip+1.2Up, Ip+2.8Up]
    env2 = smooth_gaussian_linear(ev, pn, 2.0)
    plat_mask = (ev >= Ip_ev + 1.2 * Up_ev) & (ev <= Ip_ev + 2.8 * Up_ev)
    plat_med = float(np.median(env2[plat_mask]))
    post_mask = (ev >= Ip_ev + 2.8 * Up_ev) & (ev <= hi)
    e_10pct = float("nan")
    idx_drop = np.where(env2[post_mask] <= 0.10 * plat_med)[0]
    if len(idx_drop) > 0:
        e_10pct = float(ev[post_mask][idx_drop[0]])
    return {
        "ser_knee_eV": mean_k,
        "ser_knee_unc_eV": unc_k,
        "ser_10pct_drop_eV": e_10pct,
        "n_fits": len(knees),
    }


def load_legacy_1d_ser_summary() -> Dict[str, Dict[str, float]]:
    """Read verified 1D+1D soft-core He SER cutoffs from legacy Paper I summary JSON."""
    data = load_json(LEGACY_BENCH / "swarm_apl_cp_unified_summary.json")
    out: Dict[str, Dict[str, float]] = {}
    for key, val in data["cutoffs_unified"].items():
        if key.startswith("1D_"):
            out[key] = {
                "Up_eV": float(val["Up_eV"]),
                "ser_eV": float(val["ser_eV"]),
                "ser_unc_eV": float(val["ser_unc_eV"]),
                "der_eV": float(val["der_eV"]),
                "der_unc_eV": float(val["der_unc_eV"]),
                "der_over_Up": float(val["der_over_Up"]),
            }
    return out
