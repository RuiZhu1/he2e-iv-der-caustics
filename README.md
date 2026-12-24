# Project 4: Quantum-Orbit Caustics and the Generalized Two-Electron Lewenstein Cutoff Law (`he2e-iv-der-caustics`)

Semiclassical quantum-orbit caustic theory, four-branch catastrophe unfolding, beyond-Volkov eikonal Coulomb/$V_{ee}$ shifts, and finite-pulse envelope-shape caustic corrections for strong-field double-electron recombination (DER) — targeting ***Physical Review Letters* (PRL)** with a companion **Supplemental Material (SM)**.

## Key Verified Results
- **Exact 5D $\to$ 3D Schur-Complement Caustic Law:** $\det H_{5\times 5} = -\tau_1 \tau_2 v_{1,b} v_{2,b}\mathcal{C}_{2\mathrm{e}} = 0$, formally verified in Lean 4 (`32` theorems, `0 sorry`, `0` custom axioms).
- **Generalized Two-Electron Lewenstein Law:** $\mathrm{Re}\,\Omega_c^{(n_1+n_2)} = \kappa_{n_1+n_2} U_p + F_1^{(n_1+n_2)} I_{p1} + F_2^{(n_1+n_2)} I_{p2}$, with exact small-$r$ limits $F_j^{(n_1+n_2)}(0^+) = 1 + v_{j,r0}/(\tau_{j0} E_z(t_{j0}))$, universal hierarchy $F_{\mathrm{eff}}^{(1+1)} > F_{\mathrm{eff}}^{(1+3)} > F_{\mathrm{eff}}^{(1+2)}$ across all 693 $(r_1, \eta)$ grid points, and sub-unity $F_1^{(1+2)}(0^+) = 0.8835 < 1$.
- **Four-Branch Catastrophe Unfolding & Uniform Diffraction:** Unfolding from the degenerate $\eta = 1$ $A_2 \times A_2$ corner, Two-Airy Desynchronization Theorem (accurate to $5.4\times 10^{-5}\,U_p$), and uniform 2e CFU Airy matching direct 3D 2e-SFA to $0.43\%\text{--}1.77\%$.
- **TDSE & Pulse-Shape Confrontation:** Calibrated against converged 1D+1D soft-core TDSE ($\lambda_{ee}$ dial and $\sin^2$/trapezoidal/Gaussian pulses) and full-dimensional 3D+3D helium TDSE benchmarks ($I = 0.90\text{--}2.00 \times 10^{15}\,\mathrm{W/cm}^2$).
- **Deterministic Audit Status:** Layer 2 raw-to-LaTeX **`1,224/1,224 PASS`**, PRL Quality Gate **`70/70 PASS`** (`3,670 / 3,750` official APS PRL words, `0 Overfull \hbox`, `0.000 pt` panel drift), Lean 4 **`32/32 PASS`**, max combined RSS `208.8 MiB << 4,096 MiB`.

## Repository Architecture

| Directory | Role |
|---|---|
| `legacy_code/` | Read-only (`chmod -R a-w`) reference snapshot of verified Papers I & II solvers, DOIs, and LineShine 3D+3D helium benchmarks. |
| `notes/` | Complete analytical derivation (`notes/theory.md`, Eqs. 1–74). |
| `formal/` | Machine-checked Lean 4 algebraic & calculus identities (`formal/CausticProofs.lean`). |
| `src/` | Modular, OOM-guarded (`4.0 GiB` combined / `2.00 GiB` `prlimit --as`) SER/DER caustic, eikonal, and 1D+1D TDSE solvers (`oom_guard.py`, `ser_caustics.py`, `der_caustics.py`, `coulomb_vee_tdse.py`, `tdse2e_1d1d_p4.cpp`, `referee_r1_controls.py`). |
| `tests/` | Gate #1 SER recovery (`test_ser_benchmark.py`), convergence suite (`test_der_convergence.py`), and Campaigns A–D drivers. |
| `results/` | Machine-readable `.json`/`.npz`/`.csv` datasets, diagnostic plots, and signed-off `PHASE1_HANDOFF.md`. |
| `paper/` | REVTeX 4.2 PRL manuscript (`main.tex`/`main.pdf`, 7 pp.), Supplemental Material (`supplemental.tex`/`supplemental.pdf`, 13 pp.), vector figures (`figures/`), peer-review records (`review_round_1..3.md`, `response_round_1..2.md`), and `FINAL_CHECKLIST.md`. |
| `scripts/` | Deterministic publication gates (`audit_layer2_raw_to_latex.py`, `verify_prl_quality.py`). |

## Paper Figure & Table Reproducibility Map

| Manuscript Item | Data Driver(s) | Plotting / Build Script | Raw Data Artifact(s) |
|---|---|---|---|
| **Fig. 1** & **Table I(a)** (Universal maps & species) | `tests/run_campaign_a_universal_maps.py` | `paper/scripts/make_prl_figures.py` | `results/caustic_universal_maps.{npz,json}` |
| **Fig. 2** (Four-branch unfolding & 2e Airy) | `tests/run_campaign_b_four_branch.py` | `paper/scripts/make_prl_figures.py` | `results/four_branch_unfolding.{npz,json}` |
| **Fig. 3** & **Table I(b)** (Coulomb/$V_{ee}$ & TDSE) | `tests/run_campaign_c_coulomb_tdse.py`, `src/referee_r1_controls.py` | `paper/scripts/make_prl_figures.py` | `results/coulomb_vee_tdse_comparison.{json,csv}`, `results/referee_r1_controls.json` |
| **Fig. 4** (Finite-pulse shapes & TDSE) | `tests/run_campaign_d_pulse_ellip.py` | `paper/scripts/make_prl_figures.py` | `results/pulse_shape_caustics.json`, `results/pulse_shape_tdse_spectra.npz` |
| **Figs. S1–S3** & **Tables S1–S10** (SM Secs. S1–S6) | `tests/test_ser_benchmark.py`, `tests/test_der_convergence.py`, Campaigns A–D | `paper/scripts/make_prl_figures.py` | `results/ser_benchmark.json`, `results/der_convergence.json`, `results/ellipticity_caustics_sm.json` |

## 3-Command Quick Start

```bash
# 1. Verify Lean 4 formal proofs & Gate #1 SER recovery (3.17 Up + 1.32 Ip)
/home/marcelo-group/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean formal/CausticProofs.lean && \
/home/marcelo-group/miniconda3/envs/lcd/bin/python tests/test_ser_benchmark.py

# 2. Regenerate all 7 publication vector figures and compile PRL + SM PDFs
/home/marcelo-group/miniconda3/envs/lcd/bin/python paper/scripts/make_prl_figures.py && \
make -C paper all

# 3. Run full deterministic Layer 2 data audit (1,224 checks) and PRL Quality Gate (70 checks)
/home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/audit_layer2_raw_to_latex.py && \
/home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/verify_prl_quality.py
```
