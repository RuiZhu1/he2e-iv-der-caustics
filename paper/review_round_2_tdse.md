# Physical Review Letters — Anonymous Referee B Report (Round 2)
## Beyond-Volkov Coulomb/$V_{ee}$ Dynamics, 1D+1D & 3D+3D TDSE Benchmarks, Formal Verification, and Print Craft

**Manuscript:** *Quantum-Orbit Caustics and the Generalized Two-Electron Lewenstein Cutoff Law in Double-Electron Recombination*  
**Authors:** Rui Zhu and Marcelo F. Ciappina  
**Revised Format Audited:** *Physical Review Letters* (`aps,prl,reprint`, 7 pp., **3,662 / 3,750** official APS word equivalents) + *Supplemental Material* (20 pp., Secs. S1–S7, Figs. S1–S4, Tables S1–S13)  
**Recommendation:** **ACCEPT for Publication in *Physical Review Letters***

---

## Overall Assessment

In Round 1, I recommended Major Revision on the grounds that—despite the elegance of the $5\times 5 \to 3\times 3$ Volkov Gauss--Schur reduction and the generalized two-electron Lewenstein envelope law—the beyond-Volkov confrontation against 1D+1D and 3D+3D helium TDSE suffered from five major scientific, numerical, formal, and print-craft deficiencies (**TDSE-M1–TDSE-M5**) and five hygiene/audit defects (**TDSE-m1–TDSE-m5**). I specifically demanded real dynamical trajectory integrations and direct Gabor time-frequency dissections rather than qualitative prose explanations.

The authors have carried out a remarkably thorough, quantitative, and intellectually honest revision (`src/p4_deep_controls.py`, `results/zerg_audit/p4_deep_controls.json`, expanded `formal/CausticProofs.lean`, new SM Sec. S7 with Fig. S4 and Tables S11–S13, revised Figs. 1–4 and S1–S3, and hardened `scripts/audit_layer2_raw_to_latex.py` + `scripts/verify_prl_quality.py`). I have independently executed the Lean 4 compiler, the Layer-2 raw-data-to-LaTeX half-ULP audit, the 82-check PRL quality verifier, and visually inspected all 27 rendered pages of `paper/main.pdf` (pp. 1–7) and `paper/supplemental.pdf` (pp. 1–20). Every Round-1 critique has been resolved with solid calculations, machine-checked proofs, and candid disclosure of 3D partial-wave truncation limits. I recommend **acceptance** for publication in *Physical Review Letters*.

---

## Item-by-Item Independent Verification of Round-1 Major Comments

### TDSE-M1. The Eikonal $V_{ee}$ Blueshift Paradox in Fig. 3(b) & SM Table S4 vs. Non-Perturbative Coupled 1D+1D / 3D+3D Trajectory Dynamics — **RESOLVED**

1. **Exact endpoint-versus-impulse Leibniz decomposition & removal of overstated eikonal claims:**
   - The Abstract (`paper/main.tex` L32) and Section IV (`paper/main.tex` L149–151) have been revised accurately: nuclear core-potential cancellation $V_j(x_j(t_{r,\mathrm{Re}}))$ is now correctly restricted to the single-electron attraction [SM Eq. (S26)], and the text explicitly diagnoses why fixed-Volkov collinear eikonal Eq. (9) predicts a spurious $+18.50\,\mathrm{eV}$ blueshift at $\lambda_{ee}=1, I=1.50\times 10^{15}\,\mathrm{W/cm}^2$.
   - SM Sec. S5 derives (and `formal/CausticProofs.lean` formally proves via `eikonal_two_body_endpoint_impulse_decomp`) the exact two-body decomposition [SM Eq. (S28)]:
     $$\frac{\partial \Delta S_{ee}}{\partial t_{r,\mathrm{Re}}} = V_{ee}\!\big(q(t_{\mathrm{hi}})\big) + \int_{t_{\mathrm{hi}}}^{t_{r,\mathrm{Re}}} \!\left[\dot{q}(t) + \frac{\partial q}{\partial t_{r,\mathrm{Re}}}(t)\right] V'_{ee}\!\big(q(t)\big)\,dt.$$
   - SM Table S12(a) tabulates every boundary and interior term across $(1+3)$, $(1+1)$, and $(1+2)$ (matching step-refined finite differences to $\le 1.70\times 10^{-8}\,\mathrm{eV}$ and Eq. (S28) to $\le 1.03\times 10^{-13}\,\mathrm{eV}$): while single-electron nuclear attraction cancels $V_C(t_{r,\mathrm{Re}}) = -153.92\,\mathrm{eV}$ against $+155.13\text{ to }+166.24\,\mathrm{eV}$ of interior impulse, fixed-Volkov closed-return orbits have relative return kinetic energies $E_{\mathrm{rel}} = 1.55\,\mathrm{eV}$ in $(1+3)$ and $0.08\,\mathrm{eV}$ in $(1+1)$—far below the $+47.51\,\mathrm{eV}$ collinear contact barrier—leaving $+17.39\,\mathrm{eV}$ ($+18.50\,\mathrm{eV}$ total with birth terms) and $+9.56\,\mathrm{eV}$ ($+15.53\,\mathrm{eV}$ total) uncompensated.

2. **Non-perturbative coupled 1D+1D and 3D+3D classical trajectory benchmarks (`src/p4_deep_controls.py`, Fig. 3(b), SM Fig. S4(c), SM Table S12(b)–(c)):**
   - Integrating the exact coupled Newton equations under $-Z_j(t)\mathbf{r}_j/(r_j^2+a^2)^{3/2}$ ($a^2=0.50$) and $+\lambda_{ee}(\mathbf{r}_j-\mathbf{r}_{3-j})/(|\mathbf{r}_1-\mathbf{r}_2|^2+b^2)^{3/2}$ ($b^2=0.328$)—cross-checked between vectorized RK4 ($\Delta t = 0.04\,\mathrm{a.u.}$) and eighth-order Dormand--Prince `DOP853` (`rtol=1e-11, atol=1e-13`, maximum work-energy conservation error $1.86\times 10^{-10}\,\mathrm{a.u.}$, field-free Hamiltonian drift $8.93\times 10^{-11}\,\mathrm{a.u.}$, RK4-vs-DOP853 discrepancy $2.69\times 10^{-4}\,\mathrm{eV}$)—demonstrates all three physical mechanisms quantitatively:
     - **(i) Monotonic 1D $(1+3)$ collinear redshift:** Across $\lambda_{ee} = 0 \to 0.25 \to 0.50 \to 0.75 \to 1.00$ at $I=1.50$, coupled 1D $(1+3)$ redshifts strictly monotonically both under pure repulsion ($265.39 \to 257.06 \to 247.39 \to 236.82 \to 226.79\,\mathrm{eV}$) and under full nuclear+repulsion forces ($277.64 \to 256.53 \to 243.38 \to 231.41 \to 206.40\,\mathrm{eV}$ CW; 8-cycle $\sin^2$ tight capture $|z_j|\le 2.5\,\mathrm{a.u.}$ yields **$208.18\,\mathrm{eV}$**, closely matching 1D+1D TDSE **$210.67\,\mathrm{eV}$** and sitting below bare 8-cycle Volkov $217.00\,\mathrm{eV}$, plotted directly on Main Fig. 3(b) and SM Fig. S4(c)). Across the high-intensity 8-cycle sweep ($I=1.50, 2.00, 2.25$), coupled 1D full $(1+3)$ ($208.18, 226.15, 254.31\,\mathrm{eV}$) consistently redshifts below 8-cycle Volkov $(1+3)$ ($217.00, 258.10, 278.56\,\mathrm{eV}$), while Table S12(c) also transparently reports the expected quasistatic real-tunnel-exit overshoot at the lowest intensity $I=0.90$ ($r_1=1.83$).
     - **(ii) Collinear dynamical blockade of 1D $(1+1)$:** Same-side collinear $(1+1)$ simultaneous return is completely blocked across all $\lambda_{ee}>0$ under pure repulsion and across $\lambda_{ee}\in[0.25, 0.75]$ with full nuclear forces (and at $I=0.90, \lambda_{ee}=1$), collapsing to $148.49\text{--}151.87\,\mathrm{eV}$ at $I=1.50, \lambda_{ee}=1$ ($\sim 91\text{--}94\,\mathrm{eV}$ below Volkov $242.81\,\mathrm{eV}$).
     - **(iii) 3D lateral bypass restoring $(1+1)$:** Transverse tunnel-exit impact parameters ($\rho_0$) immediately unblock simultaneous $(1+1)$ core return across all $\lambda_{ee}\in[0,1]$ ($258.11\,\mathrm{eV}$ at $I=1.50$ and $287.95\,\mathrm{eV}$ at $I=2.00$ in 8-cycle 3D full).

---

### TDSE-M2. Gabor Time-Frequency Dissection of 3D+3D vs. 1D+1D TDSE, Half-Cycle $m=8$ vs. $m=7$ Resolution, and $(l_{\max}, L_{\max})$ SER Truncation Disclosure — **RESOLVED**

1. **Direct Gabor time-frequency dissection (`src/p4_deep_controls.py` C3, SM Sec. S7, Fig. S4(a)–(b), Table S11(b), Main L153):**
   - Short-time Gabor transforms ($\sigma_t = 2.926\,\mathrm{a.u.}$) of all archived 3D+3D spherical-bipolar dipole-acceleration traces (`he3d_52ch/88ch_I090/I150/I200_full.csv` and `vee0` controls) and 1D+1D TDSE traces, overlaid with the exact 8-cycle $(1+1)$ and $(1+3)$ quantum-orbit caustic crests ($m=5\text{--}10$), resolve both intensities cleanly:
     - **At $I=1.50\times 10^{15}\,\mathrm{W/cm}^2$:** Both 52-ch and 88-ch 3D+3D TDSE display sharp sub-cycle bursts in the $(1+1)$ shoulder band $[230, 255]\,\mathrm{eV}$ phase-locked to **$t_{\mathrm{pk}} = 4.650\,T_0$ (half-cycle $m=8$)** with sub-cycle peak-to-trough contrast $3.2\times 10^5$ / $6.1\times 10^5$, sitting $8.3\times 10^4$-fold / $5.4\times 10^4$-fold above the $V_{ee}=0$ control and **$1.2\times 10^4$-fold above 1D+1D TDSE** ($3.41\times 10^{-11}$ vs. $2.81\times 10^{-15}$). Critically, $m=8$ exceeds $m=7$ by **$m_8/m_7 = 4.10$** in 88-ch: because the higher-weight $m=8$ half-cycle has bare $(1+1)$ caustic $229.38\,\mathrm{eV}$—which shifts under 3D eikonal + two-line knee offset to **$240.7\text{--}243.1\,\mathrm{eV}$**—the 88-channel TDSE cutoff ($244.1 \pm 1.8\,\mathrm{eV}$) is quantitatively accounted for without invoking ad hoc shifts.
     - **At $I=2.00\times 10^{15}\,\mathrm{W/cm}^2$:** The 52-ch $[285, 318]\,\mathrm{eV}$ and $[295, 315]\,\mathrm{eV}$ bursts remain phase-locked to $t_{\mathrm{pk}} = 4.650\,T_0$ (contrast $1.7\times 10^5$, $1.5\times 10^4$-fold / $1.3\times 10^4$-fold above $V_{ee}=0$, and $2.0\times 10^6$-fold above 1D+1D TDSE), ruling out random numerical noise, while showing $m_8/m_7 = 2.17$ ($1.66$ in $[295, 315]\,\mathrm{eV}$) even though bare $m=8$ Volkov is $273.46\,\mathrm{eV}$ vs. $m=7$ $291.01\,\mathrm{eV}$.

2. **Candid $(l_{\max}, L_{\max})$ disclosure and reclassification of the 52-ch $I=2.00$ point:**
   - Main Table I footnote `b` (L105), Main L153, SM Sec. S7, and SM Table S11(a) now explicitly report the partial-wave basis limits—**52-ch: $(l_{\max}=4, L_{\max}=6)$** and **88-ch: $(l_{\max}=5, L_{\max}=8)$**—together with every single-electron 3D SER truncation deficit relative to converged 3D SAE TDSE (`-5.47 / -2.72 eV` at $I=0.90$; `-12.07 / -8.66 eV` at $I=1.50$; and **`-17.99 eV`** [$110.67$ vs. $128.66\,\mathrm{eV}$] at $I=2.00$).
   - Both Main L153 and SM Sec. S7 explicitly state that the 52-channel $I=2.00$ cutoff ($312.6 \pm 1.5\,\mathrm{eV}$) must be interpreted strictly as an **angular-truncation-limited benchmark awaiting $\ge 88$-channel convergence**, completely removing the overstated agreement claim from Round 1.

---

### TDSE-M3. Finite-Pulse Windowing, $N_c=16$ Trapezoidal Depletion Artifact, $N_c=4$ Ramp-Junction Pedestal, and Short-Pulse Coupled Trajectory Shift — **RESOLVED**

1. **Cumulative time-windowing of $N_c=16$ trapezoidal 1D+1D TDSE (`SM Table S11(c)`, `SM Table S8(b)`, `Main Fig. 4(b)`, `Main L162`):**
   - Windowing the archived $N_c=16$ trapezoidal trace at $I=0.90\times 10^{15}\,\mathrm{W/cm}^2$ cleanly separates flat-top physics from $85.7\%$ ground-state depletion ($N(T_p)=0.143$): the undepleted early half $[0, 8\,T_0]$ ($N_{\mathrm{end}} = 0.497$) yields **$167.69 \pm 3.76\,\mathrm{eV}$**—matching bare CW Volkov $(1+3)$ ($167.85\,\mathrm{eV}$) to **$-0.16\,\mathrm{eV}$**—whereas the heavily depleted late window $[8, 15\,T_0]$ ($N: 0.497 \to 0.160$) drops 20-fold in power ($\pm 18.65\,\mathrm{eV}$ fit uncertainty) and suffers a cycle-14 ramp-down junction spike (high-to-mid band ratio $0.163$ vs. $0.0024\text{--}0.0087$ across interior cycles $3\text{--}13$), explaining the artificial $169.90 \pm 4.03\,\mathrm{eV}$ full-pulse inflation. Fig. 4(b) now plots the undepleted $[0, 8\,T_0]$ extraction as the primary filled marker and clearly flags the $86\%$-depleted full-pulse point as an open marker.
2. **Direct display of the $N_c=4$ trapezoidal ramp-junction wing (`Main Fig. 4(c)`, `SM Sec. S5`):**
   - Fig. 4(c) now plots the `Trap. N_c=4` spectrum directly, visually demonstrating the $4.5\times 10^{-14}$ ($\sim 10^{-13}$) piecewise-$C^2$ algebraic pedestal above $160\,\mathrm{eV}$ alongside the quantitative signal-to-floor audit in SM Sec. S5 ($9.4\times 10^2$ for $\sin^2$ and $1.3\times 10^4$ for Gaussian in $[140, 160]\,\mathrm{eV}$).
3. **Short-pulse $N_c=4$ $\sin^2$ overshoot (`142.96 eV` TDSE vs. `136.80 eV` Volkov):**
   - Coupled 1D trajectories on active half-cycle $m=4$ of the $N_c=4$ $\sin^2$ pulse at $I=0.90$ reach $153.28\,\mathrm{eV}$ ($Z=0+V_{ee}$) and $155.37\,\mathrm{eV}$ (full $Z_j+V_{ee}$) (`Main L162`, `SM Table S12 fn a`), explaining why finite-tunnel-exit displacement lifts short-pulse $N_c=4$ TDSE above zero-exit Volkov $(1+3)$.

---

### TDSE-M4. Formal Verification Expansion (`formal/CausticProofs.lean`: 32 $\to$ 108 Theorems) and Non-Vacuity Witness Boundary — **RESOLVED**

- **Independent compiler & axiom audit:** Running `/home/marcelo-group/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean formal/CausticProofs.lean` (`2,490` lines) exits with code `0` (`0` errors, `0` warnings), verifying **108 `theorem` declarations** (plus 4 concrete `example` declarations) with **zero `sorry`** and **zero custom `axiom`** declarations. All 35 `#print axioms` checks at L2456–2490 depend exclusively on standard core Lean foundational axioms (`propext`, `Classical.choice`, `Quot.sound`).
- **Complete coverage of all six requested analytical pillars:**
  1. *9D $\to$ 5D transverse Hessian decoupling:* `det_H9x9_eq_tau_sq_det_H5x5` and `H9x9_singular_iff_C2e_zero` (via explicit block-diagonal lower factorization + recursive Laplace `det5`).
  2. *6D four-branch unfolding Hessian & Two-Airy square completion:* `det_H6D_eq`, `H6D_limit_lambda_zero`, `H6D_corank2_double_fold_iff`, `H6D_cplx_scaled_limit_sigma_zero`, and `H6D_quadratic_fold_desync`.
  3. *7D weak-ellipticity $\beta_\varepsilon^{(n_1+n_2)}$ envelope theorem & 1e classical limit:* `ellip_beta_eps_2e_envelope_theorem` and `ellip_beta_eps_1e_classical_limit`.
  4. *Time-origin invariance of $\operatorname{Im}\Phi_c^{\mathrm{inv}}$ vs. raw drift:* `phi_inv_time_origin_invariance`, `phi_inv_action_and_relative_weight_invariance`, and `phi_raw_time_origin_drift`.
  5. *Eikonal constant-potential gauge invariance, single-electron IBP cancellation Eq. (S26), and two-body endpoint-vs-impulse decomposition Eq. (S28):* `eikonal_constant_potential_gauge_invariance`, `eikonal_dyson_switchover_no_double_count`, `eikonal_return_endpoint_ibp_identity`, `eikonal_two_body_endpoint_impulse_decomp`, `eikonal_two_body_conservative_cancellation`, and `eikonal_two_body_volkov_kernel`.
  6. *Small-$(r_1,r_2)$ Puiseux $O(\sqrt{r_j})$ return-phase cancellation & $c_{3,j}$ algebra:* `d_C1e_over_a_d_alpha_zero_at_classical`, `puiseux_no_sqrt_r_return_shift_2e`, `F_SER_classical_eq_one_minus_Er_over_Ei`, and `puiseux_c3_1e_from_2e_formula`.
- **Resolution of `TrigIntegralModel` witness & modeling-boundary accuracy:** The authors added a constructive finite Fourier cosine-mode algebra `CosPoly F` proving zero-DC pulse area for every integer $N_c \ge 2$ (`intPeriod_E_sin2_zero_of_ge_two`) and the sharp $N_c = 1$ counterexample $-E_0 T_p / 4$ (`intPeriod_E_sin2_one_cycle`) with concrete `Rat` witness `witness_fourier_sin2_pulse_rat`, proved `TrigIntegralModel_nonconstant_cos` ruling out trivial constant models, instantiated concrete `Rat` / `Cplx Rat` / Simpson-quadrature witnesses for all newly added structures, and updated SM Sec. S2 (p. 6) to state the symbolic-Hessian / linearized-differential starting point and the `TrigIntegralModel` real-specification interface ($\mathbb{R}$, not $\mathbb{Q}$) accurately with zero raw code identifiers in prose.

---

### TDSE-M5. Print Figure Craft, Typography, Legend Reflow, and Fig. S3 Harmonization Across Compiled PDFs — **RESOLVED**

- **Upgraded print typography across all 8 vector PDFs:** Independent execution of `scripts/verify_prl_quality.py --no-compile` (**`82/82 PASSED, 0 FAILED`**) and visual inspection of all 27 rendered PDF pages confirm that minimum raw text across `fig1`–`fig4` and `figS1`–`figS4` has been raised from `9.2–9.3 pt` to **`11.33 pt`**, yielding **`>= 7.84 pt`** at REVTeX figure width (`6.92 in`) and **`>= 7.58 pt`** at standard `6.69 in` APS two-column width (with `verify_prl_quality.py` now enforcing a strict `7.2 pt` floor), `0.000 pt` horizontal/vertical panel-letter drift, and `0` clipped text elements.
- **Fig. 3(d) (`main.pdf` p. 5):** Reflowed into a spacious 3-column $\times$ 3-row standardized outside legend box with widened line handles so dotted (`1+1 + 1D eik.`), dashed (`CW 1+2`), and solid curves are immediately distinguishable in print.
- **Fig. 4 (`main.pdf` p. 6):** Resized to `10.0 x 3.80 in` with clean inter-panel spacing around `(c)`'s `Harmonic power` label, natural panel-letter vertical placement, full dashed legend handles, undepleted vs. depleted $N_c=16$ markers in `(b)`, and the `Trap. N_c=4` wing in `(c)`.
- **Fig. S3 (`supplemental.pdf` p. 16) & new Fig. S4 (`supplemental.pdf` p. 18):** Fig. S3(a)–(b) now plot all four families (`1+1`, `1+3`, `1+2`, `1e SER`) at both $I_1=0.90$ and $I_2=2.00$ with identical color/marker encoding and zero blank legend cells; new 4-panel Fig. S4 presents the 88-ch ($I=1.50$) and 52-ch ($I=2.00$) Gabor spectrograms, coupled 1D/3D $\lambda_{ee}$ trajectories, and non-factorized Dyson/momentum-vertex 2e-SFA benchmarks cleanly with zero interior text boxes or subplot titles.

---

## Item-by-Item Verification of Round-1 Minor Comments

- **TDSE-m1 (Monotonic SM table citation order & caption check):** **RESOLVED.** Table labels are sequentially ordered (`tab:s1`–`tab:s13`), `Table S1 -> S2 -> ... -> S13` and `Fig. S1 -> S2 -> S3 -> S4` are cited in strict monotonic order across the entire text *including* float captions, and `scripts/verify_prl_quality.py` (L739–749) now checks float captions directly rather than stripping floats.
- **TDSE-m2 (`Package nameref Warning` & `badness 10000` boxes):** **RESOLVED.** Both `paper/main.log` and `paper/supplemental.log` compile with **`0` LaTeX/package/class warnings**, **`0` Overfull `\hbox`**, and **`0` `badness 10000` Underfull `\hbox`**, enforced automatically in `scripts/verify_prl_quality.py` (L677–691).
- **TDSE-m3 (Layer-2 half-ULP audit gaps & Airy-peak offset disambiguation):** **RESOLVED.** Both `main.tex` L153 and `supplemental.tex` L375 now distinguish `7.41–11.12 eV` below $\operatorname{Re}\Omega_c$ from `6.88–14.12 eV` below the $10^{-4}$ knee; the permissive disjunction in `scripts/audit_layer2_raw_to_latex.py` has been removed; and all previously uncovered literals (`0.10%–0.33%`, `88%` / `50%–88%` depletion, `16–20 eV` collapse, ramp-wing pedestals/SNRs, Table S7 row 4 `Nx=1041` with `N(T_p)=0.8686`, and all new Sec. S7 / Tables S11–S13 entries) pass strict half-ULP verification (**`1,911 / 1,911 PASSED, 0 FAILED`**).
- **TDSE-m4 (C++ `b2` default):** **RESOLVED.** `src/tdse2e_1d1d_p4.cpp` initializes `b2 = 0.328` and `./bin/tdse2e_1d1d --help` confirms `(default 0.328)`.
- **TDSE-m5 (APS PRL `3,750`-word budget):** **RESOLVED.** Official APS word count is **`3,662 / 3,750`** (`2,538` prose + `98` display math + `862` figures + `164` tables; `88` words below the PRL limit).

---

## Final Verdict

**Recommendation: ACCEPT.**  
All ten Major and Minor comments from Round 1 have been resolved rigorously and quantitatively. The manuscript is ready for publication in *Physical Review Letters*.
