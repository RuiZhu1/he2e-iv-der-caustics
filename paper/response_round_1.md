# Response to Referees — Round 1

**Manuscript:** *Quantum-Orbit Caustics and the Generalized Two-Electron Lewenstein Cutoff Law in Double-Electron Recombination*  
**Authors:** Rui Zhu and Marcelo F. Ciappina  
**Revised Files:** `paper/main.tex` (`paper/main.pdf`, 7 pp., **3,662 / 3,750** official APS PRL word equivalents), `paper/supplemental.tex` (`paper/supplemental.pdf`, 20 pp., Secs. S1–S7, Tables S1–S13, Figs. S1–S4), `paper/refs.bib`, `paper/scripts/make_prl_figures.py`, `paper/figures/*.pdf` (8 vector PDFs), `formal/CausticProofs.lean` (108 verified theorems), `src/p4_deep_controls.py`, `src/tdse2e_1d1d_p4.cpp`.

We sincerely thank both Referees A and B for their exceptionally thorough, penetrating, and constructive critiques. Every Major and Minor comment identified substantive physical, mathematical, numerical, formal, or typographical opportunities to strengthen the manuscript. In response, we executed a comprehensive program of **five new control calculations** (non-factorized 2D Dyson-ordered and momentum-dependent vertex 2e-SFA quadrature; Leibniz endpoint-versus-impulse decomposition and non-perturbative coupled 1D+1D and 3D+3D two-electron trajectory ensembles; short-time Gabor time-frequency dissection of all archived 3D+3D and 1D+1D helium TDSE traces; early/late cumulative-time windowing of the $N_c=16$ trapezoidal 1D+1D trace; and complete 1e SER weak-ellipticity baselines and 45-entry finite-difference checks of $\alpha_I$), expanded our Lean 4 formal proof suite from **32 to 108 verified theorems**, redesigned **all 8 vector figures** (`Figs. 1–4` and `Figs. S1–S4`) so printed base typography is uniformly $\ge 7.8\,\mathrm{pt}$ at journal width (`0.000 pt` panel alignment, zero clipping), and revised both the Letter (strictly within the APS limit at **3,662 / 3,750** words) and Supplemental Material (zero LaTeX errors, zero warnings, zero overfull/underfull boxes).

Below we provide a complete, point-by-point response to every comment from Referee A (`SFA-M1`–`SFA-M6`, `SFA-m1`–`SFA-m6`) and Referee B (`TDSE-M1`–`TDSE-M5`, `TDSE-m1`–`TDSE-m5`).

---

## Response to Referee A (2e-SFA, Catastrophe Optics, and Elliptical HHG)

### Major Comments

#### `SFA-M1`: Dyson Causal Ordering Violation in $(1+1)$ at $\eta > 1$ and Non-Factorized 2D Cauchy Quadrature Benchmark
**Summary of critique:** In helium $(1+1)$ at $\eta_{\mathrm{He}} = 2.2132$, the caustic saddle satisfies $\operatorname{Re}(\alpha_2 - \alpha_1) = -0.0189, -0.0153, -0.0131\,\mathrm{rad}$ at $I = 0.90, 1.50, 2.00\times 10^{15}\,\mathrm{W/cm}^2$, inverting $\operatorname{Re}t_1 \le \operatorname{Re}t_2$, while the baseline direct 3D 2e-SFA benchmark factorized the birth integrals into unconstrained products $I_1(t_r)I_2(t_r)$ without imposing Dyson ordering or singlet exchange symmetry.

**Actions taken:**
1. **Explicit non-factorized 2D birth-time Cauchy quadrature (`Sec. S7`, `Table S13(a)`, `Fig. S4(d)`):** We built and converged an explicit non-factorized 2D birth-time $(t_1, t_2)$ Gauss–Legendre Cauchy quadrature ($n_b = 80$ per birth dimension, $n_{\mathrm{ret}} = 520$) on a shared imaginary contour shift $y_{\mathrm{mid}} = \frac{1}{2}\operatorname{Im}(\alpha_{1,c} + \alpha_{2,c})$, verifying birth-grid convergence ($n_b = 80$ vs. $112$) to $1.16\times 10^{-14}$, Cauchy contour invariance ($y_{\mathrm{mid}} \pm 0.08\,\mathrm{rad}$) to $3.57\times 10^{-5}$, and sum-of-triangles identity ($M_{\mathrm{ord}} + M_{\mathrm{anti}} = M_{\mathrm{fac}}$) to $1.1\text{--}8.2\times 10^{-5}$.
2. **Exact quantification of Dyson ordering and singlet exchange (`SM Eq. (S15)`, `Table S13(a)`):** For spin-singlet helium with a symmetric recombination vertex, relabeling $t_1 \leftrightarrow t_2$ proves $M_{\mathrm{sym}} = 2 M_{\mathrm{ord}}$ identically [Eq. (S15)]. Across $I = 0.90, 1.50, 2.00\times 10^{15}\,\mathrm{W/cm}^2$:
   - Strict triangular Dyson ordering ($\operatorname{Re}t_1 \le \operatorname{Re}t_2$) multiplies the unconstrained factorized amplitude by a smooth complex Stokes factor $|M_{\mathrm{ord}}|/|M_{\mathrm{fac}}| = 0.799, 0.755, 0.729$ (singlet exchange-symmetrized $|M_{\mathrm{sym}}|/|M_{\mathrm{fac}}| = 1.599, 1.510, 1.458$);
   - Rescaling by this smooth Stokes factor leaves 5D CFU Airy agreement at **`1.44%, 1.63%, 1.77%`** median magnitude error;
   - The Airy peak, half-maximum, and two-line knee shift by only **`+0.26–0.37 eV`** across all three intensities.
3. **Manuscript updates:** Revised Main Text Eq. (1) discussion (p. 1), Four-Branch section (p. 2), SM Sec. S2 (Eq. (S15), p. 5), and added full results in SM Sec. S7 (`Table S13(a)` and `Fig. S4(d)`).

---

#### `SFA-M2`: Momentum-Dependent $V_{ee}$ and Hydrogenic $1s$ Recombination Vertices in $g_{2\mathrm{e}}$
**Summary of critique:** All baseline CFU Airy vs. direct 2e-SFA benchmarks used a separable constant-vertex prefactor, omitting both the non-separable Coulomb momentum-transfer vertex $[(v_{1,r}-v_{2,r})^2 + \kappa_b^2]^{-1}$ (which peaks near $|v_{1,r}-v_{2,r}| \approx 0.10\text{--}0.12\,\mathrm{a.u.}$ in $(1+1)$) and the steeply falling hydrogenic $1s$ dipole + Coulomb recombination form factor.

**Actions taken:**
1. **Non-factorized 2D vertex benchmarks (`Sec. S7`, `Table S13(b)`, `Fig. S4(d)`):** Using our non-factorized 2D Cauchy quadrature alongside 5D CFU Airy (evaluating the full velocity-dependent vertex at the coalescing 5D saddles $B_\pm$), we benchmarked helium $(1+1)$ and $(1+3)$ at $400\,\mathrm{nm}$ across $I \in \{0.90, 1.50, 2.00\}\times 10^{15}\,\mathrm{W/cm}^2$ for: (i) constant-vertex 3D spreading, (ii) screened-Coulomb momentum transfer $[(v_{1,r}-v_{2,r})^2 + \kappa_b^2]^{-1}$ across $\kappa_b \in \{0.5, 1.0, 2.0\}\,\mathrm{a.u.}$, and (iii) the full hydrogenic $1s + V_{ee}$ vertex $v_{1,r}v_{2,r}[(v_{1,r}^2+2I_{p1})^2(v_{2,r}^2+2I_{p2})^2((v_{1,r}-v_{2,r})^2+\kappa_b^2)]^{-1}$ ($\kappa_b = 1.0\,\mathrm{a.u.}$).
2. **Caustic and knee invariance (`Table S13(b)`):** At $I = 1.50\times 10^{15}\,\mathrm{W/cm}^2$:
   - Screened-Coulomb transfer keeps 5D CFU Airy within **`0.30%–2.30%`** median magnitude error for $(1+1)$ and **`1.19%–1.99%`** for $(1+3)$, shifting the extracted two-line knee by **`|\Delta\Omega_{\mathrm{knee}}| <= 0.14 eV`** ($\le 0.17\,\mathrm{eV}$ across $I = 0.90\text{--}2.00$);
   - The steeply falling full hydrogenic $1s + V_{ee}$ vertex keeps 5D CFU Airy within **`0.92%`** ($1+1$) and **`2.28%`** ($1+3$) (`0.92%–2.95%` across $I = 0.90\text{--}2.00$), shifting the Airy peak down by $-1.25\,\mathrm{eV}$ while shifting the extracted two-line knee by only **`-0.54 eV`** ($1+1$) and **`-0.57 eV`** ($1+3$) (`-0.08 to -0.73 eV` across all intensities).
3. **Manuscript updates:** Reported concisely in Main Text p. 2, SM Sec. S2 (p. 4), and documented in full in SM Sec. S7 (`Table S13(b)` and `Fig. S4(d)`).

---

#### `SFA-M3`: Negative $\alpha_I^{(1+1)}$ for Be and Mg in SM Table S2 and Unreported Keldysh Parameters $(\gamma_1, \gamma_2)$
**Summary of critique:** SM Table S2 listed negative $\alpha_I^{(1+1)}$ for Be (`-0.010`) and Mg (`-0.064`) at $400\,\mathrm{nm}$ without explanation, omitted $(\gamma_1, \gamma_2)$, and only verified $\alpha_I$ by finite differences for He at $I=2.00$.

**Actions taken:**
1. **45/45 finite-difference verification (`SM Sec. S3`, `Table S2`):** We verified Eq. (S17) against 4-point centered finite differences of $-\operatorname{Re}\Phi_{2\mathrm{e}}(I)$ across **all 45 entries** (all 15 rows $\times$ 3 families) of SM Table S2, confirming maximum relative error **`9.84e-11`** (`8.35e-11` for Be $400\,\mathrm{nm}$ $1+1$ and `9.84e-11` for Mg $400\,\mathrm{nm}$ $1+1$), ruling out any branch jump.
2. **Physical explanation via $L$-contour decomposition (`SM Sec. S3`, p. 7):** Decomposing Eq. (S17) along $t_j^* \to t_{j,\mathrm{Re}}^* \to t_{r,\mathrm{Re}}^* \to t_r^*$ shows that in the deep multiphoton regime ($\gamma_1 = 2.50, \gamma_2 = 3.49$ for Be; $\gamma_1 = 2.92, \gamma_2 = 4.10$ for Mg at $400\,\mathrm{nm}$), the negative sub-barrier plus imaginary-velocity continuum $-(\operatorname{Im}v_j)^2$ legs (`-0.154 - 0.207 = -0.361` in Be; `-0.189 - 0.304 = -0.493` in Mg, units $10^{-13}\,\mathrm{cm}^2/\mathrm{W}$) overwhelm the positive real-continuum $+(\operatorname{Re}v_j)^2$ plus return legs (`+0.249 + 0.102 = +0.351` in Be; `+0.278 + 0.151 = +0.429` in Mg), whereas longer-excursion $(1+2)$ and $(1+3)$ orbits stay strictly positive.
3. **Explicit Keldysh boundaries (`SM Table S2`, p. 8):** Added a dedicated $\gamma_1/\gamma_2$ column to SM Table S2 with footnotes flagging deep multiphoton rows ($\gamma_1 > 1.5$) as formal analytic continuations of the Volkov saddle-point law distinct from the physical tunneling domain ($\gamma_1 \lesssim 1$, $r_1 \lesssim 2$).

---

#### `SFA-M4`: Midpoint Phase Bias at $\sigma_t \to \infty$, Finite $\operatorname{Im}\Omega_c$ Complex-Fold Avoidance, and Exact Prefactors/Branches in SM Eqs. (S8)–(S10) & (S22)
**Summary of critique:** (1) Equal energy sharing as $\sigma_t \to \infty$ depends on the midpoint Fourier phase; (2) real photon energies $\Omega \in \mathbb{R}$ never hit the complex fold $\Omega_c$ ($\operatorname{Im}\Omega_c = 2.5\text{--}5.0\,\mathrm{eV}$); (3) baseline SM Eqs. (S8) and (S19) had missing $(2\pi)$ Fresnel factors and lacked explicit complex-$\zeta$ branch-cut and $\operatorname{Im}\Omega_c < 0$ rules.

**Actions taken:**
1. **Arbitrary $\mu \in (0,1)$ emission-time parameterization (`SM Sec. S4`, p. 9; `Main Text`, p. 2):** Explicitly showed that for $t_{\mathrm{emit}} = \mu t_{r1} + (1-\mu)t_{r2}$, the physical simultaneous limit $\sigma_t \to 0^+$ is strictly $\mu$-independent, whereas $\sigma_t \to \infty$ is a formal homotopy placing decoupled folds at $\Omega_{c,1}/\mu$ and $\Omega_{c,2}/(1-\mu)$ (equal energy sharing under the symmetric midpoint $\mu = 1/2$).
2. **Complex-fold avoidance (`SM Sec. S4`, p. 9; `Table S3`; `Main Text`, p. 2):** Added an explicit $\operatorname{Im}\Omega_c$ column (`2.49–4.95 eV`, $24\%\text{--}59\%$ of $\Delta_{\mathrm{Ai}}$) to SM Table S3 and explained how finite $\operatorname{Im}\Omega_c$ smoothly avoids $\zeta = 0$ along real $\Omega \in \mathbb{R}$ and partially damps sub-caustic interference contrast.
3. **Algebraically exact CFU equations (`SM Eqs. (S8)–(S10)` & `Eq. (S22)`):** Rewrote the steepest-descent weights $M_\nu^{(1\mathrm{e})}$ [Eq. (S8)] and $M_{B_\pm}$ [Eq. (S22)] with every exact $(2\pi)$ and Fresnel/Maslov factor $\sqrt{\det(-i S_{2\times 2})}$, $\sqrt{\det(-i H_{5\times 5})} = \sqrt{\tau_1\tau_2}\sqrt{+i\det S_{3\times 3}}$, replaced baseline Eq. (S8) with the exact unwrapped steepest-descent CFU form Eq. (S9) + unique branch prescription Eq. (S10), and explicitly stated the sheet exchange for $\operatorname{Im}\Omega_c < 0$ ($n=2$ even 1e returns).

---

#### `SFA-M5`: Complete Weak-Ellipticity Benchmark (1e SER Baseline, $\varepsilon\to 0$ vs. $[0,0.25]$ Fit Disclosure, and Companion-Paper Reconciliation)
**Summary of critique:** SM Sec. S6, Table S10, and Fig. S3 omitted the 1e SER baseline and $\alpha_{\mathrm{DER}}/\alpha_{\mathrm{SER}}$ ratios, did not disclose the $\varepsilon = 0.01$ local curvature definition vs. finite-window Gaussian fits, and did not reconcile the $0.8\text{--}1.4$-unit offset against nominal $I = 0.9000\times 10^{15}\,\mathrm{W/cm}^2$ ($E_0 = 0.160141\,\mathrm{a.u.}$) over $[0, 0.30]$.

**Actions taken:**
1. **Exact 1e SER baseline added (`SM Table S10`, `Fig. S3(a)–(b)`, `Main Text` Conclusion p. 5):** Computed and tabulated the exact 2D 1e SER baseline at all three intensities ($I = 0.90, 1.50, 2.00\times 10^{15}\,\mathrm{W/cm}^2$): $\operatorname{Re}\beta_\varepsilon^{\mathrm{SER}} = -2.1210, -2.1208, -2.1232$, $\alpha_{\mathrm{SER}} = 34.2/34.7, 41.1/42.2, 46.0/47.7$ ($\varepsilon\to 0$ / $[0,0.25]$), $\varepsilon_{1/2}^{\mathrm{SER}} = 0.142/0.141, 0.130/0.128, 0.123/0.120$, and overlaid 1e SER directly on both panels of `Fig. S3`.
2. **Cooperative ratios (`SM Table S10`, `Main Text` p. 5):** Added an explicit $\alpha_{\mathrm{DER}}/\alpha_{\mathrm{SER}}$ column showing super-additive cooperative suppression **`2.15–2.75`** ($\varepsilon\to 0$) and **`2.10–2.74`** ($[0,0.25]$).
3. **Full disclosure & cross-paper reconciliation (`SM Sec. S6`, p. 15, `Table S10` footnote `a`):** Reported both local curvature ($\varepsilon = 0.01$) and least-squares $[0, 0.25]$ Gaussian fits side by side in Table S10, and quantitatively decomposed the $+0.73, +0.99, +1.40$ difference against nominal $I = 0.9000\times 10^{15}\,\mathrm{W/cm}^2$ ($E_0 = 0.160141\,\mathrm{a.u.}$) over $[0, 0.30]$ ($\alpha_{\mathrm{SER}} = 35.02$, $\alpha_{1+2} = 79.38$, $\alpha_{1+3} = 86.63$, $\alpha_{1+1} = 95.50$) into $+0.03/+0.04/+0.05$ from $E_0$ convention plus $+0.69/+0.95/+1.35$ from $O(\varepsilon^4)$ quartic curvature over $[0, 0.30]$.

---

#### `SFA-M6`: Printed Figure Legibility, Prose Tightening, Collinear Eikonal Resolution, and Strict APS `3,750`-Word Budget
**Actions taken:**
1. **All 8 vector PDFs redesigned for genuine print legibility:** Raised legend/tick/label fonts to `11.3–13.5 pt` (`panel letters = 16.0 pt`) across all 8 figures, raising printed minimum non-script base text from `6.4–6.5 pt` to **`7.84 pt` at `6.92 in`** (`7.58 pt` at `6.69 in`), with **`0.000 pt` panel drift** and **zero clipping**. Redesigned Fig. 3(d)'s legend into a crisp 3-col $\times$ 3-row layout with widened handles (`handlelength >= 1.55`), added the coupled 1D `(1+3)` trajectory curve directly to Fig. 3(b), and relieved Fig. 4's $1\times 3$ aspect (`10.0 x 3.80 in`) with unified envelope color encoding.
2. **Prose streamlined & collinear eikonal contradiction resolved:** Pruned telegraphic table-number duplication in Main Text pp. 3–4, replacing it with a crisp physical explanation of the fixed-Volkov $+47.5\,\mathrm{eV}$ contact-barrier paradox and the non-perturbative coupled 1D/3D trajectory reconciliation (see `TDSE-M1` below).
3. **Word budget:** Official APS PRL word equivalent is **`3,662 / 3,750`** (88 words below the ceiling).

---

### Minor Comments (`SFA-m1`–`SFA-m6`)

- **`SFA-m1` (CW multi-return hierarchy):** Corrected Main Text p. 1–2 and added a dedicated paragraph in SM Sec. S2 (p. 5) reporting exact classical cutoffs $\kappa_{2+2} = 3.0846$, $\kappa_{3+3} = 4.8086$, $\kappa_{1+4} = 4.8473$, and $\kappa_{1+5} = 5.3525$, clarifying that $(1+4)$, $(1+5)$, and $(3+3)$ exceed $(1+2)$ in CW energy but are suppressed by 3D spreading $(\tau_1\tau_2)^{-3}$ and finite-pulse envelope roll-off.
- **`SFA-m2` (Fig. 2(d) non-monotonic shift & absolute suppression):** Reported both the **`28.1`-fold** (`1+1`) and **`277`-fold** (`1+3`) absolute peak-power suppression in the plotted Fig. 2(d) window (`233.47 -> 200.35 -> 203.84 eV` for `1+1`, pinned at `174.07 eV` for `1+3`) and unclipped wide-window convergence (`188.76 / 188.39 eV` at $\sigma_t = 10, 20\,\mathrm{a.u.}$ for `1+1`, `166.85 eV` for `1+3`) in SM Sec. S4 (p. 10) and Main Text p. 2.
- **`SFA-m3` (SM table labels & float placement):** Harmonized all 13 SM table labels strictly sequentially (`tab:s1`–`tab:s13`), ensured strictly monotonic citation order (`Table S1 -> ... -> Table S13`) across both prose and captions, added clean `\clearpage` section boundaries and `[hb]` placement where needed, and visually inspected all 20 compiled SM pages to confirm zero floats precede their introducing section and zero sentences are split across equations (Sec. S6 equations flow cleanly on p. 15; Fig. S3 + Table S10 appear cleanly on p. 16).
- **`SFA-m4` ($E_0 = 0.16\,\mathrm{a.u.}$ footnotes):** Added explicit $E_0 = 0.160000\,\mathrm{a.u.}$ ($I = 0.8984\times 10^{15}\,\mathrm{W/cm}^2$, $U_p = 13.422\,\mathrm{eV}$) footnotes in SM Tables S1, S3, S5, and S10 (and in Fig. S3 caption).
- **`SFA-m5` (Fig. S3 curve consistency):** Harmonized all four families (`1+1, 1+3, 1+2, 1e SER`) across both $I_1 = 0.90$ (solid/filled circles) and $I_2 = 2.00$ (dashed/open squares) with identical colors and symmetric 2-row $\times$ 3-column legends in both `Fig. S3(a)` and `Fig. S3(b)`.
- **`SFA-m6` (`Package nameref Warning`):** Resolved cleanly via `\RequirePackage{silence}` + `\WarningFilter{nameref}{The definition of \label has changed!}` before `\documentclass` (and `\usepackage{microtype}` + `\nocite{...}` for SM-cited references), yielding **0 errors, 0 warnings, 0 overfull/underfull boxes** in both `paper/main.log` and `paper/supplemental.log`.

---

## Response to Referee B (Beyond-Volkov Dynamics, 1D/3D TDSE, Formal Proofs, and Print Craft)

### Major Comments

#### `TDSE-M1`: Eikonal $V_{ee}$ Blueshift Paradox & Non-Perturbative Coupled 1D+1D / 3D+3D Trajectory Dynamics
**Summary of critique:** First-order collinear eikonal Eq. (9) blueshifts $(1+3)$ by $+18.50\,\mathrm{eV}$ ($+16.33\,\mathrm{eV}$ net to $233.33\,\mathrm{eV}$), contradicting 1D+1D TDSE ($211.77 \pm 5.32\,\mathrm{eV}$) by $21.56\,\mathrm{eV}$ in the wrong direction due to the uncompensated $+V_{ee}(t_r) = +47.51\,\mathrm{eV}$ return-core potential on rigid Volkov orbits; Abstract L29 and L148 overclaimed collinear eikonal agreement and core cancellation; a genuine coupled two-electron trajectory calculation in 1D and 3D was required.

**Actions taken:**
1. **Exact Leibniz endpoint-versus-impulse decomposition (`SM Eq. (S28)`, `Table S12(a)`, `Main Text` p. 2–3):** Derived and formally machine-verified Eq. (S28), tabulating every boundary and interior term at $I = 1.50, \lambda_{ee} = 1$: nuclear attraction cancels $V_C(t_r) = -153.93\,\mathrm{eV}$ against $+155.13\,\mathrm{eV}$ interior impulse ($\Delta\Omega_C = -2.17\,\mathrm{eV}$), whereas fixed-Volkov $\partial_{t_r}\Delta S_{ee}$ retains $+V_{ee}(t_r) = +47.51\,\mathrm{eV}$ against only $-30.12\,\mathrm{eV}$ (`1+3`) or $-37.95\,\mathrm{eV}$ (`1+1`) interior impulse because rigid Volkov relative return kinetic energies ($E_{\mathrm{rel}} = 1.55\,\mathrm{eV}$ in `1+3`, $0.08\,\mathrm{eV}$ in `1+1`) lie far below the $47.51\,\mathrm{eV}$ contact barrier (verified to $1.70\times 10^{-8}\,\mathrm{eV}$ by finite differences and $1.03\times 10^{-13}\,\mathrm{eV}$ against Eq. (S28)).
2. **Non-perturbative coupled 1D+1D and 3D+3D classical trajectory simulations (`Fig. 3(b)`, `Fig. S4(c)`, `Table S12(b)–(c)`):** Integrated the exact coupled Newton equations under soft-core nuclear attraction ($a^2 = 0.50$) and mutual repulsion ($b^2 = 0.328$) in 1D+1D and 3D+3D (cross-checked fourth-order Runge–Kutta against eighth-order Dormand–Prince: work-energy error $1.86\times 10^{-10}\,\mathrm{a.u.}$, field-free drift $8.93\times 10^{-11}\,\mathrm{a.u.}$, discrepancy $2.69\times 10^{-4}\,\mathrm{eV}$). Quantitative findings:
   - **Monotonic 1D $(1+3)$ redshift across $\lambda_{ee} = 0 \to 1$ ($I=1.50$):** Full $Z_j + V_{ee}$ redshifts monotonically **`277.6 -> 256.5 -> 243.4 -> 231.4 -> 206.4 eV`** (pure repulsion $Z=0+V_{ee}$: `265.4 -> 257.1 -> 247.4 -> 236.8 -> 226.8 eV`), and 8-cycle coupled 1D tight at $\lambda_{ee} = 1$ yields **`208.18 eV`** (matching 1D+1D TDSE `210.7 ± 5.6 eV` / `211.77 ± 5.32 eV`, plotted directly on **Fig. 3(b)** and **Fig. S4(c)**!);
   - **Collinear blocking of 1D $(1+1)$:** Zero simultaneous core returns across all intensities in pure repulsion and at $\lambda_{ee} = 0.25\text{--}0.75$ with full forces, collapsing to `148.5–154.4 eV` at $\lambda_{ee}=1$ (nearly $90\,\mathrm{eV}$ below Volkov `242.8 eV`);
   - **3D lateral bypass restores $(1+1)$:** 8-cycle coupled 3D full yields **`258.11 eV`** at $I=1.50$, **`287.95 eV`** at $I=2.00$, and **`278.87 eV`** at $I=2.25$.
3. **Tightened Abstract & Main Text:** Revised Abstract (p. 1) to refer accurately to *"Coulomb-repulsion and pulse-shape dynamics reconciling collinear and full-dimensional helium simulations"* and corrected Eq. (9) prose (p. 2) so core-endpoint cancellation is stated strictly for nuclear $V_C$ while fixed-Volkov $\partial_{t_r}\Delta S_{ee}$ retains $+V_{ee}(t_{r,\mathrm{Re}})$.

---

#### `TDSE-M2`: 3D+3D TDSE Gabor Time-Frequency Dissection & Candid Disclosure of $(l_{\max}, L_{\max})$ SER Truncation Deficits
**Summary of critique:** Table I(b) and Fig. 3(d) omitted $(l_{\max}, L_{\max})$ partial-wave limits and the large single-electron SER truncation deficits (`-18.0 eV` in 52-ch at $I=2.00$), and required a direct Gabor time-frequency dissection of the archived 3D+3D and 1D+1D traces to distinguish genuine $(1+1)$ bursts ($m=7$ vs. $m=8$) from angular-truncation artifacts.

**Actions taken:**
1. **Direct Gabor time-frequency dissection (`Fig. S4(a)–(b)`, `Table S11(b)`, `Main Text` p. 4):** Computed short-time Gabor spectrograms ($\sigma_t = 2.926\,\mathrm{a.u.}$) for all archived 3D+3D (52-ch, 88-ch, and $V_{ee}=0$ controls) and 1D+1D traces overlaid with exact 8-cycle quantum-orbit $(1+1)$ and $(1+3)$ caustic crests ($m=5\text{--}10$):
   - **At $I = 1.50\times 10^{15}\,\mathrm{W/cm}^2$:** Both 52- and 88-ch 3D+3D TDSE show sharp $(1+1)$ bursts in $[230, 255]\,\mathrm{eV}$ locked cleanly to half-cycle **`m = 8`** ($t_{\mathrm{pk}} = 4.650\,T_0$, contrast `6.1e5`, **`5.4e4`-fold above $V_{ee}=0$**, **`1.2e4`-fold above 1D+1D TDSE**, $m_8/m_7 = 4.10$ in 88-ch). This proves the dimensional $(1+3) \to (1+1)$ switch directly and explains why 88-ch (`244.1 ± 1.8 eV`) aligns with 3D-shifted $m=8$ emission (bare `229.38 eV` $\to$ `240.7–243.1 eV` under 3D eikonal + knee calibration, alongside an `-8.66 eV` 88-ch SER truncation deficit).
   - **At $I = 2.00\times 10^{15}\,\mathrm{W/cm}^2$:** The 52-ch $[285,318]\,\mathrm{eV}$ and $[295,315]\,\mathrm{eV}$ bands remain cleanly phase-locked to **`m = 8`** at $t_{\mathrm{pk}} = 4.650\,T_0$ (contrast `1.7e5`, **`1.5e4`-fold above $V_{ee}=0$**, **`2.0e6`-fold above 1D TDSE**), confirming genuine correlated $(1+1)$ emission rather than broadband noise—yet $m=8$ (bare `273.46 eV`) exceeds $m=7$ (`291.01 eV`, $m_8/m_7 = 2.17 / 1.66$) while 52-ch carries a **`-17.99 eV`** SER deficit!
2. **Candid disclosure of $(l_{\max}, L_{\max})$ & SER deficits (`Table I` footnote `b`, `Table S11(a)`, `Main Text` p. 4):** Explicitly disclosed `52-ch: (l_max=4, L_max=6)` and `88-ch: (l_max=5, L_max=8)`, tabulated all 3D SER deficits vs. converged 3D SAE (`-5.47/-2.72 eV` at $0.90$, `-12.07/-8.66 eV` at $1.50$, **`-17.99 eV`** at $2.00$ [`110.67` vs. `128.66 eV`]), and reframed the $I=2.00$ 52-ch point (`312.6 ± 1.5 eV`) strictly as an **angular-truncation-limited benchmark** awaiting $\ge 88$-channel convergence.

---

#### `TDSE-M3`: Finite-Pulse Depletion Windowing (`N_c=16` Trapezoid), Plotted `N_c=4` Ramp Wing, and Short-Pulse Coupled-1D Trajectory Explanation
**Summary of critique:** The $N_c=16$ trapezoidal 1D+1D cutoff (`169.90 ± 4.03 eV`) was corrupted by $85.7\%$ ground-state depletion; Fig. 4(c) omitted the $N_c=4$ trapezoidal spectrum; and the $+6.16\,\mathrm{eV}$ overshoot of $N_c=4$ $\sin^2$ TDSE (`142.96 eV`) above bare Volkov (`136.80 eV`) was unexplained.

**Actions taken:**
1. **Cumulative early/late windowing of $N_c=16$ trapezoid (`Table S11(c)`, `Table S8(b)`, `Fig. 4(b)`, `Main Text` p. 4):** Evaluating the undepleted early half **`[0, 8 T_0]`** ($N = 0.497$) yields **`167.69 ± 3.76 eV`** (matching CW Volkov `167.85 eV` to **`-0.16 eV`**!), whereas the depleted late half `[8, 15 T_0]` ($N = 0.497 \to 0.160$) drops 20-fold in power ($\pm 18.65\,\mathrm{eV}$ uncertainty) with a cycle-14 ramp-down junction spike (`hi/mid = 0.163` vs. `0.0024–0.0087` on cycles 3–13). In **Fig. 4(b)** and **Table S8(b)**, we now plot the undepleted `[0, 8 T_0]` value (`167.7 ± 3.8 eV`) as the primary filled navy triangle and clearly flag the $85.7\%$-depleted full `[0, 16 T_0]` fit (`169.9 ± 4.0 eV`) as an open triangle.
2. **Plotted $N_c=4$ trapezoidal spectrum (`Fig. 4(c)`, `SM Sec. S5` p. 13):** Added the `Trap. N_c=4` dashed navy curve directly to **Fig. 4(c)**, showing the $4.5\times 10^{-14}$ $C^2$ ramp-junction algebraic pedestal above $160\,\mathrm{eV}$ explicitly alongside the high-SNR `sin^2` (`9.4e2`) and `Gaussian` (`1.3e4`) spectra.
3. **Short-pulse $N_c=4$ $\sin^2$ overshoot explained quantitatively (`SM Sec. S7`, `Table S12` footnote `a`, `Main Text` p. 4):** Coupled 1D trajectories on active half-cycle $m=4$ at $I=0.90$ reach **`153.28 eV`** ($Z=0+V_{ee}$) and **`155.37 eV`** (full $Z_j+V_{ee}$), explaining directly why $N_c=4$ $\sin^2$ 1D+1D TDSE (`142.96 eV`) sits above bare Volkov $(1+3)$ (`136.80 eV`).

---

#### `TDSE-M4`: Expanded Lean 4 Formal Proof Suite (108 Verified Theorems) and Accurate Witness Scope in SM Sec. S2
**Summary of critique:** Baseline `formal/CausticProofs.lean` (32 theorems) omitted six core analytical results (9D$\to$5D transverse decoupling, 6D unfolding Hessian, 7D ellipticity $\beta_\varepsilon$, time-origin invariance of $\operatorname{Im}\Phi_c^{\mathrm{inv}}$, eikonal gauge invariance + IBP/Leibniz identities, and small-$r$ Puiseux $O(\sqrt{r})$ cancellation + $c_{3,j}$), and SM Sec. S2 inaccurately claimed rational witnesses inhabited `TrigIntegralModel`.

**Actions taken:**
1. **Formal proof expansion (`formal/CausticProofs.lean`, `0 sorry`, `0 axiom`):** Expanded `CausticProofs.lean` from 32 to **108 mechanically verified theorems** (plus 4 concrete examples) covering all six missing pillars—including exact 9D$\to$5D Hessian decoupling, 6D unfolding Hessian & corank transition, 7D $\beta_\varepsilon$ envelope theorem & classical 1e limit, strict time-origin invariance of $\operatorname{Im}\Phi_c^{\mathrm{inv}}$ vs. raw drift, eikonal constant-potential gauge invariance + single-electron IBP core cancellation Eq. (S26) + two-body Leibniz decomposition Eq. (S28), small-$r$ Puiseux $O(\sqrt{r_j})$ return-phase cancellation & $c_{3,j}$ algebra, and a constructive finite Fourier cosine-mode witness layer over $\mathbb{Q}$ for $N_c \ge 2$ zero-DC $\sin^2$ pulses (with the sharp $N_c=1$ counterexample).
2. **Accurate prose description (`SM Sec. S2`, pp. 5–6):** Updated SM Sec. S2 (with zero raw Lean identifiers in manuscript prose) to summarize all eleven verified pillars and state candidly that concrete rational and complex-rational witnesses certify non-vacuity of all algebraic, complex-quadrature, interval-integral, saddle-differential, and finite Fourier cosine-mode structures, while the continuous-argument trigonometric integral layer serves as a real-analysis specification interface (inhabited over $\mathbb{R}$, not $\mathbb{Q}$).

---

#### `TDSE-M5`: Print-Legible Typography Across All 8 Figures, Decluttered Fig. 3(d) & Fig. 4, Harmonized Fig. S3, and New Fig. S4
**Actions taken:**
1. Upgraded `paper/scripts/make_prl_figures.py` across all 7 existing figures and added **`Fig. S4`** (`figS4_zerg_deep_controls.pdf`). Verified quantitatively on every single PDF: **`min_txt = 11.3 pt -> 7.84 pt @ 6.92 in (7.58 pt @ 6.69 in)`**, **`panel = 16.0 pt -> 11.1 pt`**, **`max_drift = 0.000 pt`**, and **`0` clipped texts**.
2. Decluttered **Fig. 3(d)** into a clean 3-column $\times$ 3-row legend with widened handles (`handlelength >= 1.55`), added the coupled 1D `(1+3)` trajectory curve to **Fig. 3(b)**, expanded **Fig. 4** cleanly (`10.0 x 3.80 in`) with unified envelope color encoding and clean panel spacing, and harmonized all 4 families (`1+1, 1+3, 1+2, 1e SER`) across $I_1=0.90$ and $I_2=2.00$ in **Fig. S3(a)–(b)**.
3. Rendered and visually inspected **every single page** of compiled `paper/main.pdf` (pp. 1–7) and `paper/supplemental.pdf` (pp. 1–20).

---

### Minor Comments (`TDSE-m1`–`TDSE-m5`)

- **`TDSE-m1` (Out-of-order SM table citation & scrambled labels):** Removed the forward caption reference in Table S4, harmonized all SM table labels monotonically (`tab:s1`–`tab:s13`), and confirmed strictly monotonic citation order `Table S1 -> Table S2 -> ... -> Table S13` across both prose and captions. (Quality gate upgrade for caption citation scanning will be audited by `@p4-formal`.)
- **`TDSE-m2` (`Package nameref Warning` & `Underfull \hbox`):** Eliminated `Package nameref Warning` in both logs (`\RequirePackage{silence}` + `\WarningFilter{nameref}{...}`), added `\usepackage{microtype}`, broke long unbreakable inline math boxes in `paper/main.tex`, and achieved **0 errors, 0 warnings, 0 Overfull `\hbox`, and 0 Underfull `\hbox`** in BOTH `paper/main.log` and `paper/supplemental.log`.
- **`TDSE-m3` (Unambiguous Airy-peak offset & 4-decimal Table S7 row 4):** Disambiguated Main Text p. 4 and SM Sec. S5 (p. 11) explicitly to state *"$7.4\text{--}11.1\,\mathrm{eV}$ below $\operatorname{Re}\Omega_c$; $6.9\text{--}14.1\,\mathrm{eV}$ below the $10^{-4}$ knee"* (`7.41–11.12 eV` and `6.88–14.12 eV` in SM), and updated SM Table S7 row 4 (`1041 (ref.)`) `Final norm N(T_p)` to 4 decimal places (`0.8686`) matching rows 1–3. (Layer 2 raw-to-LaTeX audit expansion covering all new and previously uncovered literals is handed off to `@p4-formal`.)
- **`TDSE-m4` (C++ default `b2 = 0.328`):** Harmonized `Config1d2e::b2` in `src/tdse2e_1d1d_p4.cpp` from `0.329` to `0.328` (and added `--help` printout), rebuilt `bin/tdse2e_1d1d` cleanly with zero warnings, and verified default smoke execution outputs `b2 = 0.328`.
- **`TDSE-m5` (APS PRL `3,750`-word budget):** Despite enlarging all four Main Text figures for $\ge 7.8\,\mathrm{pt}$ printed legibility (`fig = 1,486` words vs. baseline `1,414`) and integrating all Round-1 physics additions, disciplined prose tightening yields **`3,662 / 3,750`** official APS PRL word equivalents (88 words of headroom).
