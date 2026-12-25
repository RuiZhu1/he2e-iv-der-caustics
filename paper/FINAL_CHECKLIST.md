# Physical Review Letters — Final Pre-Submission & Zerg Two-Referee Sign-Off Checklist

**Title:** *Quantum-Orbit Caustics and the Generalized Two-Electron Lewenstein Cutoff Law in Double-Electron Recombination*  
**Authors:** Rui Zhu and Marcelo F. Ciappina  
**Target Journal:** *Physical Review Letters* (REVTeX 4.2 `aps,prl,reprint`) + Companion *Supplemental Material*  
**Final Referee Verdict:** **UNANIMOUS TWO-REFEREE ACCEPTANCE (`P4_SIGNED_OFF`)** following an independent dual-specialist *Physical Review Letters* Zerg Referee–Revision–Verification campaign (`paper/review_round_1_sfa.md` + `paper/review_round_1_tdse.md` $\to$ `src/p4_deep_controls.py` + `results/zerg_audit/p4_deep_controls.json` + `formal/CausticProofs.lean` [108 theorems] + `paper/response_round_1.md` $\to$ unanimous Round-2 sign-off in `paper/review_round_2_sfa.md` and `paper/review_round_2_tdse.md`).

---

## 1. Final Manuscript, Word Budget & Deterministic Gate Metrics

| Metric / Verification Gate | Final Verified Value | Limit / Target | Status |
| :--- | :--- | :--- | :--- |
| **Main Letter (`paper/main.pdf`)** | **7 pages** (Eqs. 1–9, Figs. 1–4, Table I, 47 refs) | Clean REVTeX 4.2 `aps,prl,reprint` | **PASS** |
| **Official APS PRL Word Equivalent** | **3,662 / 3,750 words** (`text=1197, inlines=436, caps=204, eq=144 [9r], fig=1486, tab=195 [13l]`; `88` words headroom; `2,901` legacy) | $\le 3,750$ words | **PASS** |
| **Abstract Length** | **571 visible characters** (no displayed equations or citations) | $\le 600$ characters | **PASS** |
| **Supplemental Material (`paper/supplemental.pdf`)** | **20 pages** (Secs. S1–S7, Eqs. S1–S32, Figs. S1–S4, Tables S1–S13, 12 refs) | Standalone companion PDF | **PASS** |
| **Visual Page-by-Page PDF Inspection** | **27 / 27 rendered pages visually verified** (`main.pdf` pp. 1–7 + `supplemental.pdf` pp. 1–20 at `150 dpi`) | Zero float drift, clipping, or overlap | **PASS** |
| **LaTeX / BibTeX Compilation** | **0 errors, 0 LaTeX/package/class warnings (incl. `nameref`/`hyperref`), 0 Overfull `\hbox`, 0 `badness 10000` Underfull `\hbox`** | 0 errors / 0 warnings / 0 badboxes | **PASS** |
| **Layer 2 Raw-to-LaTeX Check (`scripts/audit_layer2_raw_to_latex.py`)** | **1,911 / 1,911 numerical assertions matched at strict half-ULP** (`0` discrepancies, `0` permissive OR fallbacks) | 100% strict half-ULP raw-data parity | **PASS** |
| **PRL Publication Quality Gate (`scripts/verify_prl_quality.py`)** | **82 / 82 deterministic checks passed** (`0` failed) | 100% pass (caption-inclusive monotonic citations, fonts, anti-slop, panel alignment) | **PASS** |
| **Vector Figure Print Craft (`paper/figures/*.pdf`)** | **8 / 8 vector PDFs** (`fig1`–`fig4`, `figS1`–`figS4`), `10.0 in` uniform canvas width, `0.000 pt` panel-letter drift, minimum printed text **$\ge 7.84\,$pt** (`6.92 in`) / **$\ge 7.58\,$pt** (`6.69 in`), panel letters $11.1 / 10.7\,$pt, `0` subplot titles, `0` interior callout boxes | APS two-column print legibility ($\ge 7.2\,$pt floor) | **PASS** |
| **Lean 4 Formal Proof Suite (`formal/CausticProofs.lean`)** | **108 / 108 verified theorems** (+ 4 concrete examples, `2,490` lines), `0 sorry`, `0` custom axioms (`[propext, Classical.choice, Quot.sound]` only) | Machine-verified 11-pillar algebra & constructive witnesses | **PASS** |
| **Bibliography Audit (`paper/refs.bib`)** | **47 / 47 verified citations**, `0` missing/duplicate keys, `0` `[VERIFY_REF]` tags | 100% DOI/ISBN/NIST/arXiv verification | **PASS** |
| **Deep-Control Memory & Compute Footprint (`src/p4_deep_controls.py`)** | **Peak combined RSS `231.22 MiB`** (`116.96 MiB` Python `ru_maxrss` + `114.26 MiB` C++ 1D+1D TDSE child; wall time `157.9 s`) | Strictly within OOM guardrails (`< 4,096 MiB` combined, `>= 3.5 GiB` `MemAvailable`) | **PASS** |

---

## 2. Zerg PRL Two-Referee Sign-Off Audit Trail

### Phase A — Independent Specialist Round-1 Reviews (Baseline `8f879ac`)
Two hostile anonymous *Physical Review Letters* referees independently audited the manuscript, compiled PDFs, solver codebase, raw JSON/CSV outputs, and formal proofs from first principles:
1. **Referee A (`@ref-p4-sfa` — Strong-Field Quantum Orbits, 2e-SFA, Catastrophe Optics & Elliptical HHG; `paper/review_round_1_sfa.md`):** Issued **Major Revision** with **6 Major (`SFA-M1`–`SFA-M6`)** and **6 Minor (`SFA-m1`–`SFA-m6`)** items probing Dyson causal ordering inversion ($\operatorname{Re}t_2 < \operatorname{Re}t_1$) and singlet exchange symmetry in `(1+1)` at $\eta > 1$, non-separable momentum-dependent Coulomb ($V_{ee}$) and hydrogenic $1s$ recombination vertices vs. 5D CFU Airy, negative $\alpha_I < 0$ in Be/Mg at $400\,\mathrm{nm}$ and Keldysh $\gamma_j$ validity boundaries, 6D unfolding emission-time coordinate dependence and complete self-contained CFU equations with finite $\operatorname{Im}\Omega_c$, weak-ellipticity 1e SER baselines and cross-paper Gaussian decay reconciliation, and the collinear 1D eikonal blueshift paradox plus APS word/typography limits.
2. **Referee B (`@ref-p4-tdse` — Beyond-Volkov Coulomb/$V_{ee}$ Dynamics, 1D+1D & 3D+3D TDSE, Formal Proofs & Print Craft; `paper/review_round_1_tdse.md`):** Issued **Major Revision** with **5 Major (`TDSE-M1`–`TDSE-M5`)** and **5 Minor (`TDSE-m1`–`TDSE-m5`)** items demanding exact Leibniz boundary-vs-impulse dissection and non-perturbative coupled 1D+1D / 3D+3D trajectory integrations, direct Gabor time-frequency orbit dissection of all archived 3D+3D (`52-ch` and `88-ch`) and 1D+1D TDSE traces alongside candid $(l_{\max}, L_{\max})$ single-electron SER truncation disclosure, cumulative early/late time-windowing of the $85.7\%$-depleted $N_c = 16$ trapezoidal run and direct display of the $N_c = 4$ ramp-junction wing, expansion of `formal/CausticProofs.lean` across six unformalized derivations and constructive Fourier pulse witnesses, and upgraded print typography (`>= 7.2 pt` at `6.69 in`) and strict half-ULP Layer-2 coverage.

### Phase B — Deep-Control Simulation, Formal Proof Expansion & Manuscript Revision
- **Deep Physics Controls (`src/p4_deep_controls.py` $\to$ `results/zerg_audit/p4_deep_controls.json`, `p4_deep_controls.csv`, `p4_gabor_data.npz`; new SM Sec. S7, Fig. S4, Tables S11–S13):**
  - *Control C1 (`TDSE-M1`, `SFA-M6`):* Exact Leibniz decomposition [SM Eq. (S28), Table S12(a)] proved that rigid closed-return Volkov orbits carry $E_{\mathrm{rel}} = 1.55\,\mathrm{eV}$ (`1+3`) and $0.08\,\mathrm{eV}$ (`1+1`) $\ll +47.51\,\mathrm{eV}$ contact barrier, leaving $+17.39 / +9.56\,\mathrm{eV}$ uncompensated; RK4/DOP853 coupled 1D+1D and 3D+3D trajectories (`work-energy err <= 1.86e-10 a.u.`, Fig. 3(b), Fig. S4(c), Table S12(b)–(c)) confirmed monotonic 1D `(1+3)` redshift ($277.6 \to 206.4\,\mathrm{eV}$ CW; $208.2\,\mathrm{eV}$ 8-cycle tight vs. $210.7\,\mathrm{eV}$ 1D TDSE), 1D `(1+1)` dynamical blockade, and 3D lateral bypass ($258.1\,\mathrm{eV}$ at $I = 1.50$).
  - *Control C2 (`SFA-M1`, `SFA-M2`):* Non-factorized 2D birth-time triangular Gauss–Legendre Cauchy quadrature (`n_b = 80` vs. `112` converged to $1.16 \times 10^{-14}$; $M_{\mathrm{ord}} + M_{\mathrm{anti}} = M_{\mathrm{fac}}$ to $1.1\text{--}8.2 \times 10^{-5}$; Table S13, Fig. S4(d)) proved that strict $\operatorname{Re}t_1 \le \operatorname{Re}t_2$ ordering in `(1+1)` introduces a smooth complex Stokes factor ($|M_{\mathrm{ord}}|/|M_{\mathrm{fac}}| = 0.729\text{--}0.799$, doubled under singlet exchange Eq. (S15)) with `1.44%–1.77%` CFU Airy error and `+0.26 to +0.37 eV` shoulder invariance, while momentum-dependent screened-Coulomb ($\kappa_b \in \{0.5, 1.0, 2.0\}\,\mathrm{a.u.}$) and hydrogenic $1s + V_{ee}$ vertices stay within `0.30%–2.30%` of 5D CFU Airy (`|\Delta\Omega_{\mathrm{knee}}| <= 0.14 eV` Coulomb, `-0.54 / -0.57 eV` hydrogenic at $I = 1.50$).
  - *Control C3 (`TDSE-M2`, `TDSE-M3`):* Gabor STFT ($\sigma_t = 2.926\,\mathrm{a.u.}$, Fig. S4(a)–(b), Table S11(a)–(b)) verified sharp phase-locked $m = 8$ ($t_{\mathrm{pk}} = 4.650\,T_0$) `(1+1)` bursts in 3D+3D TDSE ($1.2 \times 10^4$-fold above 1D at $I = 1.50$, $m_8/m_7 = 4.10$ in 88-ch reconciling `244.1 ± 1.8 eV`; $2.0 \times 10^6$-fold above 1D at $I = 2.00$), disclosed 52-ch $(4,6)$ and 88-ch $(5,8)$ SER truncation deficits (`-5.47/-2.72`, `-12.07/-8.66`, `-17.99 eV`), and resolved the $N_c = 16$ trapezoidal early undepleted $[0, 8\,T_0]$ cutoff (`167.69 ± 3.76 eV`, `-0.16 eV` vs. CW `167.85 eV`) vs. depleted cycle-14 ramp-spike inflation (`Table S11(c)`, `Fig. 4(b)`–`(c)`).
  - *Controls C4, C5 & `SFA-m1/m2` (`SFA-M3`–`SFA-M5`, `SFA-m1`–`SFA-m2`):* Verified all 45 Table S2 $\alpha_I$ slopes by 4-pt FD to $\le 9.84 \times 10^{-11}$ with $\gamma_1/\gamma_2$ columns and Be/Mg $L$-contour dissections; added exact 1e SER ellipticity rows, `[0, 0.25]` vs. $\varepsilon \to 0$ fits, $\alpha_{\mathrm{DER}}/\alpha_{\mathrm{SER}} = 2.15\text{--}2.75$, and exact Paper II nominal-$I = 0.9000$ `[0, 0.30]` reconciliation (`Table S10`, `Fig. S3`); printed complete 1e/2e CFU equations [SM Eqs. (S8)–(S10), (S22)] matching Python `M_unif` to $\le 7.95 \times 10^{-15}$; and documented higher CW returns ($\kappa_{1+4} = 4.8473, \kappa_{1+5} = 5.3525, \kappa_{3+3} = 4.8086$) and Fig. 2(d) $\sigma_t$ suppression/windowing.
- **Formal Proof & Audit Hardening (`formal/CausticProofs.lean`, `scripts/audit_layer2_raw_to_latex.py`, `scripts/verify_prl_quality.py`, `src/tdse2e_1d1d_p4.cpp`):** Expanded Lean 4 proofs from 32 to **108 theorems** (+ 4 concrete examples, constructive `CosPoly` Fourier pulse algebra, concrete `Rat`/`Cplx Rat` witnesses), upgraded Layer-2 raw-to-LaTeX audit from 1,224 to **1,911 strict half-ULP checks**, expanded the PRL quality gate from 70 to **82 checks** (enforcing $\ge 7.2\,$pt printed font floor, caption-inclusive monotonic citations, and zero warnings/badboxes), and harmonized `--b2 0.328` in `src/tdse2e_1d1d_p4.cpp`.

### Phase C — Unanimous Round-2 Independent Verification & Acceptance
- **Referee A (`@ref-p4-sfa`, `paper/review_round_2_sfa.md`):** Independently verified all 12 items (`SFA-M1`–`SFA-M6`, `SFA-m1`–`SFA-m6`), confirmed machine-precision equivalence ($\le 7.95 \times 10^{-15}$) of printed SM CFU Eqs. (S8)–(S10) & (S22) against `src/ser_caustics.py` and `src/der_caustics.py`, visually inspected all 27 rendered PDF pages, and recommended **ACCEPT AS IS**.
- **Referee B (`@ref-p4-tdse`, `paper/review_round_2_tdse.md`):** Independently verified all 10 items (`TDSE-M1`–`TDSE-M5`, `TDSE-m1`–`TDSE-m5`), re-ran the Lean 4 compiler, `1,911/1,911` half-ULP audit, `82/82` quality gate, and C++ CLI verification, visually inspected all 27 rendered PDF pages, and recommended **ACCEPT AS IS**.

*(Earlier single-referee preparation artifacts remain archived in `paper/review_round_1.md`, `paper/review_round_2.md`, `paper/response_round_2.md`, `paper/review_round_3.md`, and `results/referee_r1_controls.json`.)*

---

## 3. Complete Citation Verification Status (47 / 47 Verified — 0 `[VERIFY_REF]` Remaining)

Out of **47** bibliography entries in `paper/refs.bib`:
- **31 entries** match verified `legacy_code/p1_refs.bib` verbatim (enforced deterministically by `scripts/verify_prl_quality.py`).
- **1 entry** (`SM`, Main Ref. [31]) is the standard APS publisher Supplemental Material note (covering SM Secs. S1–S7 and citing SM-exclusive Refs. [43–47]).
- **15 external entries** were verified online via CrossRef (`api.crossref.org`), OpenAlex (`api.openalex.org`), OpenLibrary (`openlibrary.org`), PubMed/NIH, and official NIST documentation (`nist.gov`), with zero `[VERIFY_REF]` placeholders remaining:

| # | BibTeX Key | Main / SM Cite | Verified Reference Details | Verified DOI & Status |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `Salieres2001Science` | [4] / [S2] | P. Salières *et al.* (11 authors), *Science* **292**, 902–905 (2001) | **VERIFIED** (`10.1126/science.108836`, CrossRef + PubMed/NIH) |
| 2 | `Amini2019RPP` | [5] / [S3] | K. Amini *et al.* (25 authors), *Rep. Prog. Phys.* **82**, 116001 (2019) | **VERIFIED** (`10.1088/1361-6633/ab2bb1`, CrossRef + OpenAlex) |
| 3 | `Faria2002PRA` | [7] / [S5] | C. Figueira de Morisson Faria, H. Schomerus, and W. Becker, *Phys. Rev. A* **66**, 043413 (2002) | **VERIFIED** (`10.1103/PhysRevA.66.043413`, CrossRef) |
| 4 | `Raz2012NatPhot` | [8] / — | O. Raz, O. Pedatzur, B. D. Bruner, and N. Dudovich, *Nat. Photonics* **6**, 170–173 (2012) | **VERIFIED** (`10.1038/nphoton.2011.353`, CrossRef) |
| 5 | `Facciala2016PRL` | [11] / — | D. Faccialà *et al.* (11 authors), *Phys. Rev. Lett.* **117**, 093902 (2016) | **VERIFIED** (`10.1103/PhysRevLett.117.093902`, CrossRef) |
| 6 | `NIST_ASD` | [32] / [S9] | A. Kramida, Yu. Ralchenko, J. Reader, and NIST ASD Team, *NIST Atomic Spectra Database (version 5.12)* (2024) | **VERIFIED & UPDATED** (`10.18434/T4W30F`, NIST official citation) |
| 7 | `Milosevic2002PRA` | [33] / — | D. B. Milošević and W. Becker, *Phys. Rev. A* **66**, 063417 (2002) | **VERIFIED** (`10.1103/PhysRevA.66.063417`, CrossRef) |
| 8 | `Faria2011JMO` | [34] / — | C. Figueira de Morisson Faria and X. Liu, *J. Mod. Opt.* **58**, 1076–1131 (2011) | **VERIFIED** (`10.1080/09500340.2010.543958`, CrossRef) |
| 9 | `Poston1978` | [35] / — | T. Poston and I. Stewart, *Catastrophe Theory and its Applications* (Pitman, London, 1978) | **VERIFIED** (Book, ISBN `0273010298`, OpenLibrary) |
| 10 | `Berry1980PO` | [36] / — | M. V. Berry and C. Upstill, *Prog. Opt.* **18**, 257–346 (1980) | **VERIFIED** (`10.1016/S0079-6638(08)70215-4`, CrossRef + OpenAlex) |
| 11 | `Chester1957PCPS` | [37] / [S4] | C. Chester, B. Friedman, and F. Ursell, *Math. Proc. Cambridge Philos. Soc.* **53**, 599–611 (1957) | **VERIFIED** (`10.1017/S0305004100032655`, CrossRef) |
| 12 | `Faria2005JPB` | [38] / — | C. Figueira de Morisson Faria and M. Lewenstein, *J. Phys. B* **38**, 3251–3271 (2005) | **VERIFIED** (`10.1088/0953-4075/38/17/014`, CrossRef) |
| 13 | `Smirnova2008PRA` | [39] / — | O. Smirnova, M. Spanner, and M. Ivanov, *Phys. Rev. A* **77**, 033407 (2008) | **VERIFIED** (`10.1103/PhysRevA.77.033407`, CrossRef) |
| 14 | `Antoine1996PRA` | [42] / [S12] | P. Antoine, A. L'Huillier, M. Lewenstein, P. Salières, and B. Carré, *Phys. Rev. A* **53**, 1725–1745 (1996) | **VERIFIED** (`10.1103/PhysRevA.53.1725`, CrossRef) |
| 15 | `Kopold2000OC` | [43] / [S8] | R. Kopold, W. Becker, and M. Kleber, *Opt. Commun.* **179**, 39–50 (2000) | **VERIFIED** (`10.1016/S0030-4018(99)00521-0`, CrossRef) |

---

## 4. Remaining Human Editorial Decision Items for Rui & Marcelo

1. **Grant Numbers & Funding Acknowledgments (`paper/main.tex` L169):** Insert specific grant numbers for the National Key Research and Development Program of China, Guangdong Provincial Key Laboratory, or any additional NSFC / GTIIT / Technion grants prior to APS portal upload.
2. **Preprint Status of Refs. [15] & [16] (`McSweeney2026arXiv`, `Marchisio2026arXiv`):** Confirm whether updated journal publication metadata or revised arXiv identifiers are available at the time of submission.
3. **Data Availability Policy (`paper/main.tex` L169):** Currently retains standard APS wording (*"The data that support the findings of this study are available from the authors upon reasonable request"*); update to an archival Zenodo or institutional DOI only if desired by the authors.
4. **Optional Future HPC Benchmark ($I = 2.00 \times 10^{15}\,\mathrm{W/cm}^2$, $\ge 88$-Channel 3D+3D Helium TDSE):** Main Table I(b) footnote `b`, Main L153, and SM Table S11(a) candidly frame the 52-channel $(l_{\max}=4, L_{\max}=6)$ 3D+3D TDSE point at $I = 2.00 \times 10^{15}\,\mathrm{W/cm}^2$ ($312.6 \pm 1.5\,\mathrm{eV}$, carrying a $-17.99\,\mathrm{eV}$ single-electron SER truncation deficit) as an angular-truncation-limited benchmark awaiting $\ge 88$-channel convergence. Should an 88-channel or higher-$l_{\max}$ full-3D run at $I = 2.00 \times 10^{15}\,\mathrm{W/cm}^2$ become available on an HPC cluster later, dropping that single point into Table I(b) and Fig. 3(d) is optional and requires zero changes to the theoretical framework.
