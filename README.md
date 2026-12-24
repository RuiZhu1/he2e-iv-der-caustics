# Project 4: Two-Electron DER Quantum-Orbit Caustics (`he2e-iv-der-caustics`)

Semiclassical trajectory-coalescence (caustic) theory, generalized two-electron Lewenstein cutoff corrections, four-branch catastrophe unfolding, Coulomb/V_ee and pulse-shape shifts, and TDSE benchmarks targeting *Physical Review Letters*.

- `legacy_code/`: Read-only reference snapshot of verified Papers I & II solvers, bibliography, and LineShine 3D+3D benchmarks. **Do not modify.**
- `notes/`: Analytical derivations (`notes/theory.md`).
- `formal/`: Lean 4 formal algebraic/calculus proofs (`formal/CausticProofs.lean`).
- `src/`: Modular, OOM-guarded numerical solvers (`4.0 GiB` combined ceiling, `2.00 GiB` per-process `prlimit --as`).
- `tests/`: Automated verification suites (starting with Gate #1 SER recovery `3.17 Up + 1.32 Ip`).
- `results/`: Verified machine-readable outputs, convergence tables, and `PHASE1_HANDOFF.md`.
- `paper/`: REVTeX 4.2 PRL manuscript, Supplemental Material, publication figures, and peer-review reports.
