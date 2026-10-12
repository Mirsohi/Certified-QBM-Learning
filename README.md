# Learning Quantum Boltzmann Machines from Certified Phase-Estimation Gibbs Samplers

Code and data for the paper *Learning Quantum Boltzmann Machines from Certified Phase-Estimation Gibbs Samplers*
by Kourosh Mirsohi (Department of Computer Science, University of California, Irvine).

The paper analyses how a windowed quantum-phase-estimation (QPE) Gibbs sampler biases quantum Boltzmann machine (QBM)
training, designs the QPE window by convex optimisation, verifies it with interval arithmetic, and turns the verified
bounds into training-loss and evolution-cost guarantees. This repository holds the numerical core, the window design
and the learning experiments, with their results, stored windows and figures.

All scripts are run from the `experiments/` directory with `python3 <script>`; they write to `results/` and `figures/`.

## Quick start
```
pip install -r requirements.txt
cd experiments
python3 exp0_tests.py                    # correctness tests (about 2 s)
python3 audit_extra_tests.py             # additional tests
python3 aistats_e5_learning.py --quick   # every aistats_*.py script has a --quick flag (< 2 min)
```
All experiments are deterministic (fixed seeds, single-threaded NumPy/SciPy); see `REPRODUCIBILITY.md` for the full
commands, seeds, wall times and package versions.

## Contents
* `experiments/taqpe.py` -- numerical core: exact finite QPE kernel, distortion q(E), log spread Omega, rule A (standard)
  and rule B (extended) decoding, far-leakage quantities, window families and tuners, f-domain optimiser with analytic
  gradients, far-leakage penalty, thermally truncated objective.
* `experiments/autocorr_lp.py` -- autocorrelation-domain LP (Fejer-Riesz) with cutting-plane positivity and spectral
  factorisation (the window design of Section 5 of the paper).
* `experiments/espline.py`, `experiments/kernel_reference.py` -- helpers; `kernel_reference.py` is the independent
  reference implementation of the kernel used by test 7 of `exp0_tests.py`.
* `experiments/exp0_tests.py`, `experiments/audit_extra_tests.py` -- correctness tests.
* `experiments/exp12_windows.py`, `exp1_pareto.py`, `exp1_sdp.py`, `exp3_scaling.py`, `exp4_hamiltonians.py`,
  `exp5_qbm.py`, `make_figures.py`, `build_tables.py` -- first-round studies (tuned and LP windows over (N, B, g), Ising
  and TFIM Hamiltonians, QBM training); results in `experiments/results/*.csv`, stored windows in
  `experiments/results/windows/*.npy` (key `N{N}_B{B}_g{g}_{model}{m}__{name}.npy`).
* `experiments/aistats_*.py` -- the learning experiments of the paper: `aistats_e1_eta_sweep.py` (oracle quality vs
  eta), `aistats_e1b_truncated.py` (thermally truncated objective), `aistats_e2_geometry.py`, `aistats_e3_robustness.py`
  (perturbation benchmark), `aistats_e5_learning.py` and `aistats_e5_conformant.py` (QBM training with finite shots),
  `aistats_e8_N64.py`, `aistats_fig_q_profiles.py`, `aistats_paper_figures.py`, `aistats_paper_numbers.py`; shared
  helpers in `aistats_common.py`.
* `experiments/audit_*.py` -- consistency checks of theory against code (light compute).
* `experiments/results/aistats/` -- CSV outputs (one row per configuration or iteration, every parameter as a column),
  run logs and the stored windows of these experiments (`windows/*.npy`).
* `experiments/figures/aistats/` -- figures (PDF).
* `experiments/EXPERIMENT_LOG.md` -- per-experiment protocol, deviations, wall times and interpretation.
* `REPRODUCIBILITY.md` -- environment, commands, seeds and wall times.
* `requirements.txt` -- Python dependencies (NumPy, SciPy with HiGHS, pandas, matplotlib).

`experiments/results/aistats/e5_learning.csv` (55 MB) holds the per-iteration learning trajectories of experiment E5.

## Not yet included
The interval-arithmetic verification pipeline of Appendix B of the paper (the interval LP-bound checker, the FLINT/arb
continuum enclosures of the witnesses and of the tuned tapers, the design-selection, shifted-enclosure and full-chain
scripts, and the single entry point `verify_all.py`), together with the stored certificates, multipliers and enclosure
tables they produce, `paper_numbers.md` and `ARTIFACT_MAP.md`, will be added with the final version of the paper.
Appendix B documents the procedure, its remaining assumptions and the checker printout.

## Known limitation
`experiments/taqpe.py` is the first-round version of the numerical core. `aistats_e1b_truncated.py` additionally calls
`taqpe.optimize_pure_truncated_aistats`, an f-domain optimiser for the thermally truncated objective that was added to
the core afterwards and will be added together with the verification pipeline; the LP stage of that script runs, and all
of its stored outputs are included (`results/aistats/e1b_truncated_*.csv`, `results/aistats/windows/*trunc_opt*.npy`).
Every other script runs with the included core.

## Citation
If you use this code, please cite the paper (see `CITATION.cff`):
```
Kourosh Mirsohi. Learning Quantum Boltzmann Machines from Certified Phase-Estimation Gibbs Samplers. Preprint, 2026.
```

## Licence
MIT; see `LICENSE`.
