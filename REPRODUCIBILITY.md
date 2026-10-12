# Reproducibility

All experiments are deterministic (fixed seeds, single-threaded NumPy/SciPy) and were run from the `experiments/` directory
of the code archive with `python3 <script>`.  Every script has a `--quick` flag (< 2 min) that exercises the whole pipeline
on a reduced grid.  Outputs are written to `results/aistats/` (CSV, one row per configuration/iteration with every parameter
as a column) and `figures/aistats/` (PDF + PNG).

## Environment
* Hardware: 2 x Intel Xeon @ 2.10 GHz (shared virtual machine), 7 GB RAM, Linux 6.18 (x86_64, glibc 2.39).  One process at a time.
* Python 3.11.15, numpy 2.4.4, scipy 1.17.1 (LP solver: HiGHS via `scipy.optimize.linprog`, `highspy` 1.15.1, methods
  `highs-ds` and `highs-ipm`), pandas 3.0.2, matplotlib 3.10.9.  cvxpy 1.9.3 / clarabel 0.11.1 are installed but used only by
  the v0.2 cross-check `exp1_sdp.py`, not by any `aistats_*.py` script.
* No GPU, no randomness from parallelism.  Threads: default BLAS threading on 2 cores; results are insensitive to it (all
  reported quantities are exact finite arithmetic or seeded sampling).

## Correctness gates
```
python3 exp0_tests.py          # 8 tests, ALL PASS (2.0-2.3 s); test 7 needs kernel_reference.py (v0.1 reference, included)
python3 audit_extra_tests.py   # 5 additional tests T9-T13 (AUDIT), ALL PASS
```
`exp0_tests.py` test 7 imports `kernel_reference.py` from the `experiments/` directory (the file is included there).

## Commands, seeds and wall times (this machine)

| step | command | seeds | wall time | outputs |
|---|---|---|---|---|
| E5 learning | `python3 aistats_e5_learning.py` (10 teachers, 400 steps, S in {0,100,1000,10000}) | teachers `default_rng([seed, 5, kind])`, seed = 0..9; shot noise `default_rng([seed, B, shots, window index, model])` | 174 s | `e5_learning.csv` (55 MB, thinned iterations), `e5_learning_summary.csv`, `e5_lr.csv`, `fig_e5_*` |
| E5 theorem-conformant | `python3 aistats_e5_conformant.py` (5 teachers, lr = 1/(beta^2 m), T = 400, S in {0,100,1000}) | same teacher seeds 0..4; noise `default_rng([seed,16,shots,window index,7])` | 6 s | `e5_conformant*.csv`, `fig_e5_conformant` |
| E3 robustness | `python3 aistats_e3_robustness.py` | window-noise draws `default_rng([B, model, hash(window) % 10000])` (20 draws); unconstrained multistart `default_rng(2027 + B)` | 47 s | `e3_robustness.csv`, `e3_robustness_agg.csv`, `fig_e3_robustness{,_all}` |
| E1 eta sweep | `python3 aistats_e1_eta_sweep.py` (`--figures_only` re-renders) | deterministic (tuners, LP, L-BFGS from fixed starts) | 383 s | `e1_eta_sweep.csv`, `e1_eta_sweep_table.csv`, `fig_e1_eta_sweep` |
| E1b truncated objective | `python3 aistats_e1b_truncated.py` and `python3 aistats_e1b_truncated.py --Qcap 1.5 --configs 32:24,32:32 --tag _Qcap1.5` | Ising instances `exp4_hamiltonians.rng = default_rng(4)` (same stream as Exp 4 of v0.2) | 186 s + 270 s | `e1b_truncated_{windows,lp,instances,floor}{,_Qcap1.5}.csv`, `fig_e1b_truncated{,_Qcap1.5}` |
| E8 N = 64 | `python3 aistats_e8_N64.py` | deterministic | 271 s | `e8_N64.csv` |
| E2 geometry | `python3 aistats_e2_geometry.py` | deterministic | 756 s | `e2_geometry.csv`, `fig_e2_geometry` |
| numbers for the paper | `python3 aistats_paper_numbers.py` | -- | 2 s | `paper_numbers.md` |
| paper figures | `python3 aistats_paper_figures.py` | -- | 20 s | `fig_e1_eta_sweep`, `fig_e5_main{,_1col,_2col}`, `fig_e1b_cert_vs_realised`, `fig_e3_robustness{,_all}` |

v0.2 material reused (not re-run): `results/exp12_windows.csv`, `results/exp12_extra.csv`, `results/windows/*.npy` (stored windows,
key `N{N}_B{B}_g{g}_{model}{m}__{name}.npy`), `results/exp4_hamiltonians.csv`, `results/exp5_qbm.csv`; produced by `exp12_windows.py`,
`exp4_hamiltonians.py`, `exp5_qbm.py` (their commands and timings are in `results/exp12_log.txt`, `results/exp12_extra_log.txt`,
`results/exp12_extras2_log.txt`).  Windows produced in this round are in `results/aistats/windows/` (same key convention; `taskaware`,
`best_found`, `trunc_opt`, `trunc_opt_Qcap1.5`, `pure_unconstrained`, and re-tuned classical windows).

## Conventions and evaluation
* `Setup(N, beta, g, Emin, Emax, jlo, jhi)` in `taqpe.py`; Model A = frozen decoding (accept g <= j/N <= 1-g, reference E_min);
  Model B = extended decoding (j_lo = max(1, ceil(gN) - m), j_hi = N-1, reference at the lowest accepted decoded energy).
* Windows are tuned on the training grid (8N+1 energies) and every reported Omega is on the held-out grid (128N+1 energies plus local
  refinement of both extrema, `exp12_windows.evaluate`).  far_share = sup_E q_far/q with D = 4 bins.
* LP: `autocorr_lp.solve_lp` (HiGHS dual simplex, positivity sampled at 64N points with cutting planes at the exact minima of p, at most
  8 rounds, coefficients pruned at 1e-13 relative); a value is called certified only if Omega_lp > 1e-5 and the exact evaluation of the
  LP's own solution agrees within 5 %.
* Learning experiment: exact diagonalisation of the student (2^6 = 64 or 2^4 = 16 levels); the accepted state is the exact
  sum_a W(E_a) Pi_a / norm; finite shots are multinomial draws from the accepted eigenstate distribution; each accepted eigenstate
  contributes its exact generator expectations <a|A_l|a> (stated simplification for the non-diagonal TFIM generators).

## Known limitations recorded in the logs
* r-domain LP: unreliable below Omega ~ 1e-5 (positivity repair and HiGHS tolerances), i.e. no certificate for N = 32, g = 0.1 Model B
  at any B, nor for N = 64; fails outright for the truncated problem at N = 32, B >= 24.
* Learning at eta = 1.25 (B = 32): after 400 projected-GD steps the optimisation error (~1e-3) exceeds every smooth window's bias.
* The truncated-objective optimum at N = 32 is a best-found f-domain window (augmented-Lagrangian-style penalty schedule), not certified.
