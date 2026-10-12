# Experiment log (2026-09-27)

All commands run from `experiments/` on 2 CPUs.  New code: `aistats_common.py` (shared helpers, palette),
`aistats_e5_learning.py`, `aistats_e3_robustness.py`, `aistats_e1_eta_sweep.py`, `aistats_e1b_truncated.py`,
`aistats_e8_N64.py`, `aistats_e2_geometry.py`.  Two helper functions were appended to `taqpe.py` under
a marker comment (`optimize_pure_truncated_aistats`; nothing above the marker was modified).
`exp0_tests.py`: ALL 8 PASS before and after the additions (2.0-2.3 s).
Outputs: `results/aistats/*.csv` (+ `*_log.txt`), windows in `results/aistats/windows/` (same key convention as
`results/windows/`), figures in `figures/aistats/` (PDF + PNG).  Every script has `--quick`, fixed seeds, and writes all
parameters as CSV columns.  Conventions unchanged (Setup, Model A/B, absolute-throughput gauge, far_D = 4, far_delta = 1e-3,
held-out grid 128N+1 with local refinement via `exp12_windows.evaluate`).

Colour palette (all figures): Kaiser #2a78d6, Kaiser+ramp #eb6834, Chebyshev #8c4a1e, DPSS #eda100, certified/task-aware
#1baf7a, best pure #008300, rect #7a7a7a, exact black; extras: LP/f-domain without leakage constraint #e87ba4,
DPSS+ramp #b05bd6, truncated-objective optimum #d64ea6.

---------------------------------------------------------------------------------------------------------------------

## 0. Correctness gate

`python3 exp0_tests.py` -> ALL PASS in 2.3 s (kernel positivity 1e-15, statevector agreement 1e-16, gauge 1e-17,
ramp covariance 1e-14, trace bound never violated (max ratio 0.99999), mixed = randomisation 1e-15, reference impl. 1e-13,
analytic gradient 5e-10).  Re-run after appending to taqpe.py: ALL PASS.

---------------------------------------------------------------------------------------------------------------------

## 1. E5 -- teacher/student QBM training, tight enclosure, finite shots, resource axis  (PRIORITY 1, DONE)

Command: `nohup python3 aistats_e5_learning.py > results/aistats/e5_learning_log.txt` -- wall time 174 s (10 seeds, 400 steps,
4 shot levels, 11 oracles x 2 teachers x 2 eta).  Outputs: `e5_learning.csv` (per-iteration rows, thinned: every iteration
< 100, then every 4th, plus 150 and 399), `e5_learning_summary.csv` (one row per (teacher, B, model, window, shots)),
`e5_lr.csv` (step-size tuning), figures `fig_e5_main` (paper figure), `fig_e5_model{A,B}_S{0,100,1000,10000}`,
`fig_e5_final_vs_shots`.

Protocol (as in the brief unless marked DEVIATION):
* Teachers: Ising n=6 ring+fields (12 params), TFIM-type n=4 (Z_i, Z_iZ_{i+1}, X_i; 12 params); theta* ~ U(-0.8,0.8)^12,
  10 seeds (rng `[seed, 5, kind]`); student starts at 0, projected GD in the box |theta_l| <= 1.
* Enclosure: FIXED, = teacher's exact spectral range x 1.25, centred ([Ec - 1.25R/2, Ec + 1.25R/2]); beta = B/(1.25R);
  B in {16, 32} -> eta = B/(N(1-2g)) in {0.625, 1.25}; N = 32, g = 0.1.  The teacher's ground state sits 2.56 bins above the
  lower guard edge (10 % of the enclosure).  beta is therefore seed dependent (Ising: 1.6-2.7 at B=16; TFIM: 1.6-2.1).
* Windows: Model B (m=3) and Model A: rect, Kaiser (tuned), Dolph-Chebyshev (tuned), Kaiser+ramp (tuned), stored best
  task-aware window `pure_opt_complex` (Model B: B=16 and B=32 from results/windows/; Model A: B=16 only -- there is no
  stored Model-A window at B=32 and none was optimised, so "task-aware [Model A]" exists only at eta=0.625).  Model-A
  classical windows at B=32 were tuned now (stored in results/aistats/windows/).  `lp_farconstrained` does not exist at
  B=16 (LP only for B<=8) -> skipped as the brief allows.
* Gradient estimators: deterministic (expected value under the accepted state) and finite shots S in {100, 1000, 10000}:
  S accepted samples drawn multinomially from the accepted eigenstate distribution; each accepted eigenstate |a> yields
  <a|A_l|a> for ALL l exactly (for the diagonal Ising generators this is the sampled configuration; for the TFIM
  generators it is the stated simplification -- measurement shot noise of non-diagonal observables is not modelled).
  Teacher expectations are exact (infinite data).  Exact-oracle baseline with finite shots samples the exact Gibbs
  distribution and is charged the ideal acceptance p_acc = mean_a e^{-beta(E_a - Emin)} (perfect QPE, same enclosure).
* Step size: lr = c/(beta^2 m), c tuned ONCE PER TEACHER on the exact deterministic run (largest c in {1,2,4,8} with a
  monotonically non-increasing loss) and then fixed for all oracles/shot levels of that teacher.  Chosen c: 8 for 38/40
  teachers, 4 for 2/40.  DEVIATION 1: the brief says "1/(beta^2 m) or tuned once on the exact run"; with c = 1 the loss
  after 400 steps is 10-100x higher, and a common c per (teacher, eta) made one Ising teacher oscillate (loss stuck at
  0.24 for 1500 steps), hence per-teacher tuning.  DEVIATION 2: the grid is capped at c = 8 because c = 32 (admissible
  for the exact oracle on 2 of the 40 teachers) makes the FIRST step from theta = 0 push part of the student spectrum
  outside the tight enclosure (up to 28 % of the levels); the wrapped-around phases then create a spurious fixed point
  for EVERY window (loss stuck at 0.4-1.8 forever, Model B included).  This is a genuine tight-enclosure failure mode
  (recorded as `out_of_enclosure_frac`; a guard-band monitor would detect it); with c <= 8 no run ever leaves the
  enclosure (out_of_enclosure_frac = 0 for all smooth windows; only rect, whose gradients are garbage, does).
* DEVIATION 3: 400 GD steps instead of 150 (the 150-step checkpoint is stored as `loss150_median` in the summary and
  every 150-step number is in the CSV).  At eta = 1.25 (beta ~ 3-4, nearly pure Gibbs states) the relative-entropy
  landscape is ill-conditioned and the exact-gradient loss after 150 steps is still 3.9e-3 / 6.7e-3 (Ising / TFIM); at
  400 steps 1.2e-3 / 1.9e-3.  At eta = 0.625 the exact loss reaches 2.2e-7 (Ising) / 3.4e-6 (TFIM) after 400 steps.
* Resource axis: cumulative simulated evolution time = sum over iterations of (S/p_acc) x tau N(N-1)/2, tau = 2pi(1-2g)/DeltaE;
  S = 1000 nominal for deterministic runs; p_acc = mean_a e^{-beta(E_a-Emin)} q(E_a) (maximally mixed input, includes
  the Model-B gauge factor e^{-beta(Emin - Eref)} = 0.25 at B=16 and 0.064 at B=32 for m = 3).

Key numbers (median over 10 teachers of the final loss S(eta||rho_theta) of the student's TRUE Gibbs state):

| teacher, eta | shots | exact | B: Kaiser | B: Cheb | B: Kaiser+ramp | B: task-aware | B: rect | A: Kaiser | A: Cheb | A: Kaiser+ramp | A: task-aware | A: rect |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ising 0.625 | det. | 2.2e-7 | 2.2e-7 | 2.2e-7 | 2.2e-7 | 2.2e-7 | 3.4 | 1.3e-6 | 1.7e-6 | 1.5e-5 | 4.2e-5 | 2.8 |
| Ising 0.625 | 1000 | 2.0e-3 | 2.4e-3 | 1.1e-3 | 1.9e-3 | 2.7e-3 | 3.4 | 1.8e-3 | 1.3e-3 | 2.2e-3 | 2.0e-3 | 2.9 |
| Ising 0.625 | 10000 | 1.4e-4 | 2.5e-4 | 1.8e-4 | 3.0e-4 | 1.6e-4 | 3.4 | 2.1e-4 | 1.6e-4 | 1.6e-4 | 2.1e-4 | 2.8 |
| Ising 1.25 | det. | 1.2e-3 | 1.2e-3 | 1.2e-3 | 1.2e-3 | 1.2e-3 | 5.3 | 1.2e-3 | 1.2e-3 | 1.2e-3 | - | 5.3 |
| Ising 1.25 | 1000 | 1.8e-3 | 1.7e-3 | 2.4e-3 | 2.4e-3 | 2.5e-3 | 5.3 | 1.7e-3 | 1.8e-3 | 1.8e-3 | - | 3.7 |
| TFIM 0.625 | det. | 3.4e-6 | 3.4e-6 | 3.4e-6 | 3.4e-6 | 3.4e-6 | 4.9e-2 | 3.8e-6 | 4.0e-6 | 1.3e-5 | 3.7e-5 | 3.3 |
| TFIM 0.625 | 1000 | 2.0e-4 | 3.0e-4 | 2.8e-4 | 2.4e-4 | 2.1e-4 | 5.3e-2 | 1.5e-4 | 2.2e-4 | 2.5e-4 | 3.3e-4 | 4.0 |
| TFIM 1.25 | det. | 1.9e-3 | 1.9e-3 | 1.9e-3 | 1.9e-3 | 1.9e-3 | 5.6 | 1.9e-3 | 1.9e-3 | 1.9e-3 | - | 5.9 |
| TFIM 1.25 | 1000 | 1.9e-3 | 1.9e-3 | 2.1e-3 | 1.9e-3 | 2.0e-3 | 4.7 | 1.9e-3 | 2.1e-3 | 2.2e-3 | - | 5.9 |

Systematic gradient bias (median over teachers of the trajectory maximum, deterministic runs):
* Model B, eta = 0.625: Kaiser 2.6e-8, Chebyshev 1.2e-7, Kaiser+ramp 3.5e-8, task-aware 4.4e-6 (Ising); 2.7e-8 / 7.6e-8 / 3.4e-8 / 3.5e-6 (TFIM).
* Model B, eta = 1.25: Kaiser 6.5e-5, Chebyshev 1.8e-4, Kaiser+ramp 8.7e-7, task-aware 4.4e-6 (Ising); 2.7e-4 / 7.7e-4 / 3.2e-8 / 1.4e-5 (TFIM).
* Model A, eta = 0.625: Kaiser 2.0e-3, Chebyshev 2.3e-3, Kaiser+ramp 7.5e-3, task-aware 1.2e-2 (Ising); 1.1e-3 / 1.3e-3 / 4.4e-3 / 7.5e-3 (TFIM).
* rect: 1.3-7.4 (both models).  Model A at eta = 1.25: 1e-8..5e-4 along the trajectory but 0.09-0.15 at theta* itself
  (the student never gets close enough to theta* in 400 steps for its ground state to reach the boundary region).

Acceptance per attempt (mean over the trajectory) and cost: at eta = 1.25 the windows differ by up to 13x in cost per
accepted sample.  Ising B=32, Model B: p_acc = 2.0e-5 (Kaiser), 1.9e-5 (Chebyshev), 2.5e-4 (Kaiser+ramp), 1.35e-4
(task-aware); exact/ideal 1.8e-4; Model A Kaiser 3.7e-4.  Cumulative evolution time to 400 steps at S = 1000:
6.0e13 (Kaiser), 6.2e13 (Chebyshev), 4.8e12 (Kaiser+ramp), 8.7e12 (task-aware), 6.5e12 (ideal).  Mechanism (verified
directly): at eta = 1.25 the tuned symmetric tapers pay the full Model-B gauge cost e^{-2.2 eta} = 0.064 plus half a
main lobe of Boltzmann rejection (q ~ 0.10), whereas the 1.8-bin ramp of Kaiser+ramp and the task-aware window's
built-in shift decode the lobe below the true energy and buy the gauge cost back (q = 1.33 and 0.74).  At eta = 0.625
the spread is only 1.2x (p_acc 2.4e-3 - 2.8e-3, Model B).

Interpretation (for the draft):
1. With extended decoding (Model B) every smooth window -- classical or task-aware -- trains exactly like exact gradients
   at both eta (deterministic loss identical to 3 digits; bias 1e-8 - 1e-6 at eta = 0.625); the rectangular window
   fails (loss 3-6, i.e. worse than the initial student).  The certified oracle is "as good as exact" at the learning level.
2. With frozen decoding (Model A) the tight enclosure exposes the log-2 boundary floor as a learning-level bias: at
   eta = 0.625 the loss plateaus at 1.3e-6 (Kaiser/Chebyshev), 1.5e-5 (Kaiser+ramp), 4.2e-5 (Model-A task-aware) versus
   2.2e-7 exact, i.e. 6-200x worse, with gradient bias 1e-3 - 1e-2 (bounded by 2 beta tanh(Omega/4) as required).
   Extended decoding is what makes the tight enclosure usable -- the learning counterpart of the E1 log-2 floor.
3. With finite shots the statistical error (~1/sqrt(S)) dominates every QPE bias of the smooth windows: at S = 1000 all
   smooth windows and the exact oracle are within the seed IQR of each other (loss ~1e-3 - 2e-3 at eta = 0.625,
   ~2e-3 at eta = 1.25), and the final loss scales ~1/S (Ising eta = 0.625: 1.5e-2, 2.0e-3, 1.4e-4 for S = 100, 1000, 10000).
   So the sample budget, not the window, limits accuracy -- provided the oracle is certified; rect stays at 3-5.
4. The resource axis is where windows differ at eta = 1.25: 13x between tuned Chebyshev/Kaiser and Kaiser+ramp or the
   task-aware window, because of the Model-B gauge cost (m = 3 accepts down to bin 1, reference 2.2 bins below Emin).
   This suggests that (m, ramp) should be chosen jointly (E2) and that the "absolute throughput" q_min is the right
   design metric next to Omega.
5. Limitation to state: at eta = 1.25 (B = 32) the optimisation error after 400 projected-GD steps (1e-3) exceeds every
   smooth window's bias, so window differences are invisible in the loss there; the honest statement is "no window
   is worse than exact gradients at the 1e-3 level after 400 steps".

Figures: `fig_e5_main.{pdf,png}` (top: expected gradients, Model B solid vs Model A dotted, exact black, rect grey;
bottom: loss vs cumulative evolution time at S = 1000, Model B; 4 columns = (Ising, TFIM) x (eta 0.625, 1.25); median
and IQR over 10 teachers).  Supplementary: `fig_e5_modelB_S{0,100,1000,10000}`, `fig_e5_modelA_S{...}` (same layout per
shot level), `fig_e5_final_vs_shots` (final loss vs S with the exact oracle at S = infinity).

---------------------------------------------------------------------------------------------------------------------

## 2. E3 -- robustness benchmark  (PRIORITY 2, DONE)

Command: `nohup python3 aistats_e3_robustness.py > results/aistats/e3_robustness_log.txt` -- wall time 47 s.
Outputs: `e3_robustness.csv` (every draw), `e3_robustness_agg.csv` (mean/median/max over draws), figures
`fig_e3_robustness` (2x3: Model A B=8 / Model B B=16) and `fig_e3_robustness_all` (4x3: all four (model, B)).

Setup: N = 32, g = 0.1, B in {8, 16}, Model B (m = 3) AND Model A (DEVIATION: Model A added, see finding 1).
Windows: stored Kaiser (tuned), Chebyshev (tuned), Kaiser+ramp, pure_opt_complex; at B = 8 the stored LP windows with
and without the far-leakage constraint; at B = 16 (no LP) an unconstrained f-domain optimum computed here
(`pure_unconstrained`, multistart without the far penalty, incl. the v0.2 unconstrained frozen-model window
results/tmp_f_N32_B16.npy as a start).  Perturbations: (i) K -> (1-eps)K + eps/N, eps = 1e-10..1e-4; (ii) phase error
delta_phi = eps (E-Emin)^2/DeltaE^2 in units of a full turn, eps = 1e-5..1e-2 (1e-2 = 0.32 bins at the top);
(iii) f -> f + eps xi, xi_t ~ CN(0,1), renormalised, eps = 1e-6..1e-2, 20 draws (mean and max reported).
Omega on the held-out grid 128N+1 (no refinement), plus tanh(Omega/4), q_min, far_share.

Findings (numbers = realised Omega):
1. WHERE THE LEAKAGE EXPLOIT LIVES.  In Model B the far-leakage constraint is INACTIVE: at B = 8 the unconstrained and
   constrained LP windows are the same window (Omega 6.08e-6 vs 6.21e-6, far_share 6.6e-5 vs 7.8e-5, both < 1e-3), and at
   B = 16 the unconstrained f-domain optimum (4.24e-4, far_share 2.7e-4) coincides with the constrained one (4.30e-4).
   The exploit is a frozen-decoding (Model A) phenomenon: the unconstrained Model-A LP window certifies Omega = 1.77e-6
   at B = 8 (far_share = 1.000: 100 % of its accepted weight is exponentially amplified far leakage) against the
   log-2 floor (0.694) of the constrained optimum, and the unconstrained Model-A window at B = 16 reaches 7.0e-4 (far
   share 1.0) against 0.999 (constrained) -- these are the "Omega ~ 1e-4 at N=32, B=16" numbers of NEXT_STEPS item 3.
2. FRAGILITY OF THE EXPLOIT (Model A, B = 8, certified 1.77e-6): floor eps = 1e-8 -> 8.7e-6, 1e-6 -> 7.3e-4, 1e-4 -> 7.0e-2;
   phase eps = 1e-5 -> 9.9e-5, 1e-3 -> 1.0e-2; amplitude noise eps = 1e-6 -> 1.1e-4 (max over draws 2.0e-4),
   1e-4 -> 1.1e-2 (max 2.2e-2), 1e-3 -> 9.0e-2.  I.e. its certificate is void at any realistic error level, while the
   far-constrained certificate (log 2 = 0.694) is exact to 3 digits under all perturbations up to eps = 1e-5 / 1e-3 / 1e-3.
   Model A, B = 16 exploit (7.0e-4): floor 1e-8 -> 2.0e-2, 1e-6 -> 1.1; amplitude 1e-5 -> 7.7e-2, 1e-4 -> 0.81.
   Note honestly: at B = 8 the exploit window remains numerically BETTER than the log-2 windows under every tested
   perturbation (1e-2 << 0.69); the point is that its certificate (1.8e-6) is meaningless, not that the window is useless.
3. UNIVERSAL SENSITIVITY (every window, both models): an additive kernel floor eps gives Omega ~ eps e^{B} e^{gauge}/(N q_min (1-e^{-eta}))
   (B = 8, Model B: eps = 1e-8 -> 1.0e-5-1.8e-5, 1e-6 -> 7e-4, 1e-4 -> 7e-2 for ALL windows; B = 16: eps = 1e-10 -> 6e-4-7e-3
   (window dependent), 1e-8 -> 2.1e-2 (all), 1e-6 -> 1.1 (all)); a smooth phase error eps gives the window-independent
   Omega = eps N eta (B = 8: 1e-3 -> 9.98e-3 for all windows; B = 16: 1e-3 -> 1.95e-2 - 1.98e-2); window-amplitude noise gives
   Omega ~ eps^2 e^{B} (B = 8: eps = 1e-4 -> 2.5e-4 (Model B, all), 1e-3 -> 2e-2; B = 16: 1e-5 -> 8e-3, 1e-4 -> 0.5, all windows).
   Consequence for the paper: the full-interval certificate at B requires kernel errors <~ e^{-B} (amplitude errors
   <~ e^{-B/2}) -- at B = 16 an amplitude error of 1e-4 or a kernel floor of 1e-8 costs every window two orders of magnitude.
   This is the quantitative motivation for the thermally truncated objective (E1b), whose sensitivity is set by
   e^{n ln 2 + c} instead of e^{B}.
4. Ranking under perturbation (Model B): no window is systematically more robust than another; the task-aware window
   keeps its advantage (5x over Chebyshev at B = 16) only up to floor eps ~ 1e-10, phase eps ~ 1e-4, amplitude eps ~ 1e-6,
   beyond which all windows merge on the universal curves.

Interpretation for the draft: "the far-leakage constraint is needed for robustness" should be phrased as: it is needed
for the CERTIFICATE to be meaningful in the frozen model (without it the LP certifies 1.8e-6 for a window whose q is
100 % amplified leakage and whose realised Omega under a 1e-6 amplitude error is 1e-4); in the extended-decoding model
it is inactive (costs nothing) at B <= 16.  The robustness benchmark's second message is the universal e^{B} precision
requirement of the full-interval objective.

---------------------------------------------------------------------------------------------------------------------

## 3. E1 -- eta sweep, the main oracle-quality figure  (PRIORITY 3, DONE)

Command: `nohup python3 aistats_e1_eta_sweep.py > results/aistats/e1_eta_sweep_log.txt` -- wall time 383 s
(`--figures_only` regenerates table + figure from the CSV).  Outputs: `e1_eta_sweep.csv` (every window and every
multistart start), `e1_eta_sweep_table.csv` (one row per (model, B): all Omega, q_min, far_share, LP numbers, ratios),
figure `fig_e1_eta_sweep` (Model A | Model B | ratio panel).

Setup: N = 32, g = 0.1, B in {1, 2, 4, 8, 12, 16, 24, 32} (eta = B/25.6 = 0.039 ... 1.25), Model B (m = 3) and Model A.
Windows: rect, tuned Kaiser/DPSS/Chebyshev, Kaiser+ramp, DPSS+ramp, Chebyshev+ramp (extra), far-constrained LP optimum
(B <= 8; stored v0.2 windows reused for B in {2, 4, 8} Model B and {2, 8} Model A, solved now for B = 1 and for B = 4 Model A
where the v0.2 LP had failed -- it needs pos_mult = 32 or highs-ipm: Omega_lp = 0.69265), and an f-domain best-found
window for every B (starts: tuned Chebyshev, Chebyshev+ramp(1), Chebyshev+ramp(2), DPSS+ramp, Kaiser+ramp, previous-B
optimum (continuation, increasing B), stored v0.2 pure_opt, LP factor; far_mu = 1e4).  "taskaware" = LP window for
B <= 8 unless the multistart is strictly better on the held-out grid, best-found otherwise.  Reuse: stored classical
windows re-evaluated; Kaiser+ramp re-tuned everywhere (the v0.2 B = 8 Model-B row was the known pessimistic one:
2.97e-4 -> 1.96e-5 now), the better of stored/re-tuned kept and flagged in `source`.

Model B (m = 3) held-out Omega:

| B | eta | rect | Kaiser | DPSS | Chebyshev | Kaiser+ramp | Cheb+ramp | LP (far-constr.) | task-aware | far_share(task-aware) | q_min(task-aware) | best classical / task-aware |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.039 | 0.071 | 1.31e-7 | 9.1e-8 | 2.13e-7 | 1.24e-7 | 1.97e-7 | 8.72e-8 | 8.71e-8 | 1.0e-3 | 0.913 | 1.02 (DPSS+ramp) |
| 2 | 0.078 | 0.187 | 2.70e-7 | 1.93e-7 | 3.92e-7 | 2.36e-7 | 3.85e-7 | 2.49e-7 | 1.95e-7 | 1.2e-7 | 0.843 | 0.95 (DPSS+ramp) |
| 4 | 0.156 | 0.839 | 1.50e-6 | 8.2e-7 | 1.26e-6 | 9.86e-7 | 9.46e-7 | 7.54e-7 | 4.41e-7 | 7.0e-7 | 0.713 | 1.27 (DPSS+ramp) |
| 8 | 0.312 | 4.25 | 3.88e-5 | 1.53e-5 | 1.16e-5 | 1.96e-5 | 5.31e-6 | 6.21e-6 | 2.53e-6 | 1.6e-5 | 0.497 | 2.09 (Cheb+ramp); Cheb 4.6x, Kaiser 15x |
| 12 | 0.469 | 8.36 | 4.76e-4 | 1.39e-4 | 1.02e-4 | 3.18e-4 | 3.28e-5 | - | 1.53e-5 | 8.7e-6 | 0.380 | 2.14 (Cheb+ramp); Cheb 6.7x, Kaiser 31x |
| 16 | 0.625 | 12.5 | 7.09e-3 | 2.56e-3 | 6.48e-4 | 4.60e-3 | 6.47e-4 | - | 1.28e-4 | 1.1e-4 | 0.283 | 5.04 (Cheb+ramp); Cheb 5.1x, Kaiser 55x |
| 24 | 0.938 | 21.0 | 3.31 | 1.70 | 0.887 | 0.178 | 0.0423* | - | 0.065 | 3.6e-3* | 0.402 | 0.65 (Cheb+ramp*, infeasible); no feasible classical |
| 32 | 1.25 | 29.5 | 11.7 | 10.7 | 8.69 | 1.24 | 0.516* | - | 0.58* | 0.12* | 0.441 | 0.89 (Cheb+ramp*); nothing feasible |

(* = far-leakage share > 1.5e-3, i.e. the constraint the task-aware window is held to is violated; at B >= 24 no window,
not even the best found with the penalty, satisfies it -- the full-interval objective is broken there, see E1b.)
Improvements over v0.2: B = 4: 5.7e-7 -> 4.4e-7 (continuation); B = 8: 5.5e-6 -> 2.5e-6 (from the Kaiser+ramp start;
equals the m = 4 v0.2 value); B = 16: 4.3e-4 -> 1.28e-4 (continuation from B = 12); B = 24 new: 0.065; B = 12 new: 1.53e-5.
LP diagnostics (Model B): Omega_lp = 4.8e-9 (B=1), -1.2e-9 (B=2), 4.1e-9 (B=4), 6.8e-8 (B=8) versus exact evaluation of the
LP's own r: 8.8e-8, 2.3e-7, 8.2e-7, 2.3e-5 -- the LP lower bounds at N = 32 are BELOW the evaluation floor (~1e-7) for
B <= 4 and 300x below the exact evaluation at B = 8 (sampled-positivity relaxation + double precision), so at N = 32 the
LP does not certify Model B (the v0.2 draft's "certified 5.5e-6 at N=32, B=8" should read "best found; LP lower bound
6.8e-8"); the certified cases are N = 16 (B = 8: LP 7.57e-3, window 7.60e-3) and Model A (below).  The LP lower bounds are
therefore not drawn in the Model-B panel.

Model A held-out Omega: Kaiser 0.903, 0.973, 1.11, 1.34, 1.54, 1.74, 2.19, 2.86 and Chebyshev 0.976, 1.02, 1.12, 1.34, 1.54,
1.74, 2.18, 2.77 for B = 1 ... 32; far-constrained LP: 0.6926 (B = 1, 2, 4), 0.6935 (B = 8) with LP value and dual bound
0.69265 = log 2 - 4e-4 in all four cases (RELIABLE: LP value = exact evaluation to 1e-4) -- the log-2 floor is certified
at N = 32 for B <= 8.  For B >= 12 the local f-domain search with the far penalty finds 0.755, 0.886, 1.11, 2.76 (not
converged; irrelevant for the floor statement).  Kaiser+ramp reaches 0.59-0.84 only by violating the far-leakage
constraint (far_share 0.63-0.77 at B >= 16).

Interpretation: the controlling parameter is eta.  For eta <= 0.16 every smooth window is at the 1e-7 - 1e-6 evaluation
floor and the ratios are meaningless (0.95-1.3).  For 0.3 <= eta <= 0.63 the task-aware window beats tuned Chebyshev
by 4.6x, 6.7x, 5.1x (B = 8, 12, 16), tuned Kaiser by 15-55x, and the best classical window we could construct
(Chebyshev + 1-bin ramp) by 2.1x, 2.1x, 5.0x.  For eta >= 0.94 the full-interval objective has no feasible good solution
(far share cannot be kept below 1e-3 at N = 32) and every window has Omega >= 0.04; this is the regime of E1b.
In Model A everything sits at or above log 2 (certified floor), independent of eta, as the proposition predicts.

---------------------------------------------------------------------------------------------------------------------

## 4. E1b -- thermally truncated objective at large eta  (PRIORITY 4, DONE, with two documented reformulations)

Commands: `nohup python3 aistats_e1b_truncated.py > results/aistats/e1b_truncated_log.txt` (wall 186 s) and
`python3 aistats_e1b_truncated.py --Qcap 1.5 --configs 32:24,32:32 --tag _Qcap1.5` (see 4.4).  Outputs:
`e1b_truncated_windows.csv` (all windows and all f-domain starts: Omega_S, Omega_full, Q_ratio (=Q_eff), Q_plain,
far_share (on S_c), far_share_full, cert_trunc, cert_full, q_min), `e1b_truncated_lp.csv` (every LP attempt),
`e1b_truncated_instances.csv` (30 Ising n = 8 instances x 5 windows x 5 configs), `e1b_truncated_floor.csv`,
figure `fig_e1b_truncated` (3 panels).  Windows `trunc_opt` stored in results/aistats/windows/.

4.1 DEVIATION (configurations).  S_c = [Emin, Emin + (n ln 2 + c)/beta] has length 15.55/B in enclosure units, so at the
configurations named in the brief, (N, B) = (8, 8) and (16, 8), S_c covers 194 % of the enclosure: the truncated LP
coincides with the full far-constrained LP.  Both were run as consistency checks: (16, 8): truncated LP 7.57e-3
(reliable: LP value = exact evaluation), identical to the v0.2 full LP (7.57e-3 / 7.60e-3); (8, 8): 1.65 (6.4 bins,
hopeless).  The truncation is a strict sub-problem only for B > 15.5; the informative configurations are (32, 24)
(eta = 0.94, S_c = 65 % = 16.6 bins) and (32, 32) (eta = 1.25, S_c = 49 % = 12.4 bins), plus (16, 16) (eta = 1.25,
S_c = 97 %).

4.2 DEVIATION (cap on the accepted weight, not on q) -- IMPORTANT FOR THEORY.  The brief's cap q(E) <= Q_cap q_min above
S_c cannot be optimised or certified at B >= 24 in double precision: q(E) near Emax is a sum of kernel entries of size
~e^{-B} multiplied by e^{+B}; measured at N = 32, B = 32, a 1e-6 change of the window changes log q(Emax) by O(1)
(the kernel's far tail is ~1e-14 and its relative change is O(10)).  L-BFGS terminates at iteration 0 (line search
failure) and HiGHS fails (Status 4 / "Not Set") for every tolerance and row scaling tried.  The reformulation: cap the
ACCEPTED WEIGHT W(E) = e^{-beta(E-Emin)} q(E) above S_c by Q_cap q_min e^{-(n ln 2 + c)}, i.e. q(E) <= Q_cap q_min e^{beta(E - E_cut)}
(an exponentially relaxing cap).  It yields the same thermal-tail certificate because the tail bound only counts at
most 2^n levels above S_c, each with accepted weight <= Q_cap q_min e^{-(n ln2 + c)}, so the spurious accepted weight above
S_c is <= Q_cap q_min e^{-c}; via the triangle inequality through the conditional distributions on S_c,
   D_tr <= tanh(Omega_S/4) + e^{-c} (1 + Q_eff),   Q_eff = max_{E > E_cut} q(E) e^{-beta(E - E_cut)} / q_min(S_c)
(this is the certificate reported as `cert_trunc`; the v0.2 corollary's (1/2)e^{-c}(1 + Q/q_min) has the same form with
the strict cap; the theory agent may tighten the constant).  W is O(1)-conditioned, so the f-domain optimiser works.
The far-leakage constraint is imposed on S_c only (third deviation): above S_c it adds nothing to the certificate
and it is unsatisfiable at B >= 24 (tuned Kaiser has far_share 0.9999 on the full interval at B = 32 because 1e-12
sidelobes are amplified by e^{32}; even the best full-interval window has 0.12).  `far_share` in the CSV is on S_c,
`far_share_full` on the whole enclosure.  A variant of the f-domain optimiser with these two options was appended to
taqpe.py (`optimize_pure_truncated_aistats`, gradient checked: relative error 1e-8 on the smooth terms).

4.3 Which solver worked.  r-domain truncated LP (`solve_lp_truncated`, HiGHS, cutting planes, q-rows or W-rows, default and
1e-10 tolerances): reliable at (8, 8), (16, 8) and -- with tolerance 1e-10 -- at (16, 16) (Omega_lp = 0.350 = exact 0.350;
default tolerances give 0.339 vs exact 0.81, unreliable); FAILS outright at (32, 24) and (32, 32) (HiGHS "Solve error"
/ "Not Set", all three formulations).  f-domain augmented-Lagrangian schedule (4 stages, (far_mu, cap_mu) = (1e2, 1) ->
(1e5, 1e3), each with taus 0.1 -> 1e-3 and 300 L-BFGS iterations, renormalised between stages): 4-18 s per start, works
at every configuration and gives the reported `trunc_opt` at N = 32.

4.4 Results at N = 32 (Model B, m = 3, n = 8, c = 10, Q_cap = 10, held-out grids):

| (N, B), eta, S_c | window | Omega_S | Omega (full) | Q_eff | far_share(S_c) | truncated certificate | full certificate | realised D_tr on 30 Ising n=8 (mean / max) |
|---|---|---|---|---|---|---|---|---|
| (32, 24), 0.94, 65 % | Kaiser (tuned) | 1.72e-3 | 3.31 | 1.00 | 1.2e-4 | 5.2e-4 | 0.68 | 9.2e-6 / 1.2e-5 |
| | Chebyshev (tuned) | 9.9e-4 | 0.887 | 1.00 | 2.9e-4 | 3.4e-4 | 0.22 | 2.4e-6 / 3.1e-6 |
| | Kaiser+ramp | 0.119 | 0.178 | 1.12 | 1.2e-2 | 3.0e-2 | 4.5e-2 | 6.6e-3 / 8.4e-3 |
| | full-interval task-aware (E1) | 6.3e-2 | 0.065 | 1.06 | 2.5e-3 | 1.6e-2 | 1.6e-2 | 2.0e-3 / 2.6e-3 |
| | truncated optimum (f-domain, from Chebyshev) | 1.24e-4 | 10.7 | 10.0 | 1.7e-5 | 5.3e-4 | 0.99 | 2.2e-5 / 4.8e-5 |
| (32, 32), 1.25, 49 % | Kaiser (tuned) | 3.64e-3 | 11.7 | 1.00 | 1.9e-4 | 1.0e-3 | 0.99 | 2.3e-5 / 2.9e-5 |
| | Chebyshev (tuned) | 2.10e-3 | 8.69 | 1.00 | 5.5e-4 | 6.2e-4 | 0.97 | 5.9e-6 / 7.6e-6 |
| | Kaiser+ramp | 1.02 | 1.24 | 2.8 | 0.30 | 0.25 | 0.30 | 9.4e-2 / 0.13 |
| | full-interval task-aware (E1) | 0.512 | 0.58 | 1.7 | 0.11 | 0.13 | 0.14 | 3.9e-2 / 5.3e-2 |
| | truncated optimum (f-domain, from Kaiser) | 7.5e-4 | 18.8 | 10.2 | 1.7e-4 | 6.9e-4 | 1.00 | 1.0e-4 / 2.1e-4 |

(16, 16), eta = 1.25, S_c = 97 %: truncated optimum Omega_S = 0.344 (Q_eff = 10, cert 0.086, realised 2.4e-2) vs
full-interval best 0.564 (cert 0.14, realised 5.0e-2), Chebyshev Omega_S 1.15 (realised 7.2e-3), Kaiser 3.6 (1.25e-2).

Interpretation:
1. THE TRUNCATED CERTIFICATE CERTIFIES THE CLASSICAL TAPERS AT eta >= 1.  With the accepted-weight cap, tuned Kaiser
   and Chebyshev have Q_eff = 1.00 (their leakage above S_c decays at least as fast as the Boltzmann weight), so their
   truncated certificates are 5e-4 - 1e-3 at eta = 0.94 - 1.25 -- against full-interval certificates of 0.7 - 0.99 -- and
   they are never violated (realised 2.4e-6 - 2.3e-5).  This resolves the "misalignment" of Exp 4 (v0.2): the Kaiser
   window with Omega = 11.7 IS certifiably good at eta = 1.25; the previous certificate was the wrong objective.
2. The truncated optimum lowers Omega_S by 8x (B = 24) and 2.8x (B = 32) relative to tuned Chebyshev but spends the cap
   allowance (Q_eff = 10, the constraint is active), so its certificate is NOT better than Chebyshev's (5.3e-4 vs 3.4e-4;
   6.9e-4 vs 6.2e-4: the certificate is dominated by the tail term e^{-c}(1 + Q_eff) = 5e-4 at Q_eff = 10) and its realised
   error is 9-18x larger than Chebyshev's (it uses the allowed excess weight just above S_c, where the actual Gibbs
   weight of these n = 8 instances is 3.5e-6 - 7e-6, not e^{-10}).  Design lesson: Q_cap should be O(1) (see 4.5), and
   the objective that matches realised error is Omega_S with Q_eff ~ 1, which the tapers already achieve.
3. The full-interval optimum is the WRONG window at eta >= 1: realised 2e-3 (B = 24) and 4e-2 (B = 32) -- 1000x and
   7000x worse than Chebyshev -- because it equalises q over the whole enclosure at the expense of the thermal window.
4. Precision: an additive kernel floor eps destroys the full-interval optimum's Omega already at eps = 1e-12
   (0.58 -> 2.26; 1e-10 -> 6.7), while Omega_S of Chebyshev / Kaiser / truncated optimum is unchanged at 1e-12, +10 % at
   1e-10 and 2.5e-2 at 1e-8 (all three), consistent with sensitivities e^{n ln 2 + c} = 5e6 versus e^{B} = 8e13.  The
   truncated objective is what makes eta >= 1 usable at all.
5. Sanity: at (16, 8) and (8, 8) the truncated problem equals the full one and reproduces the v0.2 LP optimum (7.58e-3);
   at (8, 8) the selected "trunc_opt" (f-domain, 1.56) is slightly below the LP optimum 1.65 only because its far share
   (2.1e-3) exceeds 1e-3 (score penalty too weak in that hopeless 6-bin case) -- ignore that row.

4.5 Q_cap = 1.5 variant (`--Qcap 1.5 --configs 32:24,32:32 --tag _Qcap1.5`, wall 270 s, outputs `*_Qcap1.5.csv`,
`fig_e1b_truncated_Qcap1.5`).  Truncated optimum from the Chebyshev start: (32, 24): Omega_S = 2.84e-4 (3.5x below
Chebyshev's 9.9e-4), Q_eff = 1.51, far_share 6.4e-5, certificate 1.85e-4 (Chebyshev 3.4e-4; full-interval optimum 1.6e-2),
realised 1.4e-5 / 1.9e-5 (mean / max); (32, 32): Omega_S = 6.4e-4 (3.3x below Chebyshev's 2.1e-3), Q_eff = 1.53, far 8.9e-5,
certificate 2.7e-4 -- the smallest certificate of any window at eta = 1.25 (Chebyshev 6.2e-4, Kaiser 1.0e-3, full-interval
optimum 0.14) -- realised 2.4e-5 / 3.6e-5 (Kaiser 2.3e-5, Chebyshev 5.9e-6).  RECOMMENDED numbers for the paper's
large-eta statement: "at eta = 1.25 (N = 32, B = 32) the truncated-objective window is certified to trace distance
2.7e-4 and realises 2.4e-5 on 30 random 8-qubit Ising instances, whereas the full-interval optimum is certified to 0.14
and realises 4e-2; tuned Chebyshev is certified to 6.2e-4 by the same truncated certificate (realised 5.9e-6)."

---------------------------------------------------------------------------------------------------------------------

## 5. E8 -- N = 64 rows  (PRIORITY 5, DONE)

Command: `nohup python3 aistats_e8_N64.py > results/aistats/e8_N64_log.txt` -- wall time 271 s.  Output: `e8_N64.csv`
(rect, Kaiser, DPSS, Chebyshev, Kaiser+ramp, DPSS+ramp, Chebyshev+ramp, LP factor raw and polished), windows stored.

| N=64, g=0.1 | B=4 (eta=0.078) Model B | B=8 (eta=0.156) Model B | B=4 Model A | B=8 Model A |
|---|---|---|---|---|
| rect | 0.385 | 2.99 | 1.34 | 3.44 |
| Kaiser / DPSS / Chebyshev (tuned) | 4.2e-8 / 1.0e-7 / 5.2e-7 | 9.6e-7 / 1.9e-6 / 4.7e-6 | 0.849 (all three) | 0.928 (all three) |
| Kaiser+ramp / DPSS+ramp / Cheb+ramp | 1.9e-11 / 1.7e-11 / 4.6e-11 (q_min 0.74) | 4.9e-10 / 1.9e-10 / 3.3e-10 (q_min 0.54) | 0.74 / 0.74 / 0.76 (far 0.036, 0.040, 0.003) | 0.74 / 0.74 / 0.76 |
| LP (pos_mult 64, max_cuts 4) | Omega_lp = -2e-10, exact(r) = 0.081, repair 7.6e-3: NOT reliable; polished factor 6.2e-5 | Omega_lp = 1.7e-9, exact(r) = 1.37, repair 9.1e-3: NOT reliable; polished 2.5e-3 | failed (HiGHS status 15) | failed (HiGHS status 4) |

Interpretation: at N = 64 and B <= 8 (eta <= 0.16) every ramped taper is at 1e-11 - 1e-10 (numerical floor; the
super-exponential collapse of Exp 3) and the unramped ones at 1e-8 - 1e-6; the r-domain LP with only 4 cutting-plane
rounds is NOT converged (251 / 213 cuts still active, positivity repair 8e-3 destroys the solution) and gives no
certificate at N = 64 -- exactly the limitation recorded in NEXT_STEPS.  Model A stays at 0.85 - 0.93 (above log 2;
the ramps go to 0.74 only by violating the far-leakage constraint).  Recommendation: quote the N = 64 rows as "tapers
with a ramp reach the 1e-10 floor; no LP certificate available at N = 64 in double precision".

---------------------------------------------------------------------------------------------------------------------

## 6. E2 -- (guard width, extension) frontier  (PRIORITY 6, DONE)

Command: `nohup python3 aistats_e2_geometry.py > results/aistats/e2_geometry_log.txt` -- wall time 756 s.
Output: `e2_geometry.csv` (Chebyshev, Kaiser, DPSS+ramp, task-aware for g in {0.05, 0.1, 0.15, 0.2} = guard {1.6, 3.2, 4.8, 6.4}
bins, m in {0..4}, B in {8, 16}, Model B), figure `fig_e2_geometry` (Omega and q_min vs m, one line per guard width).
Task-aware = LP + polish at B = 8 (reliable only as a window, not as a bound, see E1), local f-domain best-found with 4 starts
at B = 16 (upper bounds; e.g. at (g = 0.1, m = 3, B = 16) it returns the stored 4.3e-4 while E1's continuation found 1.28e-4).
Note eta = B/(N(1-2g)) grows with g (0.31 -> 0.42 at B = 8; 0.63 -> 0.83 at B = 16), and that m = 0 with ceil(gN) > gN
puts the reference ABOVE Emin (gauge factor > 1) -- the frozen-like lower edge of the v0.2 ablation.

Selected numbers (Omega / q_min), B = 8:
* guard 3.2 bins (g = 0.1): Chebyshev m = 0..4: 1.34/0.36, 0.149/0.84, 2.6e-3/0.70, 1.16e-5/0.52, 1.16e-5/0.52;
  task-aware: 6.3e-4/0.78, 1.5e-5/0.63, 4.1e-6/0.57, 3.5e-6/0.50, 3.5e-6/0.50.
* guard 4.8 bins (g = 0.15): Chebyshev 0.47/0.70, 1.6e-2/0.76, 1.3e-4/0.54, 4.1e-7/0.38, 1.4e-9/0.27;
  task-aware 2.5e-6/0.52, 8.9e-7/0.43, 8.4e-8/0.37, 8.5e-9/0.30, 7.8e-10/0.26.
* guard 1.6 bins (g = 0.05): everything >= 7e-3 (task-aware 7.4e-3 at q_min 0.86 for m >= 1; Chebyshev 3.2e-2).
* guard 6.4 bins (g = 0.2): task-aware 5.9e-7 (m=0) ... 8.8e-11 (m=4) but q_min 0.37 -> 0.16.
B = 16: guard 3.2 bins: Chebyshev 1.74, 0.35, 2.5e-2, 6.5e-4, 6.5e-4 vs task-aware 4.9e-2, 8.9e-3, 9.1e-4, 4.3e-4, 4.3e-4
(q_min 0.52 -> 0.29); guard 4.8 bins: task-aware 1.7e-4 (m=0, q_min 0.23), 2.5e-5, 3.0e-6, 5.5e-7, 2.6e-7 (q_min 0.076).

Interpretation: each extension bin buys 1-2 orders of magnitude for the classical taper at a throughput cost e^{-eta}
per bin, until j_lo = 1; the task-aware optimum needs 1-2 fewer extension bins for the same Omega (B = 8, guard 3.2 bins:
task-aware at m = 1 (1.5e-5, q_min 0.63) matches Chebyshev at m = 3 (1.2e-5, q_min 0.52), i.e. +21 % throughput at equal
accuracy), and a wider guard in BINS (4.8) with a small extension (m = 1-2) dominates the default (3.2, m = 3) at B = 8:
8.9e-7 at q_min 0.43 or 8.4e-8 at q_min 0.37 versus 3.5e-6 at q_min 0.50.  Design rule: choose the guard width in bins
and m jointly; the acceptance cost of the extended reference is what the ramped/task-aware windows in E5 buy back.

---------------------------------------------------------------------------------------------------------------------

## 7. Headline numbers and figure inventory

Headline numbers (all held-out; N = 32, g = 0.1 unless stated):
* Log-2 floor certified at N = 32 for B <= 8 (Model A): LP value = dual bound = 0.69265, window 0.6926-0.6935.
* Model B task-aware vs tuned Chebyshev (vs best ramped classical): eta = 0.31: 2.5e-6 vs 1.2e-5 (5.3e-6), 4.6x (2.1x);
  eta = 0.47: 1.5e-5 vs 1.0e-4 (3.3e-5), 6.7x (2.1x); eta = 0.63: 1.3e-4 vs 6.5e-4 (6.5e-4), 5.1x (5.0x); vs Kaiser 15x, 31x, 55x.
  eta <= 0.16: all at the 1e-7 - 1e-6 floor; eta >= 0.94: full-interval objective infeasible at far_delta = 1e-3.
* LP lower bounds at N = 32 are not tight (6.8e-8 at B = 8 vs window 2.5e-6): quote Model-B optima as "best found"; the
  certified cases are N = 16, B = 8 (7.57e-3 vs 7.60e-3) and the Model-A floor.
* Learning (E5): Model B, any smooth window = exact gradients to 3 digits (bias 1e-8 - 1e-6 at eta = 0.63); Model A plateaus
  6-200x above exact (bias 1e-3 - 1e-2); rect fails (loss 3-6).  Finite shots: loss ~ 1/S, 1.5e-2 / 2.0e-3 / 1.4e-4 at
  S = 100 / 1000 / 10000 (Ising, eta = 0.63), window differences inside the seed IQR.  Cost per accepted sample at eta = 1.25
  differs 13x between tuned Chebyshev/Kaiser (p_acc 2e-5) and Kaiser+ramp (2.5e-4) / task-aware (1.35e-4) (Model-B gauge cost 0.064).
* Robustness (E3): Model-A unconstrained LP window certifies 1.8e-6 (far_share 1.0) but realises 8.7e-6 / 1e-4 / 1e-4 under a
  1e-8 floor / 1e-5 phase error / 1e-6 amplitude error; constrained certificate log 2 unchanged.  Model B: constraint
  inactive (unconstrained = constrained).  Universal: floor eps -> Omega ~ eps e^{B}/(N q_min(1-e^{-eta})) (B = 16: 1e-8 -> 0.021),
  phase eps -> eps N eta, amplitude eps -> eps^2 e^{B} (B = 16: 1e-4 -> 0.5), for every window.
* Truncated objective (E1b, n = 8, c = 10, N = 32): eta = 1.25: tuned Chebyshev Omega_S = 2.1e-3, Q_eff = 1.0, truncated certificate
  6.2e-4 (full-interval certificate 0.97), realised 5.9e-6; truncated optimum (Q_cap = 1.5) Omega_S = 6.4e-4, certificate 2.7e-4,
  realised 2.4e-5; full-interval optimum certificate 0.14, realised 3.9e-2.  eta = 0.94: Chebyshev cert 3.4e-4 (realised 2.4e-6),
  truncated optimum (Q_cap 1.5) cert 1.85e-4 (realised 1.4e-5).  Floor sensitivity: full-interval Omega destroyed at eps = 1e-12,
  Omega_S unchanged up to 1e-10.  r-domain truncated LP: reliable for (16, 8), (16, 16 with tol 1e-10); fails at N = 32, B >= 24.
* N = 64 (E8): ramped tapers 2e-11 - 5e-10 at B = 4, 8; LP not converged (no certificate).
* Geometry (E2): B = 8, guard 4.8 bins, m = 1: task-aware 8.9e-7 at q_min 0.43 (default geometry: 3.5e-6 at 0.50).

Figures ready (figures/aistats/, PDF + PNG, fixed palette, legends present):
* `fig_e1_eta_sweep` -- MAIN oracle-quality figure (Model A | Model B | ratio panel).
* `fig_e5_main` -- MAIN learning figure (2 x 4).  Supplementary: `fig_e5_modelB_S{0,100,1000,10000}`, `fig_e5_modelA_S{...}`,
  `fig_e5_final_vs_shots`.
* `fig_e3_robustness` (2 x 3, Model A B=8 / Model B B=16) and `fig_e3_robustness_all` (4 x 3).
* `fig_e1b_truncated` (Q_cap = 10) and `fig_e1b_truncated_Qcap1.5` (Q_cap = 1.5; recommended).
* `fig_e2_geometry` (2 x 2).

Things the other agents should know:
* THEORY: (a) the truncated certificate should be stated with the accepted-weight cap (Sec. 4.2 above) -- same bound,
  well-conditioned, and it is what makes classical tapers certifiable at eta >= 1; (b) the far-leakage constraint is
  inactive in Model B at B <= 16 (do not claim it changes the Model-B optimum); (c) the universal sensitivities of E3
  (eps e^{B}/N, eps N eta, eps^2 e^{B}) are simple to prove and worth a remark; (d) the log-2 floor is LP-certified at N = 32,
  B <= 8; (e) the tight-enclosure failure mode (student spectrum leaving the enclosure at large steps) is a real
  constraint on the step size of the learning theorem (lr <= 8/(beta^2 m) was always safe here).
* DRAFT: the "certified 5.5e-6 at N = 32, B = 8" of v0.2 is a best-found value (LP bound 6.8e-8); use "certified" only for
  N = 16 and the Model-A floor.  The Kaiser+ramp row at N = 32, B = 8 is now 1.96e-5 (was 2.97e-4).
* AUDIT: `e5_learning.csv` is 55 MB (thinned per-iteration rows); all other CSVs are small.  All scripts accept `--quick`
  (E5: 12 s, E3: 100 s, E1: 28 s, E1b: 10 s, E8: ~40 s, E2: ~60 s) and are deterministic (fixed seeds).

---------------------------------------------------------------------------------------------------------------------

## 8. Round 2 (after AUDIT.md, Phase 1)

### 8.1 Theorem-conformant learning run (`aistats_e5_conformant.py`, wall 6 s)
Command: `python3 aistats_e5_conformant.py` (5 Ising teachers, N = 32, B = 16, eta = 0.625, Model B m = 3, tight enclosure as in E5,
lr = 1/(beta^2 m) with m = 12, T = 400; windows exact, tuned Chebyshev, best task-aware of E1 (Omega 1.28e-4, far 1.1e-4), rect;
deterministic and S in {100, 1000}).  Outputs `e5_conformant.csv` (per iteration: loss of the iterate and of the running average
theta_bar_t, ||g~ - g||_2 and _inf, p_acc, cumulative time), `e5_conformant_runs.csv`, `e5_conformant_summary.csv`, `fig_e5_conformant`.
lr = 0.017-0.036 (beta = 1.53-2.22); no run leaves the enclosure.
Headline (medians over 5 teachers; `e5_conformant_summary.csv`):
* deterministic: last iterate 1.65e-3 [IQR 2.5e-4, 2.0e-3], averaged iterate 1.22e-2 (max 1.48e-2) -- IDENTICAL to 3 digits for exact,
  Chebyshev and task-aware gradients; rect 8.6e-2 / 7.1e-2.
* our reading of the theorem's floor for the averaged iterate: optimisation term L ||theta_0 - theta*||^2/(2T) = beta^2 m ||theta*||^2/(2T)
  = 0.111 (median), window-bias term D_box max_t ||g~_t - g_t||_2 with D_box = 2 sqrt(m) = 4.7e-5 (task-aware), 1.4e-6 (Chebyshev), 19 (rect).
  Observed suboptimality of the averaged iterate = 0.11 x the optimisation term (the bound is loose by 9x, as expected for a
  strongly-convex-ish problem run with the 1/L step); the O(bias) neighbourhood (4.7e-5) is 250x below what T = 400 resolves.
* finite shots: averaged-iterate loss unchanged (1.18e-2 - 1.27e-2 at S = 100 and 1000, all windows); last iterate 2.1e-3 - 2.2e-3 (S = 100),
  1.75e-3 - 1.84e-3 (S = 1000).  The worst-case gradient error max_t ||g~ - g||_2 is O(1) (1.0 at S = 100, 0.3 at S = 1000), so a
  D x max-error term is vacuous (7 and 2.2); the theorem's noise term must be a variance/sqrt(T)-type term (note for THEORY).
Deviation: none (lr as required; 5 seeds as allowed).

### 8.2 `results/aistats/paper_numbers.md` (generated by `aistats_paper_numbers.py`)
Single source of numbers: (a) eta-sweep tables N = 32 Model B and A (all windows, q_min, far_share, Omega_lp, Omega_exact_r, CERTIFIED
flag by the audit's criterion) and the certified N = 16 rows from `results/exp12_windows.csv`; (b) ratios; (c) E3 eps-doubling table and the
exploit's collapse; (d) E1b at eta = 1.25 and 0.94 with the corrected certificate constant of AUDIT 1.9; (e) E5 tables per (teacher, eta, model,
window) incl. finite shots, cost ratios, and the conformant run; (f) E8/E2 one-liners with the honest 'best found among all windows (a
classical window)' labelling for N = 64 (AUDIT item 10); (g) claim-to-table map.  Every table names its CSV and columns.
New certification facts from this round's E1 LP rows: Model A, N = 32, g = 0.1 is now CERTIFIED at B = 1 (0.69264, gap 1e-6), B = 2, B = 4
(0.69265 vs 0.69300, gap 5e-4; the v0.2 LP had failed there -- solved with pos_mult = 32) and B = 8 (4.0 % gap, marginal); no Model-B row at
N = 32, g = 0.1 is certified (Omega_lp <= 6.8e-8).  Far-leakage feasibility is reported with the paper's definition; polished LP windows sit
at 1.0-1.7e-3 ('slightly infeasible', AUDIT item 6) and are flagged as such.

### 8.3 Paper figures (`aistats_paper_figures.py`)
`fig_e1_eta_sweep` (filled task-aware markers = LP-certified, open = best found; Model A with the log-2 line, the certified N = 32 optima and
the certified N = 16 floor 0.46-0.52; Model B with the certified N = 16 rows dashed; ratio panel incl. the N = 16 certified ratios);
`fig_e5_main_2col` (= `fig_e5_main`, 6.75 in, 2 x 4) and `fig_e5_main_1col` (3.25 in, 4 x 2, fonts >= 6 pt, two-line titles, legend below);
`fig_e3_robustness` re-rendered with 6.3-pt legends; `fig_e1b_cert_vs_realised` (single column: truncated certificate with the audit's
constant, full-interval certificate, and the 30 realised D_tr per window at eta = 1.25).

### 8.4 Reproducibility
`results/aistats/REPRODUCIBILITY.md` (environment, commands, seeds, wall times, versions: Python 3.11.15, numpy 2.4.4, scipy 1.17.1 /
HiGHS via highspy 1.15.1, pandas 3.0.2, matplotlib 3.10.9, cvxpy 1.9.3 / clarabel 0.11.1 unused here; 2 x Xeon 2.10 GHz, 7 GB).
Archive `aistats/supplementary_code.zip` (22 MB, 966 files): `experiments/*.py` (incl. the v0.1
`kernel_reference.py` needed by test 7), `results/*.csv|json`, `results/windows/*.npy`, `results/aistats/*` (CSV, md, logs with local paths
replaced, windows), `figures/aistats/*`, `EXPERIMENT_LOG.md` (paths relativised), `README.md`, `REPRODUCIBILITY.md`; grep for names /
e-mail / local paths: none.  Final gates: `exp0_tests.py` ALL PASS (2.0 s), `audit_extra_tests.py` ALL PASS (T9-T13).

### 8.5 Audit items addressed in my outputs
Item 4/9 (certified vs best found): every task-aware number in paper_numbers.md and fig_e1 carries the certification flag; Model-B N = 32
values are labelled best found.  Item 5 (Chebyshev wording): ratios given for best classical (incl. ramped) and for Chebyshev alone.
Item 6 (far constraint): feasibility flags with the paper's definition everywhere.  Item 10 (N = 64 'optimum'): labelled 'best found
among all windows (a classical window)'.  Item 1.9 (certificate constant): E1b certificates recomputed with the corrected constant
(difference 5e-5 relative at c = 10).  Item 2(e) (Exp-5 step size): the E5 runs of this round use lr <= 8/(beta^2 m) (stable everywhere)
and the conformant run uses exactly 1/(beta^2 m).

### 8.6 Figure fixes (coordinator request) and one bookkeeping correction
* `fig_e1_eta_sweep`: legends moved below the panels with explicit margins (no overlap with the x-axis labels), labels shortened; re-exported.
* `fig_e5_conformant`: panel titles shortened, single suptitle with top margin, y-label shortened; re-exported.
* `fig_q_profiles` (replaces v0.2 fig1_q_profiles; `aistats_fig_q_profiles.py`): q(E) at N = 32, B = 8, g = 0.1, Model A vs Model B (m = 3)
  for tuned Kaiser (1.339 / 3.88e-5), Kaiser+ramp re-tuned with `exp12_windows.tune_2param` (Model A 0.588 with far 0.70, ramp -1.31 bins;
  Model B 1.96e-5, ramp -0.13 bins -- the stored v0.2 Model-B window 2.97e-4 predates the tuner fix), tuned Chebyshev (1.339 / 1.16e-5),
  and the task-aware window (Model A: 'certified optimum (LP, far-constrained)' 0.6935; Model B: 'task-aware window (best found, not
  certified)' 2.53e-6).  Palette unchanged.
* Bookkeeping correction: `aistats_e2_geometry.py` had saved its local task-aware windows under the same key as E1 (`taskaware`) and had
  overwritten the E1 windows at (B = 8, 16; g = 0.1, m = 3) with worse ones (3.47e-6 / 4.31e-4 instead of 2.53e-6 / 1.28e-4).  Fixed: E2 now
  saves under `taskaware_e2` (its 40 windows renamed), the E1 windows were restored from their `best_found` copies, and the theorem-conformant
  run (8.1), which had loaded the overwritten B = 16 window (Omega 4.3e-4), was re-run with the E1 window (1.28e-4): all losses unchanged to
  three digits, task-aware bias term 5.7e-5 -> 4.7e-5, max gradient bias 3.8e-6 -> 3.5e-6; `e5_conformant*.csv`, `paper_numbers.md` and the
  archive regenerated.  E2's CSV/figure are unaffected (they record its own windows).

### 8.7 Phase-2 audit fixes (P2.6 items 1-2 and 9)
* E1b certificates: the values quoted in Sec. 4 / 8.2 above (6.2e-4 Chebyshev, 2.7e-4 truncated optimum, ...) are the SUM form with the cut at
  E_min and are valid only if the ground energy equals E_min.  The valid spectrum-agnostic certificate is the MAX form of Cor. cor:app-recipe,
  tanh(Omega_S/4) + max{1, Q_eff} e^{-c} e^{beta(E_0^+ - E_min)} with E_0^+ = E_min + 0.02 range (factor e^{0.02B/1.04} = 1.85 at B = 32, 1.59 at
  B = 24).  Added as column `cert_trunc_max` to `aistats_e1b_truncated.py` (`eval_truncated`, `cert_trunc_max()`, `--recompute_certs`) and to
  the stored `e1b_truncated_windows.csv` / `_Qcap1.5.csv` (computed from the stored Omega_S, Q_eff; no re-run needed).  FINAL VALUES
  (eta = 1.25, B = 32): Kaiser 9.9e-4, Chebyshev 6.1e-4, truncated optimum Q_cap = 1.5 2.9e-4, Q_cap = 10 1.0e-3, full-interval optimum 0.13,
  Kaiser+ramp 0.25; (eta = 0.94, B = 24): 5.0e-4, 3.2e-4, 1.8e-4, 7.5e-4, 1.6e-2, 3.0e-2 -- identical to `results/audit_p2_e1b_certificates.csv`
  (column cert_max_agn).  `paper_numbers.md` (d) now quotes `cert_trunc_max` and marks the sum-form column "do not quote";
  `fig_e1b_cert_vs_realised` regenerated with the max-form values (legend below the axes, 7-pt labels).
* `fig_e1_eta_sweep`: now a single-column figure (3.25 in x 9.2 in, three stacked panels, fonts >= 7 pt, legends inside or below the panels,
  axes spanning the full width); Model-A f-domain values at B >= 12 drawn as open circles "f-domain search, not converged" without a
  connecting line (the task-aware line stops at B = 8); the wide layout is kept as `fig_e1_eta_sweep_wide`.
* Regenerated: `paper_numbers.md`, supplementary archive; `exp0_tests.py` and `audit_extra_tests.py` re-run (see reply).
