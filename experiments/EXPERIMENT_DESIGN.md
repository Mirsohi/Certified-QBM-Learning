# Task-Aware QPE for Gibbs/QBM Learning - Experiment Design v0.1

## Goal
Determine whether optimizing a QPE control window for *thermal distortion* produces a meaningful and certifiable advantage over standard/confidence-optimal tapers, and whether that advantage survives guard bands, acceptance probability, and QBM training.

## Frozen conventions
- Energy range: `Emin=0`, `Emax=1` for window-discovery experiments.
- Guard map: `phi(E) = g + (1-2g) E`.
- Physical bins: `g <= j/N <= 1-g`.
- Decode: `E_j = (j/N-g)/(1-2g)`.
- Boltzmann accept weight: `b_j = exp(-beta E_j)`.
- Exact finite QPE kernel only; no Gaussian-DFT approximation.
- Primary state metric: `Omega = max_E log q(E) - min_E log q(E)`.
- State certificate: `trace_bound = tanh(Omega/4)`.
- Throughput metric: `q_min = min_E q(E)`; for a fixed Hamiltonian also compute exact `p_acc`.

## Core parameter grid
- N: 8, 16, 32, 64. Add 128 if the SDP solver is stable.
- B = beta*(Emax-Emin): 1, 2, 4, 8, 16, 32.
- g: 0.05, 0.10, 0.20.
- Throughput floors alpha: 0, 0.25, 0.50, 0.75, 0.90 when feasible.
- SDP training grid: 8N true-energy points.
- Validation grid: >=128N points + local scalar maximization in every suspicious cell.

## Baselines
1. Rectangular/uniform.
2. Sine.
3. Hann.
4. Hamming.
5. Gaussian; tune sigma/N.
6. Kaiser; tune beta_window.
7. Dolph-Chebyshev; tune attenuation.
8. DPSS; tune NW for thermal objective.
9. DPSS at conventional confidence-optimal setting.
10. Unrestricted real pure state.
11. Unrestricted complex pure state.
12. Mixed/randomized SDP optimum.

Every parametric baseline is tuned on the same training grid and evaluated on the same held-out dense grid.

## Experiment 0 - unit tests
- Kernel nonnegative and sums to one.
- Direct statevector amplitude equals analytic kernel.
- Constant decoded-energy offset leaves normalized Gibbs state unchanged.
- Phase ramp preserves full-period interior Omega.
- Empirical trace distance <= tanh(Omega/4).
- Mixed-state formula equals classical randomization over its eigen-decomposition.

## Experiment 1 - mixed-state SDP discovery
For each (N,B,g,alpha):
1. Build PSD matrices M(E_i) such that q_i = Tr(M_i rho).
2. Bisection on ratio R.
3. Feasibility variables: Hermitian rho >= 0, Tr rho = 1, scalar c >= alpha.
4. Constraints: c <= Tr(M_i rho) <= R*c.
5. Stop at relative bisection tolerance 1e-4.
6. Store R, Omega=log R, c/q_min, q_max, eigenvalues/rank of rho, solver status, duals if available.
7. Validate densely out of sample.

Main outputs:
- heatmap: improvement in tanh(Omega/4) vs best tuned pure baseline;
- accuracy-throughput Pareto front;
- spectrum/rank of rho*;
- optimizer matrix and leading eigenvector;
- autocorrelation/Fourier multiplier.

## Experiment 2 - pure-window optimization
Parameterize complex z in C^N and f=z/||z||.
Optimize smoothed range:
    Omega_tau = tau*LSE(log q/tau) + tau*LSE(-log q/tau)
Anneal tau from 0.1 to 0.01 to 0.002, then score exact Omega.

Use >=20 restarts:
- best named windows;
- leading eigenvectors of SDP rho*;
- random complex Gaussian starts.

Run variants:
- nonnegative real;
- signed real;
- unrestricted complex.

Record pure-mixed gap and structure.

## Experiment 3 - continuous certification and scaling
For selected (B,g), run N=16..512 for pure methods.
Evaluate two asymptotic slices:
- fixed B as N increases;
- fixed eta = B/[N(1-2g)] as N increases.

Fit only as diagnostics:
- c*N^-p;
- c*exp(-a*N);
- c*exp(-a*N/B).
Do not claim scaling until at least 4-5 sizes lie in a stable regime.

Inspect:
- amplitude profile |f_t|;
- phase arg(f_t);
- autocorrelation r_f(d);
- multiplier r_f(d) b_hat(d).

## Experiment 4 - exact small Hamiltonians
### Diagonal
Random sparse Ising models, n=6,8,10.

### Noncommuting
TFIM / Heisenberg-like models, n=4,6,8.

Metrics:
- exact trace distance;
- theorem bound tanh(Omega/4);
- fidelity;
- relative entropy when finite;
- error in each QBM generator expectation;
- guard rejection probability;
- Boltzmann acceptance probability;
- expected QPE attempts per accepted sample.

Use at least 30 random Hamiltonian instances per setting where exact diagonalization is cheap.

## Experiment 5 - QBM training
### Teacher-student classical
- n=6-10 visible Ising QBM.
- Random bounded teacher parameters.
- Exact target distribution.

### Teacher-student quantum
- n=4-6.
- Ansatz terms Z_i, Z_i Z_j, X_i.
- Exact target Gibbs state from held-out teacher parameters.

Training:
- projected gradient descent inside a fixed parameter box, guaranteeing one global spectral enclosure;
- first deterministic expected gradients (isolates systematic QPE bias);
- then finite-shot gradients.

Compare exact Gibbs, rectangular, confidence-DPSS, thermal-DPSS, tuned Kaiser/Chebyshev/Gaussian, best pure task-aware, mixed randomized.

Report loss / expectation-value error vs:
1. iterations;
2. accepted Gibbs samples;
3. cumulative simulated Hamiltonian-evolution time (primary resource plot).

Use >=20 seeds.

## Fairness rules
Never compare windows with different N without also reporting evolution time.
Always report guard rejection and Boltzmann rejection.
Tune all families on the same training grid.
Evaluate on held-out dense energies.
Keep the QBM spectral enclosure fixed during training.
Separate control-state preparation cost from Hamiltonian evolution cost.
Do not claim quantum speedup from window improvement alone.

## Ablations
- guard g = 0, .05, .10, .20;
- P1 state-only vs P2 throughput-constrained;
- pure vs mixed;
- real vs complex;
- confidence-tuned vs thermally tuned DPSS;
- phase-ramp parameter on/off;
- grid density;
- exact vs approximate preparation of discovered windows;
- fixed B vs fixed eta scaling.

## Decision rules
- If SDP is near rank-one and has a stable nonstandard shape: derive analytic optimal/near-optimal taper.
- If Kaiser/DPSS lies on the certified frontier: prove near-optimality for that known window under the Gibbs objective.
- If mixed substantially beats pure: study randomized-window advantage and integrality gap.
- If benefit occurs only at boundaries: reframe around guard-band/thermal leakage control.
- If no meaningful benefit survives throughput and preparation cost: do not claim a new window; retain the error-transfer theory as part of a broader QBM/Gibbs paper.
