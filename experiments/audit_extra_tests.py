"""audit_extra_tests.py -- additional correctness tests proposed by the AUDIT (item 4e), in the style of exp0_tests.py.

  T9  Model-B gauge consistency: q from logq_pure, from Tr(M_i rho), from the LP linear map and from the accepted
      weight W/e^{-beta(E-Emin)} agree, and the gauge factor is exactly e^{-beta(Emin-Eref)}.
  T10 far-share consistency: taqpe.far_share == max_i (weight_matrix(far_D) . K)/(weight_matrix . K) == qfar_linear_map/q_linear_map.
  T11 LP lower bound <= exact Omega of random feasible windows (constrained and unconstrained LP, N=12, B=3):
      no window whose (training-grid) far share satisfies the LP's constraint may have a smaller training-grid Omega
      than the LP value; the LP's own spectral factor reproduces the LP's q to 1e-9.
  T12 spectral-factor round trip: autocorrelation(spectral_factor(r, 'late')) == r == autocorrelation(spectral_factor(r, 'early')),
      |f_late| is back-loaded and |f_early| is front-loaded, and both give the same log q.
  T13 dual certificate (Theorem 'Dual certificate') evaluated with the LP multipliers: sum(lambda) - delta*sum(gamma) == R_lp,
      and the certificate matrix sum_i (mu_i - lambda_i) M_i + sum_i gamma_i (M_i^far - ...) is PSD on the sampled positivity set
      (checked as: for 200 random control states feasible for the far constraint, q_max/q_min >= R_lp).
Run:  python audit_extra_tests.py   (exit code 0 == all pass)
"""
from __future__ import annotations
import sys, json
import numpy as np
from scipy.optimize import linprog
import taqpe as T
import autocorr_lp as L
from exp12_windows import make_setup

rng = np.random.default_rng(20260928)
RESULTS = {}


def check(name, cond, detail=""):
    RESULTS[name] = {"pass": bool(cond), "detail": detail}
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}")
    return bool(cond)


def random_window(N):
    return T.normalize(rng.normal(size=N) + 1j * rng.normal(size=N))


def random_density(N, rank):
    A = rng.normal(size=(N, rank)) + 1j * rng.normal(size=(N, rank)); rho = A @ A.conj().T
    return rho / np.trace(rho).real


def r_of_rho(rho):
    return np.array([np.trace(rho, offset=-d) for d in range(rho.shape[0])])


# ---------------------------------------------------------------- T9 Model-B gauge consistency
def test_modelB_gauge():
    worst, worst_gauge = 0.0, 0.0
    for N, B, g, m in [(16, 4.0, 0.1, 3), (32, 8.0, 0.1, 3), (32, 8.0, 0.1, 1), (16, 2.0, 0.2, 2)]:
        S = make_setup(N, B, g, "B", m)
        Eref_expected = S.Emin + S.dE * (S.jlo / N - g) / (1 - 2 * g)
        worst_gauge = max(worst_gauge, abs(np.exp(S.gauge) - np.exp(-S.beta * (S.Emin - Eref_expected))))
        E = np.concatenate([S.train_grid(1), rng.uniform(S.Emin, S.Emax, 5)])
        Ms = T.M_matrices(E, S); Aq = L.q_linear_map(S, E)
        for _ in range(3):
            f = random_window(N)
            K = T.kernel_pure(f, E, S)
            W = S.bj @ K[S.pbins, :]                       # actual accepted probability per attempt (reference Eref)
            q_def = W / np.exp(-S.beta * (E - S.Emin))     # paper eq. (q): absolute-throughput gauge
            q1 = np.exp(T.logq_pure(f, E, S)); q2 = T.eval_q_from_M(Ms, np.outer(f, f.conj())); q3 = Aq @ L.r_to_x(T.autocorrelation(f))
            worst = max(worst, np.abs(q1 / q_def - 1).max(), np.abs(q2 / q_def - 1).max(), np.abs(q3 / q_def - 1).max())
        rho = random_density(N, 3)
        q_mix = np.exp(T.logq_mixed(rho, E, S)); q2 = T.eval_q_from_M(Ms, rho); q3 = Aq @ L.r_to_x(r_of_rho(rho))
        worst = max(worst, np.abs(q2 / q_mix - 1).max(), np.abs(q3 / q_mix - 1).max())
    return check("T9_modelB_gauge_consistency", worst < 1e-10 and worst_gauge < 1e-14, f"max rel dev {worst:.1e}; gauge-factor dev {worst_gauge:.1e}")


# ---------------------------------------------------------------- T10 far-share consistency
def test_far_share_consistency():
    worst = 0.0
    for N, B, g, model, m in [(16, 4.0, 0.1, "A", 0), (32, 8.0, 0.1, "B", 3), (32, 8.0, 0.2, "B", 3), (16, 8.0, 0.1, "A", 0)]:
        S = make_setup(N, B, g, model, m)
        E = np.concatenate([S.train_grid(1), rng.uniform(S.Emin, S.Emax, 7)])
        Af, Aq = L.qfar_linear_map(S, E, 4.0), L.q_linear_map(S, E)
        for _ in range(4):
            f = random_window(N); x = L.r_to_x(T.autocorrelation(f)); K = T.kernel_pure(f, E, S)
            s_lp = (Af @ x) / (Aq @ x)
            s_w = np.sum(T.weight_matrix(S, E, 4.0) * K, axis=0) / np.sum(T.weight_matrix(S, E) * K, axis=0)
            worst = max(worst, np.abs(s_lp - s_w).max(), abs(T.far_share(f, E, S, 4.0) - s_w.max()))
    return check("T10_far_share_consistency", worst < 1e-10, f"max abs dev {worst:.1e}")


# ---------------------------------------------------------------- T11 LP lower bound <= exact Omega of feasible windows
def test_lp_lower_bound():
    N, B, g = 12, 3.0, 0.1
    S = make_setup(N, B, g, "B", 2)
    Etrain = S.train_grid(8)
    out_u = L.solve_lp(S, Etrain, pos_mult=64, max_cuts=20)
    out_c = L.solve_lp(S, Etrain, pos_mult=64, max_cuts=20, far_D=4.0, far_delta=1e-2)
    ok = out_u["success"] and out_c["success"]
    Aq, Af = L.q_linear_map(S, Etrain), L.qfar_linear_map(S, Etrain, 4.0)
    # (i) LP factor reproduces the LP's q
    fu = L.spectral_factor(out_u["r"]); qu = np.exp(T.logq_pure(fu, Etrain, S)); qr = Aq @ L.r_to_x(out_u["r"])
    fac_dev = float(np.abs(qu / qr - 1).max())
    # (ii) random windows (random, tapered, and perturbed LP factors) never beat the LP bounds
    worst_u, worst_c, n_feas = 0.0, 0.0, 0
    for k in range(400):
        if k % 4 == 0:
            f = random_window(N)
        elif k % 4 == 1:
            f = T.w_kaiser(N, rng.uniform(0, 20)) * np.exp(-2j * np.pi * rng.uniform(-3, 3) * np.arange(N) / N)
        elif k % 4 == 2:
            f = L.spectral_factor(out_c["r"]) + 0.05 * rng.normal(size=N) * np.exp(2j * np.pi * rng.uniform(size=N))
        else:
            f = L.spectral_factor(out_u["r"]) + 0.02 * (rng.normal(size=N) + 1j * rng.normal(size=N))
        f = T.normalize(f); x = L.r_to_x(T.autocorrelation(f)); q = Aq @ x
        om = T.omega(np.log(np.maximum(q, 1e-300)))
        worst_u = max(worst_u, out_u["Omega_lp"] - om)
        if ((Af @ x) <= 1e-2 * q.min() * (1 + 1e-9)).all():    # feasible for the LP's far constraint (q_far <= delta q_min)
            n_feas += 1; worst_c = max(worst_c, out_c["Omega_lp"] - om)
    return check("T11_LP_lower_bound_never_beaten", ok and fac_dev < 1e-7 and worst_u <= 1e-9 and worst_c <= 1e-9,
                 f"Omega_lp(unc)={out_u['Omega_lp']:.4e} Omega_lp(far)={out_c['Omega_lp']:.4e}; factor-vs-LP q dev {fac_dev:.1e}; "
                 f"max(Omega_lp - Omega_window): unconstrained {worst_u:+.1e}, constrained {worst_c:+.1e} over {n_feas} feasible windows")


# ---------------------------------------------------------------- T12 spectral factor round trip
def test_spectral_factor_roundtrip():
    worst_r, worst_q, load_ok = 0.0, 0.0, True
    for N in (8, 16, 32):
        S = make_setup(N, 4.0, 0.1, "B", 3); E = S.val_grid(4)
        for _ in range(3):
            f0 = random_window(N); r0 = T.autocorrelation(f0)
            for prefer in ("late", "early"):
                f = L.spectral_factor(r0, prefer)
                worst_r = max(worst_r, float(np.abs(T.autocorrelation(f) - r0).max()))
                worst_q = max(worst_q, float(np.abs(T.logq_pure(f, E, S) - T.logq_pure(f0, E, S)).max()))
            fl, fe = L.spectral_factor(r0, "late"), L.spectral_factor(r0, "early")
            t = np.arange(N)
            load_ok &= bool((np.abs(fl) ** 2 @ t) >= (np.abs(fe) ** 2 @ t))      # late factor has larger mean time index
            load_ok &= bool(np.abs(fe - np.conj(fl[::-1])).max() < 1e-12)          # early = conjugate reversal of late
    return check("T12_spectral_factor_roundtrip_late_and_early", worst_r < 1e-8 and worst_q < 1e-8 and load_ok,
                 f"max |r(f)-r| {worst_r:.1e}; max |logq(f)-logq(f0)| {worst_q:.1e}; loading order ok={load_ok}")


# ---------------------------------------------------------------- T13 dual certificate with far multipliers
def test_dual_certificate():
    N, B, g = 12, 3.0, 0.1
    S = make_setup(N, B, g, "A", 0); Etrain = S.train_grid(4); nq = len(Etrain); delta = 1e-2
    Aq = L.q_linear_map(S, Etrain); Af = L.qfar_linear_map(S, Etrain, 4.0)
    thetas = np.linspace(0, 2 * np.pi, 128 * N, endpoint=False); Ap = L.p_linear_map(N, thetas)
    nvar = 2 * N - 1; c = np.zeros(nvar + 1); c[-1] = 1.0
    bounds = [(0, None)] + [(None, None)] * (nvar - 1) + [(1.0, None)]
    G = np.vstack([np.hstack([-Aq, np.zeros((nq, 1))]), np.hstack([Aq, -np.ones((nq, 1))]), np.hstack([Af - delta * Aq, np.zeros((nq, 1))]), np.hstack([-Ap, np.zeros((Ap.shape[0], 1))])])
    h = np.concatenate([-np.ones(nq), np.zeros(nq), np.zeros(nq), np.zeros(Ap.shape[0])])
    res = linprog(c, A_ub=G, b_ub=h, bounds=bounds, method="highs-ds")
    marg = -np.asarray(res.ineqlin.marginals); lam, mu, gam, nu = marg[:nq], marg[nq:2 * nq], marg[2 * nq:3 * nq], marg[3 * nq:]
    R = res.x[-1]
    # dual objective with the paper-form far constraint (q_far <= delta q): sum(lambda) (the gamma rows are homogeneous)
    dual_ok = abs(lam.sum() - R) < 1e-7 * R and abs(mu.sum() - 1) < 1e-7
    # certificate matrix: sum_i (mu_i - lam_i) M_i + sum_i gam_i (Mfar_i - delta M_i) must be PSD *modulo* the sampled positivity rows;
    # test the implied statement directly on random feasible control states: q_max/q_min >= R
    Ms = T.M_matrices(Etrain, S)
    worst = np.inf; n_feas = 0
    r_opt = L.x_to_r(res.x[:nvar], N); f_opt = L.spectral_factor(r_opt / r_opt[0].real)
    for k in range(300):
        if k % 3 == 0:      # mixtures of perturbed LP factors (feasible with high probability)
            V = np.stack([T.normalize(f_opt + 0.03 * (rng.normal(size=N) + 1j * rng.normal(size=N))) for _ in range(3)], axis=1)
            w = rng.dirichlet(np.ones(3)); rho = (V * w) @ V.conj().T
        elif k % 3 == 1:    # tapered windows with a ramp (one-sided kernels satisfy the far constraint)
            f = T.normalize(T.w_kaiser(N, rng.uniform(4, 16)) * np.exp(-2j * np.pi * rng.uniform(-2.5, 0.5) * np.arange(N) / N)); rho = np.outer(f, f.conj())
        else:
            rho = random_density(N, rng.integers(1, N + 1))
        q = T.eval_q_from_M(Ms, rho); x = L.r_to_x(r_of_rho(rho))
        if ((Af @ x) <= delta * q * (1 + 1e-9)).all():
            n_feas += 1; worst = min(worst, q.max() / q.min() - R)
    return check("T13_dual_certificate_multipliers", dual_ok and worst >= -1e-9,
                 f"R_lp={R:.5f} sum(lambda)={lam.sum():.5f} sum(mu)={mu.sum():.5f}; min(q_max/q_min - R) over {n_feas} feasible states = {worst:+.2e}")


if __name__ == "__main__":
    tests = [test_modelB_gauge, test_far_share_consistency, test_lp_lower_bound, test_spectral_factor_roundtrip, test_dual_certificate]
    allok = all([t() for t in tests])
    json.dump(RESULTS, open("results/audit_extra_tests.json", "w"), indent=1)
    print("ALL PASS" if allok else "FAILURES PRESENT")
    sys.exit(0 if allok else 1)
