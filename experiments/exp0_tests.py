"""Experiment 0 -- correctness and invariance tests for the frozen model.

Run:  python exp0_tests.py      (exit code 0 == all tests pass)
Every later experiment is blocked on this file passing.
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
from numpy.fft import ifft
import taqpe as T

rng = np.random.default_rng(20260927)
RESULTS = {}


def check(name, cond, detail=""):
    RESULTS[name] = {"pass": bool(cond), "detail": detail}
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}")
    return bool(cond)


def random_window(N):
    return T.normalize(rng.normal(size=N) + 1j * rng.normal(size=N))


def random_density(N, rank=None):
    r = rank or N
    A = rng.normal(size=(N, r)) + 1j * rng.normal(size=(N, r))
    rho = A @ A.conj().T
    return rho / np.trace(rho).real


# ---------------------------------------------------------------- 1. kernel is a probability distribution
def test_kernel_normalisation():
    ok, worst = True, 0.0
    for N in (8, 16, 32):
        S = T.Setup(N, 4.0, 0.1)
        E = np.linspace(-0.3, 1.3, 257)  # includes outside-enclosure energies
        K = T.kernel_pure(random_window(N), E, S)
        worst = max(worst, float(np.abs(K.sum(axis=0) - 1).max()), float(-K.min()))
        Km = T.kernel_mixed(random_density(N, 3), E, S)
        worst = max(worst, float(np.abs(Km.sum(axis=0) - 1).max()), float(-Km.min()))
    return check("kernel_nonneg_and_sums_to_one", worst < 1e-10, f"worst dev {worst:.2e}")


# ---------------------------------------------------------------- 2. direct circuit simulation == kernel formula
def qft_inverse_matrix(N):
    j, k = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return np.exp(-2j * np.pi * j * k / N) / np.sqrt(N)


def test_statevector_matches_kernel():
    N, g = 16, 0.1
    S = T.Setup(N, 3.0, g)
    f = random_window(N)
    # (a) single eigenstate: controlled powers multiply f_t by e^{2 pi i t phi}
    E = 0.371
    phi = float(S.phi(E))
    psi = f * np.exp(2j * np.pi * np.arange(N) * phi)
    out = qft_inverse_matrix(N) @ psi
    K_direct = np.abs(out) ** 2
    K_formula = T.kernel_pure(f, np.array([E]), S)[:, 0]
    err_a = float(np.abs(K_direct - K_formula).max())
    # (b) 2-qubit non-commuting Hamiltonian, maximally mixed input, full QPE unitary
    d = 4
    Hm = rng.normal(size=(d, d)); Hm = Hm + Hm.T
    ev, U = np.linalg.eigh(Hm)
    Emin, Emax = ev.min(), ev.max()
    S2 = T.Setup(N, 3.0, g, Emin, Emax)
    UH = U @ np.diag(np.exp(2j * np.pi * S2.phi(ev))) @ U.conj().T
    # full unitary on control (x) system:  QFT^-1 (x) I  *  sum_t |t><t| (x) UH^t
    V = np.zeros((N * d, N * d), dtype=complex)
    UHt = np.eye(d, dtype=complex)
    for t in range(N):
        V[t * d:(t + 1) * d, t * d:(t + 1) * d] = UHt
        UHt = UHt @ UH
    V = np.kron(qft_inverse_matrix(N), np.eye(d)) @ V
    rho_in = np.kron(np.outer(f, f.conj()), np.eye(d) / d)
    rho_out = V @ rho_in @ V.conj().T
    err_b = 0.0
    K_formula = T.kernel_pure(f, ev, S2)  # (N, d)
    for j in range(N):
        Pj = np.zeros((N, N)); Pj[j, j] = 1
        blk = np.kron(Pj, np.eye(d)) @ rho_out @ np.kron(Pj, np.eye(d))
        sys_state = blk.reshape(N, d, N, d)[j, :, j, :]
        pj = np.trace(sys_state).real
        # predicted: (1/d) sum_a K(j|E_a) |a><a|
        pred = U @ np.diag(K_formula[j, :] / d) @ U.conj().T
        err_b = max(err_b, float(np.abs(sys_state - pred).max()))
    return check("statevector_equals_kernel", err_a < 1e-12 and err_b < 1e-12,
                 f"eigenstate err {err_a:.1e}, noncommuting joint-state err {err_b:.1e}")


# ---------------------------------------------------------------- 3. decoded-energy offset is a gauge
def test_offset_gauge():
    N = 16
    S = T.Setup(N, 6.0, 0.1)
    f = T.w_kaiser(N, 8.0)
    evals = np.sort(rng.uniform(0, 1, size=12))
    p, pt = T.approx_gibbs_weights(evals, lambda E: T.logq_pure(f, E, S), S)
    # add constant offset b to every decoded energy => q -> e^{-beta b} q
    b = 0.37
    p2, pt2 = T.approx_gibbs_weights(evals, lambda E: T.logq_pure(f, E, S) - S.beta * b, S)
    err = float(np.abs(pt - pt2).max())
    om1 = T.omega(T.logq_pure(f, evals, S)); om2 = T.omega(T.logq_pure(f, evals, S) - S.beta * b)
    return check("decoded_offset_is_gauge", err < 1e-14 and abs(om1 - om2) < 1e-12,
                 f"state change {err:.1e}, Omega change {abs(om1-om2):.1e}")


# ---------------------------------------------------------------- 4. phase ramp invariance in the unwrapped interior model
def interior_logq(f, delta, eta, krange):
    """Unwrapped interior model: outputs k in krange, true fractional phase delta, weight e^{-eta (k-delta)}."""
    N = len(f); t = np.arange(N)
    amp = np.array([(f * np.exp(2j * np.pi * t * (delta - k) / N)).sum() / np.sqrt(N) for k in krange])
    K = np.abs(amp) ** 2
    return np.log((K * np.exp(-eta * (krange - delta))).sum())


def test_phase_ramp_invariance():
    N, eta = 16, 0.3
    f = T.normalize(T.w_kaiser(N, 9.0))
    krange = np.arange(-4 * N, 4 * N + 1)  # 'same integer range for all delta'
    deltas = np.linspace(0, 1, 41, endpoint=False)
    s = 0.37
    fs = f * np.exp(-2j * np.pi * s * np.arange(N) / N)
    lq0 = np.array([interior_logq(f, d, eta, krange) for d in deltas])
    lqs = np.array([interior_logq(fs, d, eta, krange) for d in deltas])
    # identity q_{f^(s)}(delta) = e^{eta s} q_f(delta - s)
    lq_pred = eta * s + np.array([interior_logq(f, d - s, eta, krange) for d in deltas])
    err_identity = float(np.abs(lqs - lq_pred).max())
    # Consequence: the log spread over any delta-interval J is *translated*: osc_J log q_{f(s)} = osc_{J-s} log q_f.
    fine = np.linspace(0, 1, 401, endpoint=False)
    osc_s = T.omega(np.array([interior_logq(fs, d, eta, krange) for d in fine]))
    osc_shifted = T.omega(np.array([interior_logq(f, d - s, eta, krange) for d in fine]))
    err_osc = abs(osc_s - osc_shifted)
    # Informational: full-period invariance additionally needs q_f to be 1-periodic in delta, which requires a
    # shift-invariant (infinite) output range. With the Boltzmann tilt that sum diverges for any finite window,
    # so in every finite model the ramp changes Omega through the truncation/guard boundary. Record the size.
    osc0 = T.omega(np.array([interior_logq(f, d, eta, krange) for d in fine]))
    S = T.Setup(N, eta * N * 0.8, 0.1)  # guarded frozen model with the same eta
    om_guard = [T.omega(T.logq_pure(f * np.exp(-2j * np.pi * ss * np.arange(N) / N), S.val_grid(16), S)) for ss in (0.0, s, 0.5)]
    RESULTS["phase_ramp_boundary_effect_info"] = {
        "interior_osc_no_ramp": osc0, "interior_osc_ramp": osc_s,
        "guarded_Omega_ramp_0_s_half": om_guard,
        "note": "ramp is a translation of q in the interior model; any Omega change is a truncation/guard boundary effect"}
    print(f"       info: interior osc {osc0:.4f} -> {osc_s:.4f} with ramp s={s}; guarded-model Omega for ramps (0,{s},0.5): "
          + ", ".join(f"{o:.4f}" for o in om_guard))
    return check("phase_ramp_covariance_interior", err_identity < 1e-9 and err_osc < 1e-9,
                 f"identity err {err_identity:.1e}; translated-osc err {err_osc:.1e}")


# ---------------------------------------------------------------- 5. sharp trace-distance bound
def test_trace_bound():
    worst_ratio = 0.0
    for _ in range(2000):
        n = rng.integers(2, 12)
        p = rng.dirichlet(np.ones(n))
        lq = rng.uniform(-3, 3, size=n)
        om = lq.max() - lq.min()
        pt = p * np.exp(lq); pt /= pt.sum()
        D = T.trace_distance_diag(p, pt)
        worst_ratio = max(worst_ratio, D / T.trace_bound(om))
    # two-level equality construction
    r = 7.3
    th = 1 / (np.sqrt(r) + 1)
    p = np.array([1 - th, th]); q = np.array([1.0, r])
    pt = p * q / (p * q).sum()
    eq_gap = abs(T.trace_distance_diag(p, pt) - T.trace_bound(np.log(r)))
    return check("trace_bound_never_violated_and_tight", worst_ratio <= 1 + 1e-12 and eq_gap < 1e-14,
                 f"max D/bound = {worst_ratio:.6f}; two-level equality gap {eq_gap:.1e}")


# ---------------------------------------------------------------- 6. mixed state == classical randomisation == Tr(M_i rho)
def test_mixed_randomisation():
    N = 16
    S = T.Setup(N, 5.0, 0.1)
    E = S.train_grid(2)
    rho = random_density(N, 4)
    w, V = np.linalg.eigh(rho)
    q_rand = sum(w[k] * np.exp(T.logq_pure(V[:, k], E, S)) for k in range(N) if w[k] > 1e-14)
    q_mixed = np.exp(T.logq_mixed(rho, E, S))
    Ms = T.M_matrices(E, S)
    q_M = T.eval_q_from_M(Ms, rho)
    # also pure state through M
    f = random_window(N)
    q_pureM = T.eval_q_from_M(Ms, np.outer(f, f.conj()))
    q_pure = np.exp(T.logq_pure(f, E, S))
    err = max(np.abs(q_rand / q_mixed - 1).max(), np.abs(q_M / q_mixed - 1).max(), np.abs(q_pureM / q_pure - 1).max())
    psd = np.linalg.eigvalsh(Ms).min()
    return check("mixed_equals_randomisation_and_TrM", err < 1e-9 and psd > -1e-10,
                 f"max rel err {err:.1e}; min eig(M_i) {psd:.1e}")


# ---------------------------------------------------------------- 7. agreement with the folder's reference implementation
def test_reference_agreement():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import kernel_reference as KR
    except Exception as e:
        return check("reference_implementation_agreement", False, f"could not import: {e}")
    N, beta, g = 32, 8.0, 0.1
    S = T.Setup(N, beta, g)
    E = np.linspace(0, 1, 4097)
    worst = 0.0
    for name, f in KR.windows(N).items():
        q_ref, _, _ = KR.thermal_q_pure(f, E, beta, g)
        lq = T.logq_pure(f, E, S)
        worst = max(worst, float(np.abs(np.exp(lq) / q_ref - 1).max()))
    return check("reference_implementation_agreement", worst < 1e-10, f"max rel dev {worst:.1e}")


# ---------------------------------------------------------------- 8. analytic gradient of the pure objective
def test_gradient():
    N = 12
    S = T.Setup(N, 4.0, 0.1)
    E = S.train_grid(2)
    f = random_window(N) * 1.7
    wts = rng.normal(size=len(E))
    lq, G = T.logq_and_grad(f, E, S, wts)
    L = lambda ff: float(np.dot(wts, T.logq_and_grad(ff, E, S, np.zeros(len(E)))[0]))
    h = 1e-6
    num = np.zeros(N, dtype=complex)
    for t in range(N):
        e = np.zeros(N, dtype=complex); e[t] = 1
        dre = (L(f + h * e) - L(f - h * e)) / (2 * h)
        dim = (L(f + 1j * h * e) - L(f - 1j * h * e)) / (2 * h)
        num[t] = dre + 1j * dim
    ana = 2 * G  # dL/dRe + i dL/dIm = 2 dL/dconj(f)
    err = float(np.abs(num - ana).max() / np.abs(num).max())
    return check("analytic_gradient_matches_finite_difference", err < 1e-6, f"rel err {err:.1e}")


if __name__ == "__main__":
    t0 = time.time()
    tests = [test_kernel_normalisation, test_statevector_matches_kernel, test_offset_gauge,
             test_phase_ramp_invariance, test_trace_bound, test_mixed_randomisation,
             test_reference_agreement, test_gradient]
    allok = all([t() for t in tests])
    json.dump(RESULTS, open("results/exp0_tests.json", "w"), indent=1)
    print(f"\n{'ALL PASS' if allok else 'FAILURES PRESENT'} in {time.time()-t0:.1f}s")
    sys.exit(0 if allok else 1)
