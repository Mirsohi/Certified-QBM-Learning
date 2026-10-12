"""taqpe.py -- Task-aware QPE for Gibbs learning: shared numerical core.

Frozen conventions (Draft v0.1, Sec. 2):
  * energy enclosure [Emin, Emax], default [0, 1]
  * phase map   phi(E) = g + (1-2g)(E-Emin)/(Emax-Emin)
  * physical bins  P_g = { j : g <= j/N <= 1-g }
  * decode      E_j = Emin + (Emax-Emin)(j/N - g)/(1-2g)
  * accept      b_j = exp(-beta (E_j - Emin))
  * exact finite kernel  K_f(j|E) = |(1/sqrt N) sum_t f_t e^{2 pi i t (phi(E)-j/N)}|^2
  * distortion  q(E) = sum_{j in P} K(j|E) e^{-beta (E_j - E)}
  * Omega = max log q - min log q ;  trace certificate tanh(Omega/4)

Everything here is exact finite arithmetic; no Gaussian/Poisson approximation.
"""
from __future__ import annotations

import numpy as np
from numpy.fft import fft, ifft
from scipy import optimize
from scipy.signal import windows as spwin

# ----------------------------------------------------------------------------
# Geometry / decoding
# ----------------------------------------------------------------------------


class Setup:
    """Bundle of (N, beta, g, Emin, Emax) plus derived decoding data."""

    def __init__(self, N: int, beta: float, g: float = 0.1, Emin: float = 0.0, Emax: float = 1.0,
                 jlo: int | None = None, jhi: int | None = None):
        """jlo/jhi: optional accepted-bin range (Model B, 'extended decoding').  Default (None) is the frozen
        Model A: accept exactly the bins with g <= j/N <= 1-g.  In Model B the accept reference energy is the
        lowest accepted decoded energy (a gauge choice), so b_j <= 1 always holds."""
        self.N, self.beta, self.g, self.Emin, self.Emax = int(N), float(beta), float(g), float(Emin), float(Emax)
        self.dE = self.Emax - self.Emin
        j = np.arange(self.N)
        if jlo is None and jhi is None:
            self.mask = (j / self.N >= self.g - 1e-12) & (j / self.N <= 1.0 - self.g + 1e-12)
            self.model = "A"
        else:
            jlo = 0 if jlo is None else int(jlo)
            jhi = self.N - 1 if jhi is None else int(jhi)
            self.mask = (j >= jlo) & (j <= jhi)
            self.model = "B"
        self.jlo, self.jhi = int(j[self.mask].min()), int(j[self.mask].max())
        self.pbins = j[self.mask]
        self.Ej = self.Emin + self.dE * (self.pbins / self.N - self.g) / (1.0 - 2.0 * self.g)
        self.Eref = self.Emin if self.model == "A" else float(self.Ej.min())
        # relative Boltzmann accept weights on accepted bins (<= 1)
        self.bj = np.exp(-self.beta * (self.Ej - self.Eref))
        # absolute-throughput convention: q(E) = [actual accepted weight] / exp(-beta (E - Emin)).
        # With reference Eref <= Emin this equals sum_j K e^{-beta(E_j - E)} times exp(-beta (Emin - Eref)).
        self.gauge = -self.beta * (self.Emin - self.Eref)  # <= 0, zero in Model A
        # full-length accept vector (zero on guard bins)
        self.b_full = np.zeros(self.N)
        self.b_full[self.pbins] = self.bj
        self.h = self.dE / (self.N * (1.0 - 2.0 * self.g))  # energy per bin
        self.B = self.beta * self.dE
        self.eta = self.beta * self.h

    def phi(self, E):
        E = np.asarray(E, dtype=float)
        return self.g + (1.0 - 2.0 * self.g) * (E - self.Emin) / self.dE

    def train_grid(self, mult: int = 8):
        return np.linspace(self.Emin, self.Emax, mult * self.N + 1)

    def val_grid(self, mult: int = 128):
        return np.linspace(self.Emin, self.Emax, mult * self.N + 1)


# ----------------------------------------------------------------------------
# Kernel and distortion for pure and mixed control states
# ----------------------------------------------------------------------------


def normalize(f):
    f = np.asarray(f, dtype=complex)
    n = np.linalg.norm(f)
    if n == 0:
        raise ValueError("zero window")
    return f / n


def amplitudes(f, E, S: Setup):
    """a(j|E) for all bins j and energies E. Returns array (N, M) [bin, energy]."""
    f = np.asarray(f, dtype=complex)
    N = S.N
    t = np.arange(N)
    x = S.phi(E)
    A = f[:, None] * np.exp(2j * np.pi * t[:, None] * x[None, :])
    # a(j|E) = (1/sqrt N) sum_t A[t] e^{-2 pi i t j / N} = fft along t / sqrt N
    return fft(A, axis=0) / np.sqrt(N)


def kernel_pure(f, E, S: Setup):
    """K_f(j|E), shape (N, M)."""
    return np.abs(amplitudes(normalize(f), E, S)) ** 2


def kernel_mixed(rho, E, S: Setup):
    """K_rho(j|E) = <v_j(E)| rho |v_j(E)>, shape (N, M).  rho Hermitian PSD, trace 1."""
    rho = np.asarray(rho, dtype=complex)
    w, V = np.linalg.eigh((rho + rho.conj().T) / 2)
    w = np.clip(w, 0, None)
    K = np.zeros((S.N, len(np.atleast_1d(E))))
    for k in range(len(w)):
        if w[k] > 1e-15:
            K += w[k] * np.abs(amplitudes(V[:, k], E, S)) ** 2
    return K


def q_from_kernel(K, E, S: Setup):
    """q(E) = sum_{j in P} K(j|E) exp(-beta (E_j - E)); also W and guard survival."""
    E = np.atleast_1d(np.asarray(E, dtype=float))
    KP = K[S.pbins, :]  # (|P|, M)
    W = S.bj @ KP  # unnormalized accepted weight, relative to exp(-beta Emin)
    ideal = np.exp(-S.beta * (E - S.Emin))
    q = W / ideal
    survival = KP.sum(axis=0)
    return q, W, survival


def logq_pure(f, E, S: Setup):
    """log q(E) computed stably: log sum_j K(j|E) exp(-beta (E_j - E))."""
    K = kernel_pure(f, E, S)
    E = np.atleast_1d(np.asarray(E, dtype=float))
    # log-sum-exp over physical bins
    L = np.log(np.maximum(K[S.pbins, :], 1e-300)) - S.beta * (S.Ej[:, None] - E[None, :])
    m = L.max(axis=0)
    return m + np.log(np.exp(L - m).sum(axis=0)) + S.gauge


def logq_mixed(rho, E, S: Setup):
    K = kernel_mixed(rho, E, S)
    E = np.atleast_1d(np.asarray(E, dtype=float))
    L = np.log(np.maximum(K[S.pbins, :], 1e-300)) - S.beta * (S.Ej[:, None] - E[None, :])
    m = L.max(axis=0)
    return m + np.log(np.exp(L - m).sum(axis=0)) + S.gauge


def omega(logq):
    logq = np.asarray(logq, dtype=float)
    if not np.all(np.isfinite(logq)):
        return np.inf
    return float(logq.max() - logq.min())


def trace_bound(om):
    return float(np.tanh(om / 4.0))


def refined_omega(logq_fn, S: Setup, mult: int = 128):
    """Dense validation grid + local 1-D refinement around the extrema of log q.

    logq_fn : callable E -> log q(E)
    Returns (Omega, Emax_arg, Emin_arg, qmin_dense) with the local refinement."""
    E = S.val_grid(mult)
    lq = logq_fn(E)
    imax, imin = int(np.argmax(lq)), int(np.argmin(lq))
    dE = E[1] - E[0]

    def refine(i, sign):
        lo, hi = max(S.Emin, E[i] - dE), min(S.Emax, E[i] + dE)
        res = optimize.minimize_scalar(lambda e: sign * float(logq_fn(np.array([e]))[0]),
                                       bounds=(lo, hi), method="bounded",
                                       options={"xatol": 1e-12})
        return sign * res.fun, res.x

    hi_val, hi_arg = refine(imax, -1.0)
    lo_val, lo_arg = refine(imin, +1.0)
    hi_val = max(hi_val, lq[imax])
    lo_val = min(lo_val, lq[imin])
    return float(hi_val - lo_val), float(hi_arg), float(lo_arg), float(np.exp(lo_val))


# ----------------------------------------------------------------------------
# Finite-grid PSD matrices  q_i(rho) = Tr(M_i rho)
# ----------------------------------------------------------------------------


def M_matrices(E, S: Setup):
    """Return array (M, N, N) of Hermitian PSD matrices with q(E_i; rho) = Tr(M_i rho).

    M_i = sum_{j in P} e^{-beta (E_j - E_i)} |v_j(E_i)><v_j(E_i)|,
    v_j(E)_t = (1/sqrt N) e^{-2 pi i t (phi(E) - j/N)}."""
    E = np.atleast_1d(np.asarray(E, dtype=float))
    N, t = S.N, np.arange(S.N)
    x = S.phi(E)
    out = np.empty((len(E), N, N), dtype=complex)
    for i, (xi, Ei) in enumerate(zip(x, E)):
        # V[t, j] = v_j(E_i)_t for j in P
        V = np.exp(-2j * np.pi * t[:, None] * (xi - S.pbins[None, :] / N)) / np.sqrt(N)
        w = np.exp(-S.beta * (S.Ej - Ei) + S.gauge)
        out[i] = (V * w[None, :]) @ V.conj().T
    return out


def eval_q_from_M(Ms, rho):
    """q_i = Re Tr(M_i rho) for all i (vectorised)."""
    return np.real(np.einsum("iab,ba->i", Ms, rho))


# ----------------------------------------------------------------------------
# Window families
# ----------------------------------------------------------------------------


def w_rect(N):
    return np.ones(N)


def w_sine(N):
    t = np.arange(N)
    return np.sin(np.pi * (t + 1) / (N + 1))


def w_hann(N):
    return np.hanning(N)


def w_hamming(N):
    return np.hamming(N)


def w_gauss(N, s):
    """Centered Gaussian with std s*N (s dimensionless)."""
    t = np.arange(N)
    c = (N - 1) / 2
    return np.exp(-0.5 * ((t - c) / (s * N)) ** 2)


def w_kaiser(N, bw):
    return np.kaiser(N, bw)


def w_cheb(N, at_db):
    w = spwin.chebwin(N, at_db, sym=True)
    return np.abs(w)  # chebwin can return tiny negative ringing; magnitude keeps it a valid amplitude window


def w_dpss(N, NW):
    NW = float(np.clip(NW, 1e-3, N / 2 - 1e-3))
    return spwin.dpss(N, NW, sym=True)


PARAM_FAMILIES = {
    # name: (builder, lower, upper) for the single shape parameter
    "gauss": (w_gauss, 0.03, 1.0),
    "kaiser": (w_kaiser, 0.0, 60.0),
    "cheb": (w_cheb, 10.0, 300.0),
    "dpss": (w_dpss, 0.25, None),  # upper set to N/2 - eps at call time
}

FIXED_FAMILIES = {"rect": w_rect, "sine": w_sine, "hann": w_hann, "hamming": w_hamming}


def tune_family(name, S: Setup, Etrain, n_coarse: int = 61):
    """Tune the shape parameter of a one-parameter family on the training grid.

    Coarse grid search, then bounded refinement around the best coarse point.
    Returns (param, Omega_train, f)."""
    build, lo, hi = PARAM_FAMILIES[name]
    if hi is None:
        hi = S.N / 2 - 0.01
    grid = np.linspace(lo, hi, n_coarse)

    def obj(p):
        try:
            f = build(S.N, p)
            return omega(logq_pure(f, Etrain, S))
        except Exception:
            return np.inf

    vals = np.array([obj(p) for p in grid])
    k = int(np.argmin(vals))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, n_coarse - 1)]
    res = optimize.minimize_scalar(obj, bounds=(a, b), method="bounded", options={"xatol": 1e-6})
    p = res.x if res.fun <= vals[k] else grid[k]
    return float(p), float(min(res.fun, vals[k])), build(S.N, p)


# ----------------------------------------------------------------------------
# Pure-window optimisation with the smooth range surrogate
# ----------------------------------------------------------------------------


def _pack(z, mode):
    if mode == "complex":
        return np.concatenate([z.real, z.imag])
    return np.asarray(z, dtype=float)


def _unpack(x, N, mode):
    if mode == "complex":
        return x[:N] + 1j * x[N:]
    return x.astype(float)


def _f_and_jac(x, N, mode):
    """Return f (complex, unnormalised) and the map from dL/dconj(f) (complex) to dL/dx (real)."""
    if mode == "complex":
        z = _unpack(x, N, mode)
        f = z
        # dL/dRe = 2 Re G, dL/dIm = 2 Im G where G = dL/dconj(f)
        return f, (lambda G: np.concatenate([2 * G.real, 2 * G.imag]))
    if mode == "real":
        f = x.astype(complex)
        return f, (lambda G: 2 * G.real)
    if mode == "nonneg":
        f = (x ** 2).astype(complex)  # f_t = x_t^2 >= 0
        return f, (lambda G: 2 * G.real * 2 * x)
    raise ValueError(mode)


def weight_matrix(S: Setup, Etrain, far_D=None):
    """(N, M) matrix of accepted-bin weights e^{-beta(E_j - E_i)} e^{gauge}; zero on rejected bins.
    far_D given: keep only accepted bins with E_j < E_i - far_D*h (the far-leakage part)."""
    Etrain = np.atleast_1d(np.asarray(Etrain, dtype=float))
    w = np.zeros((S.N, len(Etrain)))
    full = np.exp(-S.beta * (S.Ej[:, None] - Etrain[None, :]) + S.gauge)
    if far_D is not None:
        full = full * (S.Ej[:, None] < Etrain[None, :] - far_D * S.h)
    w[S.pbins, :] = full
    return w


def quad_and_grad(f, Etrain, S: Setup, wmat, coef):
    """For Q_i = sum_j wmat[j,i] |a_ij(f)|^2 / |f|^2 return (Q, G) with G_t = d(sum_i coef_i Q_i)/d conj(f_t)."""
    N = S.N
    t = np.arange(N)
    x = S.phi(Etrain)
    nf2 = float(np.vdot(f, f).real)
    ph = np.exp(2j * np.pi * t[:, None] * x[None, :])
    A = fft(f[:, None] * ph, axis=0) / np.sqrt(N)
    Q = np.sum(wmat * np.abs(A) ** 2, axis=0) / nf2
    Y = ifft(wmat * A, axis=0) * np.sqrt(N)
    G = np.sum(coef[None, :] * np.conj(ph) * Y, axis=1) / nf2 - np.sum(coef * Q) * f / nf2
    return Q, G


def logq_and_grad(f, Etrain, S: Setup, weights_on_logq):
    """Given unnormalised f, return (logq_i, G) where G_t = d(sum_i w_i log q_i)/d conj(f_t)."""
    wmat = weight_matrix(S, Etrain)
    q, _ = quad_and_grad(f, Etrain, S, wmat, np.zeros(len(Etrain)))
    lq = np.log(np.maximum(q, 1e-300))
    _, G = quad_and_grad(f, Etrain, S, wmat, weights_on_logq / np.maximum(q, 1e-300))
    return lq, G


def far_share(f, E, S: Setup, far_D=4.0):
    """Max over E of the share of q(E) contributed by accepted bins decoding more than far_D bins below E."""
    E = np.atleast_1d(np.asarray(E, dtype=float))
    f = normalize(f)
    K = kernel_pure(f, E, S)
    q = np.sum(weight_matrix(S, E) * K, axis=0)
    qf = np.sum(weight_matrix(S, E, far_D) * K, axis=0)
    return float(np.max(qf / np.maximum(q, 1e-300)))


def smooth_range(lq, tau):
    """Omega_tau = tau LSE(lq/tau) + tau LSE(-lq/tau); returns value and d/dlq."""
    a = lq / tau
    ma, mb = a.max(), (-a).max()
    ea, eb = np.exp(a - ma), np.exp(-a - mb)
    val = tau * (ma + np.log(ea.sum())) + tau * (mb + np.log(eb.sum()))
    grad = ea / ea.sum() - eb / eb.sum()
    return val, grad


def optimize_pure(S: Setup, Etrain, f0, mode="complex", taus=(0.1, 0.03, 0.01, 0.003, 0.001), maxiter=400,
                  far_D=None, far_delta=1e-3, far_mu=100.0):
    """Minimise the smoothed range of log q over pure windows.  Optional far-leakage penalty
    far_mu * sum_i max(0, share_i - far_delta)^2 with share_i = qfar_i/q_i.
    Returns (f, Omega_train_exact)."""
    N = S.N
    f0 = np.asarray(f0, dtype=complex)
    if mode == "complex":
        x = _pack(f0, "complex")
    elif mode == "real":
        x = f0.real.copy()
    else:
        x = np.sqrt(np.abs(f0.real))
    x = x / np.linalg.norm(x) if mode != "nonneg" else x / np.sqrt(np.linalg.norm(x ** 2))
    wq = weight_matrix(S, Etrain)
    wf = weight_matrix(S, Etrain, far_D) if far_D is not None else None
    M = len(Etrain)

    for tau in taus:
        def fun(xx):
            f, back = _f_and_jac(xx, N, mode)
            if np.linalg.norm(f) < 1e-14:
                return 1e6, np.zeros_like(xx)
            q, _ = quad_and_grad(f, Etrain, S, wq, np.zeros(M))
            q = np.maximum(q, 1e-300)
            lq = np.log(q)
            val, g = smooth_range(lq, tau)
            coef_q = g / q
            if wf is not None:
                qf, _ = quad_and_grad(f, Etrain, S, wf, np.zeros(M))
                s = qf / q
                viol = np.maximum(0.0, s - far_delta)
                val += far_mu * np.sum(viol ** 2)
                dpen_ds = 2 * far_mu * viol
                # ds/dconj f = (dqf - s dq)/q
                coef_q = coef_q - dpen_ds * s / q
                _, Gf = quad_and_grad(f, Etrain, S, wf, dpen_ds / q)
            else:
                Gf = 0.0
            _, Gq = quad_and_grad(f, Etrain, S, wq, coef_q)
            return val, back(Gq + Gf)

        res = optimize.minimize(fun, x, jac=True, method="L-BFGS-B",
                                options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-10})
        x = res.x
        f, _ = _f_and_jac(x, N, mode)
        s_ = np.linalg.norm(f)
        x = x / np.sqrt(s_) if mode == "nonneg" else x / s_
    f, _ = _f_and_jac(x, N, mode)
    f = normalize(f)
    return f, omega(logq_pure(f, Etrain, S))


def autocorrelation(f):
    f = normalize(f)
    N = len(f)
    r = np.array([np.sum(f[d:] * np.conj(f[:N - d])) for d in range(N)])
    return r  # r(d) for d = 0..N-1 ; r(-d) = conj(r(d))


# ----------------------------------------------------------------------------
# Exact Gibbs-state utilities for Experiments 4/5
# ----------------------------------------------------------------------------


def approx_gibbs_weights(evals, logq_fn, S: Setup):
    """Return ideal probabilities p_a and approximate p~_a  (normalised) for eigenvalues evals.

    p~_a proportional to exp(-beta E_a) q(E_a)."""
    evals = np.asarray(evals, dtype=float)
    lb = -S.beta * (evals - S.Emin)
    p = np.exp(lb - lb.max()); p /= p.sum()
    lq = logq_fn(evals)
    lt = lb + lq
    pt = np.exp(lt - lt.max()); pt /= pt.sum()
    return p, pt


def trace_distance_diag(p, pt):
    return 0.5 * float(np.abs(p - pt).sum())


def optimize_pure_truncated(S: Setup, E_low, E_all, f0, taus=(0.1, 0.03, 0.01, 0.003, 0.001), maxiter=300,
                            far_D=4.0, far_delta=1e-3, far_mu=1e4, cap_logQ=None, cap_mu=1e2):
    """Thermally truncated objective: smooth range of log q over E_low, far-leakage penalty over E_all, and an
    optional cap penalty  cap_mu * sum_{E in E_all \\ E_low} max(0, log q(E) - min_{E_low} log q - cap_logQ)^2.
    Complex windows only.  Returns (f, Omega on E_low)."""
    N = S.N
    x = _pack(np.asarray(f0, dtype=complex), "complex")
    x = x / np.linalg.norm(x)
    M = len(E_all)
    low = np.isin(E_all, E_low)
    high = ~low
    wq = weight_matrix(S, E_all)
    wf = weight_matrix(S, E_all, far_D)
    for tau in taus:
        def fun(xx):
            f, back = _f_and_jac(xx, N, "complex")
            q, _ = quad_and_grad(f, E_all, S, wq, np.zeros(M))
            q = np.maximum(q, 1e-300)
            lq = np.log(q)
            val, g_low = smooth_range(lq[low], tau)
            g = np.zeros(M); g[low] = g_low
            coef_q = g / q
            # far-leakage penalty on all energies
            qf, _ = quad_and_grad(f, E_all, S, wf, np.zeros(M))
            s = qf / q
            viol = np.maximum(0.0, s - far_delta)
            val += far_mu * np.sum(viol ** 2)
            dpen = 2 * far_mu * viol
            coef_q = coef_q - dpen * s / q
            _, Gf = quad_and_grad(f, E_all, S, wf, dpen / q)
            # cap on the high part relative to the low minimum (soft-min via the lowest low-grid value)
            if cap_logQ is not None and high.any():
                imin = np.argmin(np.where(low, lq, np.inf))
                exc = np.maximum(0.0, lq[high] - lq[imin] - cap_logQ)
                val += cap_mu * np.sum(exc ** 2)
                dc = np.zeros(M); dc[high] = 2 * cap_mu * exc; dc[imin] -= 2 * cap_mu * exc.sum()
                coef_q = coef_q + dc / q
            _, Gq = quad_and_grad(f, E_all, S, wq, coef_q)
            return val, back(Gq + Gf)
        res = optimize.minimize(fun, x, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-10})
        x = res.x / np.linalg.norm(res.x)
    f = normalize(_unpack(x, N, "complex"))
    return f, omega(logq_pure(f, E_low, S))
