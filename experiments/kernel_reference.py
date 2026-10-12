"""Reference implementation for the frozen task-aware QPE/Gibbs model.

This is deliberately small and transparent. It is for unit tests and baseline
experiments, not yet optimized for speed.
"""
from __future__ import annotations
import numpy as np


def phase_map(E, g=0.1, Emin=0.0, Emax=1.0):
    E = np.asarray(E, dtype=float)
    return g + (1.0 - 2.0 * g) * (E - Emin) / (Emax - Emin)


def physical_bins(N, g=0.1):
    j = np.arange(N)
    mask = (j / N >= g) & (j / N <= 1.0 - g)
    return j[mask]


def decode_bins(N, g=0.1, Emin=0.0, Emax=1.0):
    j = physical_bins(N, g)
    Ej = Emin + (Emax - Emin) * (j / N - g) / (1.0 - 2.0 * g)
    return j, Ej


def normalize_window(f):
    f = np.asarray(f, dtype=complex)
    nrm = np.linalg.norm(f)
    if nrm == 0:
        raise ValueError("zero window")
    return f / nrm


def qpe_kernel_pure(f, E, g=0.1, Emin=0.0, Emax=1.0):
    f = normalize_window(f)
    N = len(f)
    E = np.atleast_1d(E).astype(float)
    t = np.arange(N)
    j = np.arange(N)
    phi = phase_map(E, g, Emin, Emax)
    # shape: energies x bins x time
    phase = 2j * np.pi * (phi[:, None, None] - j[None, :, None] / N) * t[None, None, :]
    amp = np.sum(f[None, None, :] * np.exp(phase), axis=-1) / np.sqrt(N)
    K = np.abs(amp) ** 2
    return K


def thermal_q_pure(f, E, beta, g=0.1, Emin=0.0, Emax=1.0):
    E = np.atleast_1d(E).astype(float)
    N = len(f)
    K = qpe_kernel_pure(f, E, g, Emin, Emax)
    pbin, Ej = decode_bins(N, g, Emin, Emax)
    weights = np.exp(-beta * (Ej - Emin))
    W = K[:, pbin] @ weights
    ideal = np.exp(-beta * (E - Emin))
    return W / ideal, W, K[:, pbin].sum(axis=1)


def omega_from_q(q):
    q = np.asarray(q, dtype=float)
    if np.any(q <= 0):
        return np.inf
    lq = np.log(q)
    return float(np.max(lq) - np.min(lq))


def trace_bound_from_omega(omega):
    return float(np.tanh(omega / 4.0))


def windows(N):
    """Simple baselines available without extra packages."""
    t = np.arange(N)
    out = {}
    out["rect"] = np.ones(N)
    out["sine"] = np.sin(np.pi * (t + 1) / (N + 1))
    out["hann"] = np.hanning(N)
    out["hamming"] = np.hamming(N)
    out["kaiser_6"] = np.kaiser(N, 6.0)
    out["kaiser_10"] = np.kaiser(N, 10.0)
    # centered Gaussian amplitude window
    c = (N - 1) / 2
    out["gauss_.2N"] = np.exp(-0.5 * ((t - c) / (0.2 * N)) ** 2)
    return {k: normalize_window(v) for k, v in out.items()}


if __name__ == "__main__":
    N, beta, g = 32, 8.0, 0.1
    E = np.linspace(0, 1, 4097)
    for name, f in windows(N).items():
        q, W, s = thermal_q_pure(f, E, beta, g)
        om = omega_from_q(q)
        print(f"{name:12s} Omega={om:.6g} trace_bound={trace_bound_from_omega(om):.6g} qmin={q.min():.6g} guard_survival_min={s.min():.6g}")
