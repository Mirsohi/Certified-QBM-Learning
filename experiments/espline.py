"""Exponential-B-spline (E-spline) candidate kernels for the thermal window problem.

E-spline with parameter vector alpha = (a_1..a_n): beta_alpha = beta_{a_1} * ... * beta_{a_n},  beta_a(w) = e^{a w} 1_{[0,1)}(w).
It is positive, supported on [0,n), and reproduces every exponential e^{a_i w} on the integer lattice:
   sum_k beta_alpha(w - k) e^{a_i k} = C_i e^{a_i w}.
With alpha containing both 0 and -eta, the lattice sums of beta and of e^{-eta w} beta are both constant, so in the
interior model a kernel kappa(w) = beta_alpha(w) has exactly constant q.  A window whose kernel is the band-limited
(degree N-1) projection of beta_alpha is the analytic candidate for the finite-N optimum.
"""
from __future__ import annotations
import numpy as np
import taqpe as T
import autocorr_lp as L


def espline(alpha, w, n_quad=4096):
    """Evaluate the E-spline with parameters alpha at points w (numerically, via FFT convolution on a fine grid)."""
    alpha = list(alpha)
    n = len(alpha)
    L_ = n + 1.0
    M = n_quad
    dx = L_ / M
    x = np.arange(M) * dx
    fx = np.ones(M) / dx  # delta approximation start
    for a in alpha:
        box = np.where(x < 1.0, np.exp(a * x), 0.0)
        F = np.fft.rfft(fx) * np.fft.rfft(box) * dx
        fx = np.fft.irfft(F, n=M)
    fx = np.maximum(fx, 0.0)
    return np.interp(w, x, fx, left=0.0, right=0.0)


def kernel_to_window(kappa_fn, S: T.Setup, shift=0.0):
    """Band-limit a kernel kappa(w) (w in bins) to degree N-1 and return (r, f, min p).

    p(theta) = sum_{|d|<N} r(d) e^{i d theta} with kappa(w) ~ p(2 pi w / N)/N:  r(d) = (1/N) sum_w kappa(w) e^{-2 pi i d w/N}
    evaluated by quadrature over one period w in [-N/2, N/2)."""
    N = S.N
    w = np.linspace(-N / 2, N / 2, 64 * N, endpoint=False)
    k = kappa_fn(w - shift)
    k = k / (np.sum(k) * (w[1] - w[0]))  # unit integral => r(0)=1
    d = np.arange(N)
    r = (k[None, :] * np.exp(-2j * np.pi * d[:, None] * w[None, :] / N)).sum(axis=1) * (w[1] - w[0])
    r = r / r[0].real
    pmin = L.p_min_exact(r)
    if pmin < 0:  # band-limiting can create small negative lobes; shift to positivity (uniform floor)
        r = r.copy(); r[0] += -pmin * (1 + 1e-9)
        r = r / r[0].real
    f = L.spectral_factor(r)
    return r, f, pmin


def sign_convention(S):
    """Our kernel offset w = j - N phi(E) (bins above the true energy are w>0).  In the interior model
    q proportional to sum_j kappa(j - x) e^{-eta (j - x)}: the amplified side is w<0.  A one-sided kernel on w>=0 with
    kappa(w) = beta_{(0..,-eta..)}(w) is the E-spline candidate."""
    return None


if __name__ == "__main__":
    import sys, itertools
    from exp12_windows import make_setup, evaluate
    N, B = (int(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (32, 8.0)
    S = make_setup(N, B, 0.1, "B", 3)
    Etrain = S.train_grid(8)
    eta = S.eta
    print(f"N={N} B={B} eta={eta:.4f}")
    # reference: LP optimum and Kaiser from the stored windows
    import os
    key = f"N{N}_B{B}_g0.1_B3"
    for nm in ["kaiser_tuned", "lp_farconstrained", "pure_opt_complex"]:
        p = f"results/windows/{key}__{nm}.npy"
        if os.path.exists(p):
            ev = evaluate(np.load(p), S, Etrain)
            print(f"  stored {nm:20s} Omega_val={ev['Omega_val']:.3e} qmin={ev['qmin_val']:.3f} far={ev['far_share']:.1e}")
    # E-spline candidates: orders 3..8 with k zeros and (n-k) copies of -eta; also plain B-splines (all zeros) and shifts
    best = None
    rows = []
    for n in range(3, 9):
        for k0 in range(1, n):
            alpha = [0.0] * k0 + [-eta] * (n - k0)
            for shift in [0.0]:
                r, f, pmin = kernel_to_window(lambda w: espline(alpha, w), S, shift)
                ev = evaluate(f, S, Etrain)
                rows.append((n, k0, ev["Omega_val"], ev["qmin_val"], ev["far_share"], pmin))
                if best is None or ev["Omega_val"] < best[0]:
                    best = (ev["Omega_val"], n, k0, f, r)
                print(f"  E-spline n={n} zeros={k0} (-eta x{n-k0}): Omega_val={ev['Omega_val']:.3e} qmin={ev['qmin_val']:.3f} far={ev['far_share']:.1e} pmin_bandlimited={pmin:.1e}")
    # plain B-splines for comparison (no exponential reproduction)
    for n in range(3, 7):
        r, f, pmin = kernel_to_window(lambda w: espline([0.0] * n, w), S)
        ev = evaluate(f, S, Etrain)
        print(f"  B-spline n={n}: Omega_val={ev['Omega_val']:.3e} qmin={ev['qmin_val']:.3f} far={ev['far_share']:.1e}")
    np.save(f"results/windows/{key}__espline_best.npy", best[3])
    # polish the best E-spline in the f-domain (constraint-aware) to see how close to the LP optimum it is
    fpol, om = T.optimize_pure(S, Etrain, best[3], "complex", taus=(0.01, 0.003, 0.001, 0.0003), maxiter=300, far_D=4.0, far_delta=1e-3, far_mu=1e4)
    ev = evaluate(fpol, S, Etrain)
    print(f"  best E-spline (n={best[1]}, zeros={best[2]}) Omega_val={best[0]:.3e}; after f-domain polish: {ev['Omega_val']:.3e} qmin={ev['qmin_val']:.3f}")
    # kernel shape comparison at E=0.5
    x0 = S.phi(0.5) * N
    for nm, f in [("E-spline", best[3]), ("LP", np.load(f"results/windows/{key}__lp_farconstrained.npy") if os.path.exists(f"results/windows/{key}__lp_farconstrained.npy") else np.load(f"results/windows/{key}__pure_opt_complex.npy"))]:
        K = T.kernel_pure(f, np.array([0.5]), S)[:, 0]
        j = np.arange(N)
        sel = (j - x0 >= -3) & (j - x0 <= 7)
        print(f"  kernel {nm:9s} offsets {np.round(j[sel]-x0,1)}: {np.round(K[sel],4)}")
