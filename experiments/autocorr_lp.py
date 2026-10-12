"""Autocorrelation-domain (Fejér–Riesz) formulation of the thermal window problem.

Facts used (proved in Draft v0.2, Sec. 3.x):
  * K_rho(j|E) = p_rho(theta - theta_j)/N with p_rho(theta) = sum_{|d|<N} r_rho(d) e^{i d theta},
    r_rho(d) = sum_u rho_{u+d,u}  (diagonal sums), p_rho >= 0 on the circle.
  * Every nonnegative trigonometric polynomial of degree <= N-1 is |sum_t f_t e^{i t theta}|^2 for a
    pure f in C^N (Fejér–Riesz).  Hence pure and mixed windows achieve exactly the same q(E),
    and the thermal window problem is a *linear* problem in r subject to p >= 0.

Program (homogeneous in r, so no normalisation):
    minimise R   s.t.   1 <= q_i(r) <= R  (i = training energies),
                        p_r(theta_k) >= 0  (k = fine positivity grid),
                        [P2]  r(0) <= 1/alpha    (since q_min >= 1 and Tr rho = r(0))
with q_i(r) = Re sum_d r(d) bhat_d e^{i d theta_i} / b(E_i)  linear in (Re r, Im r).

After solving, p is checked for exact nonnegativity on a much finer grid; if its minimum is -eps < 0
the sequence is repaired by r(0) += eps (p -> p + eps >= 0) and q is re-evaluated exactly.
A pure window is recovered by spectral factorisation (roots of z^{N-1} p(z)).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
import taqpe as T


def bhat(S: T.Setup):
    """bhat_d = (1/N) sum_j b_j e^{-i d theta_j}, d = 0..N-1  (b_j = 0 on guard bins)."""
    N = S.N
    d = np.arange(N)
    th = 2 * np.pi * np.arange(N) / N
    return (S.b_full[None, :] * np.exp(-1j * d[:, None] * th[None, :])).sum(axis=1) / N


def q_linear_map(S: T.Setup, E):
    """Matrix Aq (M x (2N-1)) with q(E_i) = Aq @ x, x = [r0, Re r(1..N-1), Im r(1..N-1)]."""
    N = S.N
    E = np.atleast_1d(np.asarray(E, dtype=float))
    th = 2 * np.pi * S.phi(E)  # (M,)
    bh = bhat(S)  # (N,)
    d = np.arange(1, N)
    # W(theta) = r0 bh0 + sum_{d>=1} [ r(d) bh_d e^{i d th} + conj(r(d)) conj(bh_d) e^{-i d th} ]
    #          = r0 bh0 + 2 Re sum_{d>=1} r(d) bh_d e^{i d th}
    Z = bh[None, 1:] * np.exp(1j * th[:, None] * d[None, :])  # (M, N-1)
    A = np.concatenate([np.real(bh[0]) * np.ones((len(E), 1)), 2 * Z.real, -2 * Z.imag], axis=1)
    A /= np.exp(-S.beta * (E - S.Emin))[:, None]
    return A


def qfar_linear_map(S: T.Setup, E, D_bins: float):
    """Like q_linear_map but counting only accepted bins whose decoded energy lies more than D_bins bins
    *below* the true energy: the exponentially amplified far-leakage share of q."""
    N = S.N
    E = np.atleast_1d(np.asarray(E, dtype=float))
    th = 2 * np.pi * S.phi(E)
    thj = 2 * np.pi * np.arange(N) / N
    d = np.arange(1, N)
    rows = []
    for Ei, thi in zip(E, th):
        far = S.pbins[S.Ej < Ei - D_bins * S.h]
        bf = np.zeros(N); bf[far] = S.b_full[far]
        bh = (bf[None, :] * np.exp(-1j * np.arange(N)[:, None] * thj[None, :])).sum(axis=1) / N
        Z = bh[1:] * np.exp(1j * thi * d)
        rows.append(np.concatenate([[np.real(bh[0])], 2 * Z.real, -2 * Z.imag]) / np.exp(-S.beta * (Ei - S.Emin)))
    return np.array(rows)


def p_linear_map(N, thetas):
    """Matrix Ap (K x (2N-1)) with p(theta_k) = Ap @ x."""
    d = np.arange(1, N)
    Zp = np.exp(1j * thetas[:, None] * d[None, :])
    return np.concatenate([np.ones((len(thetas), 1)), 2 * Zp.real, -2 * Zp.imag], axis=1)


def x_to_r(x, N):
    return np.concatenate([[x[0] + 0j], x[1:N] + 1j * x[N:]])


def r_to_x(r):
    return np.concatenate([[r[0].real], r[1:].real, r[1:].imag])


def p_eval(r, thetas):
    N = len(r)
    d = np.arange(1, N)
    return r[0].real + 2 * np.real(np.exp(1j * thetas[:, None] * d[None, :]) @ r[1:])


def p_min_exact(r, n_grid=None):
    """Global minimum of p on the circle: fine grid + local refinement."""
    from scipy.optimize import minimize_scalar
    N = len(r)
    n_grid = n_grid or max(64 * N, 4096)
    th = np.linspace(0, 2 * np.pi, n_grid, endpoint=False)
    v = p_eval(r, th)
    k = int(np.argmin(v)); dth = th[1] - th[0]
    res = minimize_scalar(lambda t: float(p_eval(r, np.array([t]))[0]), bounds=(th[k] - dth, th[k] + dth),
                          method="bounded", options={"xatol": 1e-13})
    return min(float(res.fun), float(v[k]))


def spectral_factor(r, prefer="late"):
    """Pure f with autocorrelation r (|sum_t f_t z^t|^2 = p(z) on |z|=1).

    prefer='late'  : roots inside the unit disc  -> amplitude concentrated at late times
    prefer='early' : conjugate-reversed sequence  -> amplitude concentrated at early times
    Both give identical kernels/q."""
    N = len(r)
    coeffs = np.concatenate([np.conj(r[::-1][:-1]), r])  # powers z^{-(N-1)} .. z^{N-1} of p, times z^{N-1}
    roots = np.roots(coeffs[::-1])
    idx = np.argsort(np.abs(roots))
    inside = roots[idx[:N - 1]]  # the N-1 smallest-modulus roots (one of each reciprocal pair)
    f = np.poly(inside)[::-1]
    f = T.normalize(f)
    if prefer == "early":
        f = np.conj(f[::-1])
    return f


def p_argmin_exact(r, n_grid=None):
    m, t = p_negative_minima(r, n_grid, tol=np.inf)
    k = int(np.argmin(m))
    return float(m[k]), float(t[k])


def p_negative_minima(r, n_grid=None, tol=0.0):
    """All local minima of p on the circle with value < -tol (refined); returns (values, thetas).
    If none is below -tol the global minimum is returned (so the result is never empty)."""
    from scipy.optimize import minimize_scalar
    N = len(r)
    n_grid = n_grid or max(128 * N, 8192)
    th = np.linspace(0, 2 * np.pi, n_grid, endpoint=False)
    v = p_eval(r, th)
    dth = th[1] - th[0]
    loc = np.where((v <= np.roll(v, 1)) & (v <= np.roll(v, -1)))[0]
    vals, ths = [], []
    for k in loc:
        res = minimize_scalar(lambda t: float(p_eval(r, np.array([t]))[0]), bounds=(th[k] - dth, th[k] + dth),
                              method="bounded", options={"xatol": 1e-13})
        val, tt = (float(res.fun), float(res.x)) if res.fun < v[k] else (float(v[k]), float(th[k]))
        vals.append(val); ths.append(tt % (2 * np.pi))
    vals, ths = np.array(vals), np.array(ths)
    neg = vals < -tol
    if neg.any():
        return vals[neg], ths[neg]
    k = int(np.argmin(vals))
    return vals[k:k + 1], ths[k:k + 1]


def solve_lp(S: T.Setup, Etrain, alpha=0.0, pos_mult=64, method="highs-ds", prune=1e-13, max_cuts=40, pos_tol=1e-10,
             far_D=None, far_delta=1e-3):
    """Solve the autocorrelation LP with cutting-plane refinement of the positivity constraint.

    Returns dict with r (trace-one convention), R, Omega, duals, diagnostics."""
    N = S.N
    Aq = q_linear_map(S, Etrain)
    # prune coefficients far below the row maximum: they are below any solver tolerance but wreck scaling
    Aqp = Aq.copy()
    Aqp[np.abs(Aqp) < prune * np.abs(Aqp).max(axis=1, keepdims=True)] = 0.0
    thetas = np.linspace(0, 2 * np.pi, pos_mult * N, endpoint=False)
    nvar = 2 * N - 1
    c = np.zeros(nvar + 1); c[-1] = 1.0
    bounds = [(0, None)] + [(None, None)] * (nvar - 1) + [(1.0, None)]
    G1 = np.hstack([-Aqp, np.zeros((Aq.shape[0], 1))]); h1 = -np.ones(Aq.shape[0])          # q >= 1
    G2 = np.hstack([Aqp, -np.ones((Aq.shape[0], 1))]); h2 = np.zeros(Aq.shape[0])           # q <= R
    Gq, hq = np.vstack([G1, G2]), np.concatenate([h1, h2])
    if alpha > 0:
        G4 = np.zeros((1, nvar + 1)); G4[0, 0] = 1.0
        Gq, hq = np.vstack([Gq, G4]), np.concatenate([hq, [1.0 / alpha]])
    if far_D is not None:  # far-leakage share of q must stay below far_delta (q is normalised to q_min >= 1)
        Af = qfar_linear_map(S, Etrain, far_D)
        Af[np.abs(Af) < prune * np.maximum(np.abs(Af).max(axis=1, keepdims=True), 1e-300)] = 0.0
        G5 = np.hstack([Af, np.zeros((Af.shape[0], 1))]); h5 = far_delta * np.ones(Af.shape[0])
        Gq, hq = np.vstack([Gq, G5]), np.concatenate([hq, h5])
    out = {"success": False}
    n_cuts = 0
    pmin = None
    for it in range(max_cuts + 1):
        Ap = p_linear_map(N, thetas)
        G3 = np.hstack([-Ap, np.zeros((Ap.shape[0], 1))]); h3 = np.zeros(Ap.shape[0])
        res = linprog(c, A_ub=np.vstack([Gq, G3]), b_ub=np.concatenate([hq, h3]), bounds=bounds, method=method)
        out.update({"status": res.status, "message": res.message, "success": res.success})
        if not res.success:
            return out
        x = res.x[:nvar]
        r = x_to_r(x, N)
        vals, ths = p_negative_minima(r, tol=pos_tol * max(1.0, r[0].real))
        pmin = float(vals.min())
        if pmin >= -pos_tol * max(1.0, r[0].real):
            break
        thetas = np.concatenate([thetas, ths])  # cutting planes at every exact violation
        n_cuts += len(ths)
    repaired = 0.0
    if pmin < 0:  # residual (tiny) repair
        repaired = -pmin * (1 + 1e-9) + 1e-16
        r = r.copy(); r[0] += repaired
    rho_trace = r[0].real
    r_norm = r / rho_trace
    q_train = Aq @ r_to_x(r_norm)  # exact (unpruned) linear map
    duals = getattr(res, "ineqlin", None)
    nq = Aq.shape[0]
    dual_lb = None
    if duals is not None:
        lam = -np.asarray(duals.marginals)[:nq]  # multipliers of q >= 1 (linprog marginals are <= 0)
        dual_lb = float(np.clip(lam, 0, None).sum())
    out.update({"r": r_norm, "R_lp": float(res.x[-1]), "Omega_lp": float(np.log(res.x[-1])),
                "Omega_train": T.omega(np.log(np.maximum(q_train, 1e-300))), "qmin_train": float(q_train.min()),
                "p_min_final": pmin, "repair": repaired, "n_pos": len(thetas), "n_cuts": n_cuts,
                "dual_lb_R": dual_lb})
    return out


def pure_from_r(r, S: T.Setup, Eval=None, prefer="late"):
    """Spectral factor and its exactly evaluated log q on Eval (default validation grid)."""
    f = spectral_factor(r, prefer)
    Eval = S.val_grid(128) if Eval is None else Eval
    lq = T.logq_pure(f, Eval, S)
    return f, lq


if __name__ == "__main__":
    import time
    for (N, B, g) in [(8, 1, 0.05), (16, 2, 0.1), (32, 4, 0.1), (32, 16, 0.1), (64, 32, 0.1), (128, 64, 0.1)]:
        S = T.Setup(N, B, g)
        E = S.train_grid(8)
        t0 = time.time()
        out = solve_lp(S, E)
        dt = time.time() - t0
        if not out["success"]:
            print(N, B, g, "LP failed:", out["message"]); continue
        f, lq = pure_from_r(out["r"], S)
        om_val, _, _, qmin = T.refined_omega(lambda EE: T.logq_pure(f, EE, S), S, 128)
        rf = T.autocorrelation(f)
        print(f"N={N:3d} B={B:4.1f} g={g} eta={S.eta:.3f} | LP {dt:5.1f}s Omega_lp={out['Omega_lp']:.3e} train={out['Omega_train']:.3e} "
              f"| pure factor: Omega_val={om_val:.3e} qmin={qmin:.4f} | r-match {np.abs(rf-out['r']).max():.1e} pmin {out['p_min_before_repair']:.1e}")
