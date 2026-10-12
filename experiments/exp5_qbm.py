"""Experiment 5 (deterministic) -- teacher/student QBM training with windowed-QPE Gibbs gradients.

Fully visible QBM  H_theta = sum_l theta_l A_l,  rho_theta = e^{-beta H}/Z,  loss = S(eta || rho_theta),
gradient_l = beta (<A_l>_eta - <A_l>_rho_theta).  The quantum primitive replaces <A_l>_rho_theta by <A_l>_rho~_theta.
Expected (infinite-shot) gradients isolate the systematic QPE bias.  The spectral enclosure is the fixed
parameter-box bound  |E| <= sum_l |theta_l|_max, kept fixed during training.

Resource axis: per iteration S_acc accepted Gibbs samples are required; attempts = S_acc / p_acc(theta);
each attempt costs total simulated evolution time tau N(N-1)/2 with tau = 2 pi (1-2g)/Delta E.
"""
from __future__ import annotations
import os, itertools, time
import numpy as np
import pandas as pd
import taqpe as T
from exp12_windows import make_setup

import sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
B = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
g = 0.1
S_ACC = 1000


def load_windows(model, m, names):
    key = f"N{N}_B{B}_g{g}_{model}{m if model=='B' else ''}"
    return {w: np.load(f"results/windows/{key}__{w}.npy") for w in names if os.path.exists(f"results/windows/{key}__{w}.npy")}


def ising_generators(n):
    conf = np.array(list(itertools.product([1, -1], repeat=n)))
    gens = [conf[:, i].astype(float) for i in range(n)] + [conf[:, i] * conf[:, (i + 1) % n] for i in range(n)]
    return np.array(gens)  # (m, 2^n) diagonal generators


def tfim_generators(n):
    I = np.eye(2); Z = np.diag([1.0, -1.0]); X = np.array([[0, 1.0], [1.0, 0]])
    def op(P, i):
        mats = [I] * n; mats[i] = P
        out = mats[0]
        for m_ in mats[1:]:
            out = np.kron(out, m_)
        return out
    return np.array([op(Z, i) for i in range(n)] + [op(Z, i) @ op(Z, (i + 1) % n) for i in range(n)] + [op(X, i) for i in range(n)])


def gibbs_diag(theta, gens, beta):
    E = theta @ gens
    lp = -beta * E; lp -= lp.max()
    p = np.exp(lp); p /= p.sum()
    return E, p


def train(kind, theta_star, gens, beta, window, S_base, iters=150, lr=1.0, box=1.0):
    m = len(theta_star)
    if kind == "ising":
        E_t, p_t = gibbs_diag(theta_star, gens, beta)
        target_obs = gens @ p_t
    else:
        Ht = np.einsum("l,lij->ij", theta_star, gens)
        ev, U = np.linalg.eigh(Ht)
        pt = np.exp(-beta * (ev - ev.min())); pt /= pt.sum()
        rho_t = (U * pt) @ U.conj().T
        target_obs = np.real(np.einsum("lij,ji->l", gens, rho_t))
    theta = np.zeros(m)
    hist = []
    cum_time = 0.0
    tau = 2 * np.pi * (1 - 2 * g) / S_base.dE
    t_attempt = tau * N * (N - 1) / 2
    for it in range(iters):
        if kind == "ising":
            E, p = gibbs_diag(theta, gens, beta)
            gdiag = gens
            loss = float(np.sum(p_t * (np.log(p_t) - np.log(p))))
        else:
            H = np.einsum("l,lij->ij", theta, gens)
            E, U = np.linalg.eigh(H)
            p = np.exp(-beta * (E - E.min())); p /= p.sum()
            gdiag = np.real(np.einsum("lij,ia,ja->la", gens, U.conj(), U))
            rho = (U * p) @ U.conj().T
            # quantum relative entropy S(rho_t || rho)
            w_t, V_t = np.linalg.eigh(rho_t)
            logrho = U @ np.diag(np.log(np.maximum(p, 1e-300))) @ U.conj().T
            loss = float(np.real(np.trace(rho_t @ (V_t @ np.diag(np.log(np.maximum(w_t, 1e-300))) @ V_t.conj().T - logrho))))
        model_obs_exact = gdiag @ p
        if window is None:
            model_obs = model_obs_exact
            p_acc = 1.0
        else:
            _, pt_approx = T.approx_gibbs_weights(E, lambda EE: T.logq_pure(window, EE, S_base), S_base)
            model_obs = gdiag @ pt_approx
            lq = T.logq_pure(window, E, S_base)
            p_acc = float(np.mean(np.exp(-S_base.beta * (E - S_base.Emin) + lq)))
        grad = beta * (target_obs - model_obs)
        grad_exact = beta * (target_obs - model_obs_exact)
        hist.append({"iter": it, "loss": loss, "grad_bias_max": float(np.abs(grad - grad_exact).max()),
                     "obs_err_max": float(np.abs(model_obs_exact - target_obs).max()),
                     "cum_evolution_time": cum_time, "p_acc": p_acc})
        cum_time += S_ACC / p_acc * t_attempt
        theta = np.clip(theta - lr * grad, -box, box)
    return hist


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    rows = pd.read_csv("results/exp5_qbm.csv").to_dict("records") if os.path.exists("results/exp5_qbm.csv") else []
    rows = [r for r in rows if not (r["N"] == N and r["B"] == B)]
    for kind, n in [("ising", 6), ("tfim", 4)]:
        gens = ising_generators(n) if kind == "ising" else tfim_generators(n)
        m = len(gens)
        box = 1.0
        Emax_abs = m * box  # |E| <= sum_l |theta_l| ||A_l|| <= m
        Emin, Emax = -Emax_abs, Emax_abs
        beta = B / (Emax - Emin)
        for seed in range(10):
            theta_star = rng.uniform(-0.8, 0.8, m)
            for model, mext in [("B", 3), ("A", 0)]:
                Sb = make_setup(N, B, g, model, mext)
                Sb = T.Setup(N, beta, g, Emin, Emax, jlo=None if model == "A" else Sb.jlo, jhi=None if model == "A" else Sb.jhi)
                W = load_windows(model, mext, ["rect", "kaiser_tuned", "kaiser_ramp", "lp_farconstrained", "pure_opt_complex"])
                runs = {"exact": None, **W} if model == "B" else W
                for wname, f in runs.items():
                    hist = train(kind, theta_star, gens, beta, f, Sb)
                    for h in hist:
                        rows.append(dict(h, kind=kind, n=n, seed=seed, model=model, window=wname, B=B, N=N, g=g))
            pd.DataFrame(rows).to_csv("results/exp5_qbm.csv", index=False)
            d = pd.DataFrame(rows); d = d[(d.kind == kind) & (d.seed == seed) & (d.N == N) & (d.B == B) & (d["iter"] == d["iter"].max())]
            print(f"{kind} seed {seed}: " + " | ".join(f"{r.model}/{r.window}: loss={r.loss:.2e} bias={r.grad_bias_max:.1e}" for r in d.itertuples()), flush=True)
    print("done")
