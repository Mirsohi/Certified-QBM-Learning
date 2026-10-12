"""audit_exp5.py -- AUDIT item 4(d) and 2(e,f): re-run a few Exp-5 trajectories deterministically, recompute
Omega_spec on the student's spectrum at every iterate and check  grad_bias_max <= 2 beta max_l ||A_l|| tanh(Omega_spec/4);
check the gradient formula, the step size at B=32 (why the exact-gradient run does not converge), and
refined_omega against a 512N grid on stored windows.  Light compute (~1-2 min).  Run from experiments/.
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
import taqpe as T
from exp12_windows import make_setup

sys.argv = ["exp5_qbm.py", "32", "8"]
import exp5_qbm as Q5  # noqa: E402

OUT = []


def rep(name, ok, detail):
    OUT.append((name, ok, detail)); print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def train_audit(kind, theta_star, gens, beta, window, S_base, iters=150, lr=1.0, box=1.0):
    """Copy of exp5_qbm.train with Omega_spec, exact trace distance and the corollary bound recorded."""
    m = len(theta_star)
    if kind == "ising":
        E_t, p_t = Q5.gibbs_diag(theta_star, gens, beta); target_obs = gens @ p_t
    else:
        Ht = np.einsum("l,lij->ij", theta_star, gens); ev, U = np.linalg.eigh(Ht)
        pt = np.exp(-beta * (ev - ev.min())); pt /= pt.sum(); rho_t = (U * pt) @ U.conj().T
        target_obs = np.real(np.einsum("lij,ji->l", gens, rho_t))
    theta = np.zeros(m); hist = []
    for it in range(iters):
        if kind == "ising":
            E, p = Q5.gibbs_diag(theta, gens, beta); gdiag = gens
            loss = float(np.sum(p_t * (np.log(p_t) - np.log(p))))
        else:
            H = np.einsum("l,lij->ij", theta, gens); E, U = np.linalg.eigh(H)
            p = np.exp(-beta * (E - E.min())); p /= p.sum()
            gdiag = np.real(np.einsum("lij,ia,ja->la", gens, U.conj(), U))
            rho = (U * p) @ U.conj().T; w_t, V_t = np.linalg.eigh(rho_t)
            logrho = U @ np.diag(np.log(np.maximum(p, 1e-300))) @ U.conj().T
            loss = float(np.real(np.trace(rho_t @ (V_t @ np.diag(np.log(np.maximum(w_t, 1e-300))) @ V_t.conj().T - logrho))))
        model_obs_exact = gdiag @ p
        if window is None:
            model_obs = model_obs_exact; om = 0.0; D = 0.0
        else:
            lq = T.logq_pure(window, E, S_base)
            _, pt_approx = T.approx_gibbs_weights(E, lambda EE: T.logq_pure(window, EE, S_base), S_base)
            model_obs = gdiag @ pt_approx; om = T.omega(lq); D = T.trace_distance_diag(p, pt_approx)
        grad = beta * (target_obs - model_obs); grad_exact = beta * (target_obs - model_obs_exact)
        Amax = max(np.abs(gdiag).max(), 1.0)  # ||A_l||_inf = 1 for Pauli strings; gdiag entries are <= 1
        hist.append({"iter": it, "loss": loss, "grad_bias_max": float(np.abs(grad - grad_exact).max()), "Omega_spec": om,
                     "D_tr": D, "bound": 2 * beta * 1.0 * np.tanh(om / 4), "bound_D": 2 * beta * D, "Amax": Amax})
        theta = np.clip(theta - lr * grad, -box, box)
    return pd.DataFrame(hist)


csv = pd.read_csv("results/exp5_qbm.csv")
rng = np.random.default_rng(5)
worst_ratio = 0.0; worst_repro = 0.0; rows = []
for kind, n in [("ising", 6), ("tfim", 4)]:
    gens = Q5.ising_generators(n) if kind == "ising" else Q5.tfim_generators(n)
    m = len(gens); Emin, Emax = -m, m
    thetas = [rng.uniform(-0.8, 0.8, m) for _ in range(10)]  # same draw order as exp5_qbm (kind-major, seed-minor)
    for B in (8.0, 32.0):
        beta = B / (Emax - Emin)
        for seed in (0, 3):
            theta_star = thetas[seed]
            Sb = make_setup(32, B, 0.1, "B", 3)
            Sb = T.Setup(32, beta, 0.1, Emin, Emax, jlo=Sb.jlo, jhi=Sb.jhi)
            key = f"N32_B{B}_g0.1_B3"
            for w in ["kaiser_tuned", "kaiser_ramp", "pure_opt_complex", "lp_farconstrained", "rect"]:
                try:
                    f = np.load(f"results/windows/{key}__{w}.npy")
                except FileNotFoundError:
                    continue
                h = train_audit(kind, theta_star, gens, beta, f, Sb)
                ref = csv[(csv.kind == kind) & (csv.B == B) & (csv.N == 32) & (csv.seed == seed) & (csv.model == "B") & (csv.window == w)].sort_values("iter")
                if len(ref) == 150:
                    worst_repro = max(worst_repro, float(np.abs(ref.loss.values - h.loss.values).max()), float(np.abs(ref.grad_bias_max.values - h.grad_bias_max.values).max()))
                ratio = (h.grad_bias_max / np.maximum(h.bound, 1e-300)).max()
                ratioD = (h.grad_bias_max / np.maximum(h.bound_D, 1e-300)).max()
                worst_ratio = max(worst_ratio, float(ratio))
                rows.append(dict(kind=kind, B=B, seed=seed, window=w, max_bias=h.grad_bias_max.max(), max_Omega_spec=h.Omega_spec.max(),
                                 max_bound=h.bound.max(), worst_bias_over_bound=ratio, worst_bias_over_2betaD=ratioD, final_loss=h.loss.iloc[-1]))
R = pd.DataFrame(rows)
print(R.to_string(float_format=lambda v: f"{v:.3g}"))
rep("4d_exp5_trajectories_reproduced", worst_repro < 1e-9, f"max abs dev of loss/grad_bias vs CSV {worst_repro:.1e}")
rep("4d_grad_bias<=2beta||A||tanh(Omega_spec/4)_at_every_iterate", worst_ratio <= 1.0 + 1e-9, f"worst bias/bound ratio {worst_ratio:.4f}")
rep("4d_grad_bias<=2beta||A||D_tr (tighter, exact)", bool((R.worst_bias_over_2betaD <= 1 + 1e-9).all()), f"worst ratio {R.worst_bias_over_2betaD.max():.4f}")

# step-size diagnosis at B=32: Hessian of S(eta||rho_theta) w.r.t. theta is beta^2 Cov_rho(A) (classical case); GD with lr needs lr*lambda_max < 2
print("\nStep-size diagnosis (classical teacher, seed 0): lr=1, Lipschitz constant L = beta^2 lambda_max(Cov(A)) at theta=0 and at theta*")
gens = Q5.ising_generators(6)
rng = np.random.default_rng(5); theta_star = rng.uniform(-0.8, 0.8, 12)
for B in (8.0, 16.0, 32.0):
    beta = B / 24
    for lab, th in [("theta=0", np.zeros(12)), ("theta*", theta_star)]:
        E, p = Q5.gibbs_diag(th, gens, beta)
        mu = gens @ p; C = (gens * p) @ gens.T - np.outer(mu, mu)
        lam = np.linalg.eigvalsh(beta ** 2 * C).max()
        print(f"   B={B:g} beta={beta:.3f} {lab:8s}: lr*L = {lam:.3f} {'(> 2: plain GD with lr=1 is unstable)' if lam > 2 else '(< 2: stable)'}")
ex = csv[(csv.kind == "ising") & (csv.model == "B") & (csv.window == "exact") & (csv.B == 32.0)]
print(f"   exact-gradient final loss at B=32 (median over seeds): {ex[ex['iter']==149].loss.median():.3f}; at B=8: {csv[(csv.kind=='ising')&(csv.model=='B')&(csv.window=='exact')&(csv.B==8.0)&(csv['iter']==149)].loss.median():.2e}")
rep("exp5_B32_exact_gradient_converges", ex[ex["iter"] == 149].loss.median() < 1e-6, "B=32 exact-gradient runs end at loss O(1): step size lr=1 exceeds 2/L; every B=32 Exp-5 row is a non-converged run")

# ---------------------------------------------------------------- 2(f) refined_omega vs 512N grid on stored windows
print("\n2(f) refined_omega (128N + local refinement) vs plain 512N and 1024N grids")
worst = 0.0
for key, N, B, g, model, m in [("N32_B8.0_g0.1_B3", 32, 8.0, 0.1, "B", 3), ("N16_B8.0_g0.1_B3", 16, 8.0, 0.1, "B", 3), ("N32_B16.0_g0.1_B3", 32, 16.0, 0.1, "B", 3), ("N32_B8.0_g0.1_A", 32, 8.0, 0.1, "A", 0)]:
    S = make_setup(N, B, g, model, m)
    for w in ["kaiser_tuned", "cheb_tuned", "kaiser_ramp", "pure_opt_complex", "lp_farconstrained", "rect"]:
        try:
            f = np.load(f"results/windows/{key}__{w}.npy")
        except FileNotFoundError:
            continue
        fn = lambda E: T.logq_pure(f, E, S)
        om_ref, _, _, _ = T.refined_omega(fn, S, 128)
        om512 = T.omega(fn(S.val_grid(512))); om1024 = T.omega(fn(S.val_grid(1024)))
        under = max(om512, om1024) - om_ref
        worst = max(worst, under / max(om_ref, 1e-300))
        print(f"   {key:18s} {w:18s} refined={om_ref:.6e} grid512={om512:.6e} grid1024={om1024:.6e} rel under-report {under/max(om_ref,1e-300):+.1e}")
rep("2f_refined_omega_never_below_512N_grid", worst <= 1e-6, f"max relative under-report {worst:.1e}")

print("\nSUMMARY")
for n_, ok, dd in OUT:
    print(f"  [{'PASS' if ok else 'FAIL'}] {n_}")
