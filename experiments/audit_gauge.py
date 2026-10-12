"""audit_gauge.py -- AUDIT item 2(a,b,c): numerical consistency of the three q implementations, of the three
far-share implementations, the effect of LP pruning, the LP dual bound bookkeeping, and the definitional
mismatch of the far-leakage constraint between the LP (q_far <= delta*q_min) and the paper/f-domain (q_far <= delta*q).
Light compute (< 1 min).  Run from experiments/:  python audit_gauge.py
"""
from __future__ import annotations
import sys, time
import numpy as np
import taqpe as T
import autocorr_lp as L
from exp12_windows import make_setup, FAR_D, FAR_DELTA

rng = np.random.default_rng(7)
OUT = []


def rep(name, ok, detail):
    OUT.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def rand_f(N):
    return T.normalize(rng.normal(size=N) + 1j * rng.normal(size=N))


# ---------------------------------------------------------------- 2(a) q gauge: LP map vs logq_pure vs M matrices
worst = {"A": 0.0, "B": 0.0}
for N, B, g in [(16, 4.0, 0.1), (32, 8.0, 0.1), (32, 8.0, 0.05), (16, 8.0, 0.2)]:
    for model, m in [("A", 0), ("B", 3), ("B", 1)]:
        S = make_setup(N, B, g, model, m)
        E = np.concatenate([S.train_grid(2), rng.uniform(S.Emin, S.Emax, 7)])
        Aq = L.q_linear_map(S, E)
        Ms = T.M_matrices(E, S)
        for _ in range(3):
            f = rand_f(N)
            q_lp = Aq @ L.r_to_x(T.autocorrelation(f))
            q_f = np.exp(T.logq_pure(f, E, S))
            q_M = T.eval_q_from_M(Ms, np.outer(f, f.conj()))
            dev = max(np.abs(q_lp / q_f - 1).max(), np.abs(q_M / q_f - 1).max())
            worst[S.model] = max(worst[S.model], dev)
        # mixed state through all three
        A_ = rng.normal(size=(N, 3)) + 1j * rng.normal(size=(N, 3)); rho = A_ @ A_.conj().T; rho /= np.trace(rho).real
        r = np.array([np.trace(rho, offset=-d) for d in range(N)])  # r(d) = sum_u rho_{u+d,u}
        q_lp = Aq @ L.r_to_x(r)
        q_M = T.eval_q_from_M(Ms, rho)
        q_mix = np.exp(T.logq_mixed(rho, E, S))
        dev = max(np.abs(q_lp / q_mix - 1).max(), np.abs(q_M / q_mix - 1).max())
        worst[S.model] = max(worst[S.model], dev)
rep("2a_q_gauge_LPmap_vs_logq_pure_vs_M (Model A)", worst["A"] < 1e-9, f"max rel dev {worst['A']:.1e}")
rep("2a_q_gauge_LPmap_vs_logq_pure_vs_M (Model B)", worst["B"] < 1e-9, f"max rel dev {worst['B']:.1e} (gauge factor e^{{-beta(Emin-Eref)}} included consistently)")

# sign/conjugation check of r_rho(d) = sum_u rho_{u+d,u} against the kernel formula K = p(theta - theta_j)/N
worst_k = 0.0
for N in (8, 16):
    S = T.Setup(N, 4.0, 0.1)
    E = rng.uniform(0, 1, 5)
    A_ = rng.normal(size=(N, 4)) + 1j * rng.normal(size=(N, 4)); rho = A_ @ A_.conj().T; rho /= np.trace(rho).real
    r = np.array([np.trace(rho, offset=-d) for d in range(N)])  # numpy offset=-d -> elements rho[u+d, u]
    Kmix = T.kernel_mixed(rho, E, S)
    th = 2 * np.pi * S.phi(E)
    for i, thi in enumerate(th):
        thj = 2 * np.pi * np.arange(N) / N
        p = L.p_eval(r, thi - thj)
        worst_k = max(worst_k, float(np.abs(p / N - Kmix[:, i]).max()))
rep("1_theorem_reduction_K=p(theta-theta_j)/N with r(d)=sum_u rho_{u+d,u}", worst_k < 1e-12, f"max abs dev {worst_k:.1e}")

# ---------------------------------------------------------------- 2(b) far-share: taqpe.far_share vs weight_matrix vs qfar_linear_map
worst_fs = 0.0
for N, B, g in [(16, 4.0, 0.1), (32, 8.0, 0.1), (32, 8.0, 0.2)]:
    for model, m in [("A", 0), ("B", 3)]:
        S = make_setup(N, B, g, model, m)
        E = np.concatenate([S.train_grid(1), rng.uniform(S.Emin, S.Emax, 9)])
        Af = L.qfar_linear_map(S, E, FAR_D)
        Aq = L.q_linear_map(S, E)
        for _ in range(4):
            f = rand_f(N)
            x = L.r_to_x(T.autocorrelation(f))
            share_lp = (Af @ x) / (Aq @ x)
            K = T.kernel_pure(f, E, S)
            share_w = np.sum(T.weight_matrix(S, E, FAR_D) * K, axis=0) / np.sum(T.weight_matrix(S, E) * K, axis=0)
            fs = T.far_share(f, E, S, FAR_D)
            dev = max(np.abs(share_lp - share_w).max(), abs(fs - share_w.max()))
            worst_fs = max(worst_fs, dev)
rep("2b_far_share_three_definitions_agree (A and B)", worst_fs < 1e-9, f"max abs dev {worst_fs:.1e}")

# ---------------------------------------------------------------- 2(c) pruning at 1e-13 relative: effect on q for stored LP solutions
print("\n2(c) LP pruning: |Aq x - Aqp x| for stored r (x normalised so that min q = 1), and LP-vs-exact Omega")
for key in ["N32_B8.0_g0.1_B3", "N16_B8.0_g0.1_B3", "N32_B8.0_g0.1_A", "N16_B8.0_g0.1_A", "N32_B2.0_g0.1_B3", "N32_B4.0_g0.1_B3"]:
    N = int(key[1:key.index("_")]); B = float(key.split("_B")[1].split("_")[0]); g = float(key.split("_g")[1].split("_")[0])
    model = "A" if key.endswith("_A") else "B"; m = 3 if model == "B" else 0
    S = make_setup(N, B, g, model, m)
    Etrain = S.train_grid(8)
    try:
        r = np.load(f"results/windows/{key}__lp_farconstrained_r.npy")
    except FileNotFoundError:
        print("   (no stored r for", key, ")"); continue
    Aq = L.q_linear_map(S, Etrain)
    Aqp = Aq.copy(); Aqp[np.abs(Aqp) < 1e-13 * np.abs(Aqp).max(axis=1, keepdims=True)] = 0.0
    x = L.r_to_x(r); q = Aq @ x; x = x / q.min(); q = Aq @ x; qp = Aqp @ x
    bound = 1e-13 * np.abs(Aq).max(axis=1) * np.abs(x).sum()
    om_exact, om_pruned = T.omega(np.log(q)), T.omega(np.log(np.maximum(qp, 1e-300)))
    print(f"   {key:22s} row-max|Aq|={np.abs(Aq).max():.2e} sum|x|={np.abs(x).sum():.2f} max|q-qp|={np.abs(q-qp).max():.2e} (a-priori bound {bound.max():.2e}); "
          f"Omega(exact r)={om_exact:.3e} Omega(pruned)={om_pruned:.3e} diff={abs(om_exact-om_pruned):.1e}")

# ---------------------------------------------------------------- dual bound bookkeeping and far-constraint definition (small LP, fast)
print("\nLP dual bookkeeping and far-constraint definition at N=16, B=8, g=0.1 (Model A and B)")
from scipy.optimize import linprog
for model, m in [("A", 0), ("B", 3)]:
    S = make_setup(16, 8.0, 0.1, model, m)
    Etrain = S.train_grid(8)
    t0 = time.time()
    out = L.solve_lp(S, Etrain, pos_mult=64, max_cuts=8, far_D=FAR_D, far_delta=FAR_DELTA)
    # rebuild the multipliers: linprog marginals for q>=1 rows, and for the far rows
    N = S.N; nq = len(Etrain)
    # re-solve the final LP once more to get the marginals of the far rows (solve_lp discards them)
    Aq = L.q_linear_map(S, Etrain); Aqp = Aq.copy(); Aqp[np.abs(Aqp) < 1e-13 * np.abs(Aqp).max(axis=1, keepdims=True)] = 0.0
    Af = L.qfar_linear_map(S, Etrain, FAR_D); Af[np.abs(Af) < 1e-13 * np.maximum(np.abs(Af).max(axis=1, keepdims=True), 1e-300)] = 0.0
    thetas = np.linspace(0, 2 * np.pi, 64 * N, endpoint=False)
    Ap = L.p_linear_map(N, thetas)
    nvar = 2 * N - 1
    c = np.zeros(nvar + 1); c[-1] = 1.0
    bounds = [(0, None)] + [(None, None)] * (nvar - 1) + [(1.0, None)]
    G = np.vstack([np.hstack([-Aqp, np.zeros((nq, 1))]), np.hstack([Aqp, -np.ones((nq, 1))]), np.hstack([Af, np.zeros((nq, 1))]), np.hstack([-Ap, np.zeros((Ap.shape[0], 1))])])
    h = np.concatenate([-np.ones(nq), np.zeros(nq), FAR_DELTA * np.ones(nq), np.zeros(Ap.shape[0])])
    res = linprog(c, A_ub=G, b_ub=h, bounds=bounds, method="highs-ds")
    marg = -np.asarray(res.ineqlin.marginals)
    lam = marg[:nq]; gam = marg[2 * nq:3 * nq]
    R = res.x[-1]
    print(f"   Model {model}: R_lp={R:.6f}  sum(lambda)={lam.sum():.6f}  delta*sum(gamma)={FAR_DELTA*gam.sum():.6f}  "
          f"sum(lambda)-delta*sum(gamma)={lam.sum()-FAR_DELTA*gam.sum():.6f}  [csv-style Omega_dual_lb=log sum(lambda)={np.log(lam.sum()):.4f} vs Omega_lp={np.log(R):.4f}]")
    rep(f"dual_lb_bookkeeping_model{model}", abs(lam.sum() - FAR_DELTA * gam.sum() - R) < 1e-6 * R and lam.sum() > R * (1 + 1e-6),
        f"strong duality holds only with the far multipliers: sum(lambda)-delta*sum(gamma)=R; the stored Omega_dual_lb (=log sum lambda) overstates the bound by {np.log(lam.sum())-np.log(R):.4f}")
    # far-constraint definitional variants: (i) LP form q_far <= delta (i.e. delta*q_min), (ii) paper form q_far <= delta*q
    G2 = G.copy(); G2[2 * nq:3 * nq, :nvar] = Af - FAR_DELTA * Aqp; h2 = h.copy(); h2[2 * nq:3 * nq] = 0.0
    res2 = linprog(c, A_ub=G2, b_ub=h2, bounds=bounds, method="highs-ds")
    print(f"   Model {model}: Omega_lp with q_far<=delta*q_min (code) = {np.log(R):.5f};  with q_far<=delta*q (paper eq. far) = {np.log(res2.x[-1]):.5f}   ({time.time()-t0:.1f}s)")
    rep(f"far_constraint_definition_model{model}", True, f"relative change of the certified value {np.log(R)/np.log(res2.x[-1])-1:+.2%} (paper definition is weaker; code bound is a bound for a stricter problem)")

print("\nSUMMARY")
for n, ok, d in OUT:
    print(f"  [{'PASS' if ok else 'FAIL'}] {n}")
sys.exit(0 if all(o for _, o, _ in OUT) else 1)
