"""Experiment 1 -- certified mixed-window discovery by semidefinite programming.

Homogenised formulation (replaces the bisection of Draft v0.1, Sec. 3.4):
    minimise  R
    s.t.      X >= 0 (Hermitian),  1 <= Re Tr(M_i X) <= R  for all grid energies i,
              [P2 only]  Tr X <= 1/alpha
Because q_i(rho) = Tr(M_i X)/Tr X is invariant under X -> cX, the optimal R equals
exp(Omega*) and rho* = X*/Tr X*.  This is a *convex* SDP; no bisection is needed.

Dual certificate (valid for every control state, pure or mixed):
    if lambda_i >= 0, mu_i >= 0, sum_i mu_i = 1, and  sum_i (mu_i - lambda_i) M_i + nu I >= 0 (nu>=0, nu=0 for P1),
    then for all rho:  q_max >= sum_i mu_i q_i >= sum_i lambda_i q_i - nu >= q_min sum_i lambda_i - nu,
    so   Omega >= log( sum_i lambda_i - nu/alpha )   (P1: nu = 0).

Usage:  python exp1_sdp.py [grid.csv] [--alphas 0,0.25,0.5,0.75,0.9] [--solver CLARABEL]
"""
from __future__ import annotations
import sys, os, json, time, argparse
import numpy as np
import pandas as pd
import cvxpy as cp
import taqpe as T

os.makedirs("results/exp1_rho", exist_ok=True)


def solve_sdp(Ms, alpha=0.0, solver="CLARABEL", verbose=False):
    M, N, _ = Ms.shape
    # Tr(M_i X) = sum_{ab} M_i[a,b] X[b,a];  C-order flatten of M_i (index a*N+b) dotted with column-major vec(X)
    # (index a*N+b -> X[b,a]) gives exactly this sum.  Verified numerically below.
    C = Ms.reshape(M, N * N)
    _A = np.random.default_rng(1).normal(size=(N, N)) + 1j * np.random.default_rng(2).normal(size=(N, N))
    _X = _A @ _A.conj().T
    assert np.allclose((C @ _X.flatten(order="F")).real, T.eval_q_from_M(Ms, _X), rtol=1e-9), "vectorisation mismatch"
    X = cp.Variable((N, N), hermitian=True)
    R = cp.Variable()
    q = cp.real(C @ cp.vec(X, order="F"))
    cons = [X >> 0, q >= 1, q <= R]
    if alpha > 0:
        cons.append(cp.real(cp.trace(X)) <= 1.0 / alpha)
    prob = cp.Problem(cp.Minimize(R), cons)
    t0 = time.time()
    try:
        prob.solve(solver=solver, verbose=verbose)
    except Exception as e:  # pragma: no cover
        return {"status": f"error: {e}", "time": time.time() - t0}
    out = {"status": prob.status, "time": time.time() - t0, "R_solver": float(R.value) if R.value is not None else np.nan}
    if X.value is None:
        return out
    Xv = np.array(X.value)
    Xv = (Xv + Xv.conj().T) / 2
    # dual variables
    lam = np.maximum(np.array(cons[1].dual_value).ravel(), 0)
    mu = np.maximum(np.array(cons[2].dual_value).ravel(), 0)
    nu = float(cons[3].dual_value) if alpha > 0 else 0.0
    Z = np.einsum("i,iab->ab", mu - lam, Ms) + nu * np.eye(N)
    zmin = float(np.linalg.eigvalsh((Z + Z.conj().T) / 2).min())
    out.update({"X": Xv, "lam": lam, "mu": mu, "nu": nu, "dual_bound": float(lam.sum() - (nu / alpha if alpha > 0 else 0.0)),
                "sum_mu": float(mu.sum()), "Z_min_eig": zmin})
    return out


def analyse_solution(Xv, S, Etrain, Ms):
    w, V = np.linalg.eigh(Xv)
    w = np.clip(w, 0, None)
    rho = (V * w) @ V.conj().T
    rho /= np.trace(rho).real
    ev = np.sort(np.linalg.eigvalsh(rho))[::-1]
    q_train = T.eval_q_from_M(Ms, rho)
    om_train = T.omega(np.log(q_train))
    om_val, Ehi, Elo, qmin_val = T.refined_omega(lambda E: T.logq_mixed(rho, E, S), S, mult=128)
    # leading eigenvector as a pure candidate
    f1 = V[:, np.argmax(w)]
    om_f1_val = T.refined_omega(lambda E: T.logq_pure(f1, E, S), S, mult=128)[0]
    return {"rho": rho, "eigs": ev, "rank_1e-3": int((ev > 1e-3 * ev[0]).sum()), "rank_1e-6": int((ev > 1e-6 * ev[0]).sum()),
            "Omega_train": om_train, "Omega_val": om_val, "qmin_val": qmin_val, "qmin_train": float(q_train.min()),
            "qmax_train": float(q_train.max()), "E_argmax": Ehi, "E_argmin": Elo, "Omega_leading_eigvec_val": om_f1_val,
            "purity": float(np.sum(ev ** 2))}


def run_row(N, B, g, alphas, solver, results, tag=""):
    S = T.Setup(N, B, g)
    Etrain = S.train_grid(8)
    t0 = time.time()
    Ms = T.M_matrices(Etrain, S)
    tM = time.time() - t0
    for alpha in alphas:
        sol = solve_sdp(Ms, alpha=alpha, solver=solver)
        row = {"N": N, "B": B, "g": g, "eta": S.eta, "alpha": alpha, "M_train": len(Etrain), "solver": solver,
               "status": sol["status"], "solve_time": sol["time"], "build_time": tM}
        if "X" in sol and sol["status"] in ("optimal", "optimal_inaccurate"):
            an = analyse_solution(sol["X"], S, Etrain, Ms)
            row.update({k: v for k, v in an.items() if k not in ("rho", "eigs")})
            row.update({"R_solver": sol["R_solver"], "Omega_solver": float(np.log(sol["R_solver"])),
                        "dual_bound_R": sol["dual_bound"], "Omega_dual_lb": float(np.log(max(sol["dual_bound"], 1e-300))),
                        "sum_mu": sol["sum_mu"], "Z_min_eig": sol["Z_min_eig"], "nu": sol["nu"],
                        "trace_bound_val": T.trace_bound(an["Omega_val"]),
                        "eig_top5": json.dumps([float(x) for x in an["eigs"][:5]])})
            np.savez_compressed(f"results/exp1_rho/rho_N{N}_B{B}_g{g}_a{alpha}{tag}.npz", rho=an["rho"], eigs=an["eigs"],
                                lam=sol["lam"], mu=sol["mu"], Etrain=Etrain)
            print(f"N={N:3d} B={B:5.2f} g={g:.2f} a={alpha:.2f} | {sol['status']:18s} {sol['time']:6.1f}s | "
                  f"Omega* train={an['Omega_train']:.5f} val={an['Omega_val']:.5f} dualLB={row['Omega_dual_lb']:.5f} | "
                  f"qmin={an['qmin_val']:.4f} rank(1e-3)={an['rank_1e-3']} top eig={an['eigs'][0]:.4f} | lead-eigvec Omega={an['Omega_leading_eigvec_val']:.4f}",
                  flush=True)
        else:
            print(f"N={N:3d} B={B:5.2f} g={g:.2f} a={alpha:.2f} | {sol['status']} ({sol['time']:.1f}s)", flush=True)
        results.append(row)
        pd.DataFrame(results).to_csv("results/exp1_sdp.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", nargs="?", default="experiment_grid.csv")
    ap.add_argument("--alphas", default="0,0.25,0.5,0.75,0.9")
    ap.add_argument("--solver", default="CLARABEL")
    ap.add_argument("--maxN", type=int, default=64)
    ap.add_argument("--rows", default=None, help="comma list of row indices to run")
    ap.add_argument("--extra", default=None, help="semicolon list of extra N,B,g triples e.g. '32,8,0.05;32,8,0.2'")
    a = ap.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]
    results = []
    if os.path.exists("results/exp1_sdp.csv"):
        results = pd.read_csv("results/exp1_sdp.csv").to_dict("records")
    grid = pd.read_csv(a.grid)
    rows = list(range(len(grid))) if a.rows is None else [int(x) for x in a.rows.split(",")]
    for i in rows:
        r = grid.iloc[i]
        if r.N > a.maxN:
            continue
        run_row(int(r.N), float(r.B), float(r.g), alphas, a.solver, results)
    if a.extra:
        for trip in a.extra.split(";"):
            N, B, g = trip.split(",")
            run_row(int(N), float(B), float(g), alphas, a.solver, results)
    print("done")
