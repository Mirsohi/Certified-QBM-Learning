"""Experiment 1b -- accuracy/throughput Pareto frontier (Problem P2) by the certified LP.

For (N=32, B=8, g=0.1) in Model A and Model B(m=3): minimise Omega subject to q_min >= alpha,
with the far-leakage constraint.  Baseline points: tuned Kaiser, Kaiser+ramp (their own (Omega, q_min)).
"""
import numpy as np, pandas as pd, time
import taqpe as T, autocorr_lp as L
from exp12_windows import make_setup, evaluate, tune_2param, FAR_D, FAR_DELTA

rows = []
for N, B, g in [(32, 8.0, 0.1), (32, 4.0, 0.1)]:
    for model, m in [("A", 0), ("B", 3)]:
        S = make_setup(N, B, g, model, m)
        Etrain = S.train_grid(8)
        # feasible range of alpha: first find max q_min (LP: maximise q_min ignoring Omega) -- approximate by scanning
        for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            t0 = time.time()
            out = L.solve_lp(S, Etrain, alpha=alpha, pos_mult=64, max_cuts=8, far_D=FAR_D, far_delta=FAR_DELTA)
            row = {"N": N, "B": B, "g": g, "model": model, "m": m, "alpha": alpha, "window": "lp_farconstrained", "success": out.get("success", False)}
            if out.get("success"):
                f = L.spectral_factor(out["r"])
                fpol, _ = T.optimize_pure(S, Etrain, f, "complex", taus=(0.01, 0.003, 0.001, 0.0003), maxiter=300,
                                          far_D=FAR_D, far_delta=FAR_DELTA, far_mu=1e4)
                # keep the polished window only if it respects the throughput floor (within 1%)
                if T.omega(T.logq_pure(fpol, Etrain, S)) < T.omega(T.logq_pure(f, Etrain, S)) and np.exp(T.logq_pure(fpol, Etrain, S)).min() >= 0.99 * alpha:
                    f = fpol
                row.update(evaluate(f, S, Etrain))
                row.update({"Omega_lp": out["Omega_lp"], "qmin_train_lp": out["qmin_train"]})
                np.save(f"results/windows/pareto_N{N}_B{B}_{model}{m}_a{alpha}.npy", f)
            else:
                row["message"] = str(out.get("message"))[:50]
            rows.append(row)
            print(f"{model} B={B} alpha={alpha}: {'Omega=%.4g qmin=%.3f' % (row.get('Omega_val', np.nan), row.get('qmin_val', np.nan)) if out.get('success') else 'infeasible/fail'} ({time.time()-t0:.1f}s)", flush=True)
        p, _, fk = T.tune_family("kaiser", S, Etrain)
        r = {"N": N, "B": B, "g": g, "model": model, "m": m, "alpha": np.nan, "window": "kaiser_tuned", "param": p}; r.update(evaluate(fk, S, Etrain)); rows.append(r)
        fr, ex = tune_2param(T.w_kaiser, ((0.0, 60.0), (-6, 6)), S, Etrain)
        r = {"N": N, "B": B, "g": g, "model": model, "m": m, "alpha": np.nan, "window": "kaiser_ramp"}; r.update(ex); r.update(evaluate(fr, S, Etrain)); rows.append(r)
        # Kaiser family sweep (bw) to trace its own frontier
        for bw in np.linspace(2, 40, 20):
            r = {"N": N, "B": B, "g": g, "model": model, "m": m, "alpha": np.nan, "window": "kaiser_sweep", "param": bw}; r.update(evaluate(T.w_kaiser(N, bw), S, Etrain)); rows.append(r)
        pd.DataFrame(rows).to_csv("results/exp1_pareto.csv", index=False)
print("done")
