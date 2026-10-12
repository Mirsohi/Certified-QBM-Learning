"""Experiment 3 -- scaling of the certified / best-found Omega with N, and optimiser structure.

Slices (Model B, m=3, g=0.1):
  fixed B = 8      : N = 16..256   (LP certified, far-leakage constrained)
  fixed eta = 0.25 : B = 0.2 N     (LP for B<=8, f-domain best-found beyond)
Baselines on every point: tuned Kaiser, Kaiser+ramp.
Also stores |f_t|, arg f_t, r_f(d) for the certified windows of the fixed-B slice.
"""
from __future__ import annotations
import os, json, time
import numpy as np
import pandas as pd
import taqpe as T
import autocorr_lp as L
from exp12_windows import make_setup, evaluate, tune_2param, FAR_D, FAR_DELTA

import os as _os
rows = pd.read_csv("results/exp3_scaling.csv").to_dict("records") if _os.path.exists("results/exp3_scaling.csv") else []
shapes = json.load(open("results/exp3_shapes.json")) if _os.path.exists("results/exp3_shapes.json") else {}


def certified_or_best(S, Etrain, starts):
    """LP (if B<=8) else f-domain multistart with far-leakage penalty. Returns (f, info)."""
    if S.B <= 8.0 + 1e-9:
        out = L.solve_lp(S, Etrain, pos_mult=64, max_cuts=8, far_D=FAR_D, far_delta=FAR_DELTA)
        if out.get("success"):
            f = L.spectral_factor(out["r"])
            q_exact = L.q_linear_map(S, Etrain) @ L.r_to_x(out["r"])
            om_r = T.omega(np.log(np.maximum(q_exact, 1e-300)))
            ver = abs(om_r - out["Omega_lp"]) <= max(1e-3, 0.05 * abs(out["Omega_lp"]))
            # polish in f-domain with the constraint (should not move if LP is exact)
            fp, _ = T.optimize_pure(S, Etrain, f, "complex", taus=(0.01, 0.003, 0.001, 0.0003), maxiter=400,
                                    far_D=FAR_D, far_delta=FAR_DELTA, far_mu=1e4)
            if T.omega(T.logq_pure(fp, Etrain, S)) < T.omega(T.logq_pure(f, Etrain, S)) and T.far_share(fp, Etrain, S) <= 2 * FAR_DELTA:
                f = fp
            return f, {"method": "LP", "Omega_lp": out["Omega_lp"], "lp_verified": ver,
                       "Omega_dual_lb": float(np.log(max(out["dual_lb_R"], 1e-300)))}
    best = None
    for f0 in starts:
        f, om = T.optimize_pure(S, Etrain, f0, "complex", taus=(0.1, 0.03, 0.01, 0.003, 0.001, 0.0003), maxiter=500,
                                far_D=FAR_D, far_delta=FAR_DELTA, far_mu=1e4)
        sc = om + 1e4 * max(0, T.far_share(f, Etrain, S) - FAR_DELTA) ** 2
        if best is None or sc < best[0]:
            best = (sc, f)
    return best[1], {"method": "pure_multistart"}


def run_point(N, B, slice_name):
    S = make_setup(N, B, 0.1, "B", 3)
    Etrain = S.train_grid(8)
    t0 = time.time()
    p, _, fk = T.tune_family("kaiser", S, Etrain)
    fr, ex = tune_2param(T.w_kaiser, ((0.0, 60.0), (-6, 6)), S, Etrain)
    fo, info = certified_or_best(S, Etrain, [fk, fr, np.conj(fr[::-1])])
    for name, f, extra in [("kaiser_tuned", fk, {"param": p}), ("kaiser_ramp", fr, ex), ("optimum", fo, info)]:
        row = {"slice": slice_name, "N": N, "B": B, "eta": S.eta, "window": name}
        row.update(evaluate(f, S, Etrain)); row.update(extra)
        rows.append(row)
        np.save(f"results/windows/exp3_{slice_name}_N{N}_B{B}__{name}.npy", f)
    shapes[f"{slice_name}_N{N}_B{B}"] = {"abs": np.abs(fo).tolist(), "arg": np.angle(fo).tolist(),
                                          "r_abs": np.abs(T.autocorrelation(fo)).tolist()}
    r = [x for x in rows if x["N"] == N and x["B"] == B and x["slice"] == slice_name]
    print(f"[{slice_name}] N={N:3d} B={B:5.1f} eta={S.eta:.3f} ({time.time()-t0:.0f}s): " +
          " | ".join(f"{x['window']}={x['Omega_val']:.3e} (qmin {x['qmin_val']:.3f})" for x in r), flush=True)
    pd.DataFrame(rows).to_csv("results/exp3_scaling.csv", index=False)
    json.dump(shapes, open("results/exp3_shapes.json", "w"))


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "eta"
    if which == "B":
        for N in [16, 32, 64, 128]:
            run_point(N, 8.0, "fixedB8")
    else:
        for N in [16, 32, 64, 128]:
            run_point(N, 0.2 * N, "fixedeta0.25")
    print("done")
