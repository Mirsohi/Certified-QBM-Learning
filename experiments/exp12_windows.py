"""Experiments 1+2 -- certified optimum, tuned classical baselines, and pure-window optimisation.

For each configuration (N, B, g, model, m):
  * Model A  : frozen decoding (accept g <= j/N <= 1-g, reference E_min)
  * Model B  : extended decoding (accept ceil(gN)-m .. N-1, reference = lowest accepted decoded energy)
  * baselines: rect/sine/hann/hamming; tuned gauss/kaiser/cheb/dpss; DPSS at nominal NW=1,2; kaiser+ramp; dpss+ramp
  * certified: autocorrelation LP (B <= 8 only; verified a posteriori) with far-leakage constraint, and unconstrained
  * pure opt : f-domain smooth-range optimisation with far-leakage penalty, multi-start

All tuning on the training grid (8N+1 points); all reported Omega on the held-out validation grid (128N+1 points,
plus local refinement).  far_share = largest share of q(E) coming from accepted bins > 4 bins below E.

Usage: python exp12_windows.py [--grid experiment_grid.csv] [--models A,B] [--m 3] [--extra ...] [--tag name]
"""
from __future__ import annotations
import os, sys, json, time, argparse
import numpy as np
import pandas as pd
from scipy import optimize
import taqpe as T
import autocorr_lp as L

os.makedirs("results/windows", exist_ok=True)
FAR_D, FAR_DELTA = 4.0, 1e-3
LP_MAX_B = 8.0


def make_setup(N, B, g, model, m):
    if model == "A":
        return T.Setup(N, B, g)
    jlo = max(1, int(np.ceil(g * N - 1e-9)) - m)
    return T.Setup(N, B, g, jlo=jlo, jhi=N - 1)


def evaluate(f, S, Etrain):
    lq_fn = lambda E: T.logq_pure(f, E, S)
    om_val, Ehi, Elo, qmin = T.refined_omega(lq_fn, S, 128)
    Ev = S.val_grid(32)
    lqv = lq_fn(Ev)
    inner = (Ev >= 0.2) & (Ev <= 0.8)
    K = T.kernel_pure(f, Ev, S)
    surv = K[S.pbins, :].sum(axis=0)
    return {"Omega_train": T.omega(lq_fn(Etrain)), "Omega_val": om_val, "trace_bound": T.trace_bound(om_val),
            "qmin_val": qmin, "qmax_val": float(np.exp(lqv.max())), "Omega_interior": T.omega(lqv[inner]),
            "far_share": T.far_share(f, Ev, S, FAR_D), "max_guard_reject": float(1 - surv.min()),
            "E_argmax": Ehi, "E_argmin": Elo}


def ramp(f, s):
    N = len(f)
    return f * np.exp(-2j * np.pi * s * np.arange(N) / N)


def tune_2param(build, lo_hi, S, Etrain, n1=15, n2=25):
    (a0, a1), (s0, s1) = lo_hi
    def obj(x):
        a, s = x
        if a < a0 or a > a1:
            return 1e3
        try:
            return T.omega(T.logq_pure(ramp(build(S.N, a), s), Etrain, S))
        except Exception:
            return 1e3
    cands = [(obj((a, s)), a, s) for a in np.linspace(a0, a1, n1) for s in np.linspace(s0, s1, n2)]
    # also the zero-ramp 1-parameter optimum as a starting point (so the 2-parameter fit never loses to it)
    a_grid = np.linspace(a0, a1, 4 * n1)
    k = int(np.argmin([obj((a, 0.0)) for a in a_grid]))
    cands.append((obj((a_grid[k], 0.0)), a_grid[k], 0.0))
    cands.sort(key=lambda c: c[0])
    best_res = None
    for _, a_init, s_init in cands[:3]:
        res = optimize.minimize(obj, [a_init, s_init], method="Nelder-Mead",
                                options={"xatol": 1e-6, "fatol": 1e-11, "maxiter": 3000})
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    a, s = best_res.x
    return ramp(build(S.N, a), s), {"param": float(a), "ramp_bins": float(s)}


def run_config(N, B, g, model, m, rows, tag, do_pure=True, n_random=2, ablation=False):
    S = make_setup(N, B, g, model, m)
    Etrain = S.train_grid(8)
    cfg = {"N": N, "B": B, "g": g, "eta": S.eta, "model": model, "m": m if model == "B" else -1,
           "jlo": S.jlo, "jhi": S.jhi, "gauge_factor": float(np.exp(S.gauge))}
    key = f"N{N}_B{B}_g{g}_{model}{m if model=='B' else ''}{tag}"
    windows = {}
    t0 = time.time()

    def add(name, f, extra=None, timing=None):
        f = T.normalize(f)
        row = dict(cfg); row["window"] = name
        row.update(evaluate(f, S, Etrain))
        if extra:
            row.update(extra)
        row["time_s"] = timing
        rows.append(row)
        windows[name] = f
        np.save(f"results/windows/{key}__{name}.npy", f)
        return row

    for name, build in T.FIXED_FAMILIES.items():
        add(name, build(N))
    for name in ["gauss", "kaiser", "cheb", "dpss"]:
        t1 = time.time()
        p, om_tr, f = T.tune_family(name, S, Etrain)
        add(name + "_tuned", f, {"param": p}, time.time() - t1)
    for NW in (1.0, 2.0):
        add(f"dpss_NW{int(NW)}", T.w_dpss(N, NW), {"param": NW})
    t1 = time.time()
    f, ex = tune_2param(T.w_kaiser, ((0.0, 60.0), (-6, 6)), S, Etrain)
    add("kaiser_ramp", f, ex, time.time() - t1)
    t1 = time.time()
    f, ex = tune_2param(T.w_dpss, ((0.3, N / 2 - 0.05), (-6, 6)), S, Etrain)
    add("dpss_ramp", f, ex, time.time() - t1)

    # ---- certified LP (autocorrelation domain) --------------------------------------------------------
    # The LP value is a lower bound (sampled positivity is a relaxation); the spectral factor, polished in the
    # f-domain under the far-leakage penalty, is an exactly evaluated feasible window (upper bound).
    lp_factor = None
    if B <= LP_MAX_B:
        for cname, kw in [("lp_unconstrained", {}), ("lp_farconstrained", {"far_D": FAR_D, "far_delta": FAR_DELTA})]:
            t1 = time.time()
            out = L.solve_lp(S, Etrain, pos_mult=64, max_cuts=8, **kw)
            if out.get("success"):
                f = L.spectral_factor(out["r"])
                q_exact = L.q_linear_map(S, Etrain) @ L.r_to_x(out["r"])
                om_exact_r = T.omega(np.log(np.maximum(q_exact, 1e-300)))
                fpol, _ = T.optimize_pure(S, Etrain, f, "complex", taus=(0.01, 0.003, 0.001, 0.0003), maxiter=300,
                                          far_D=FAR_D if "far_D" in kw else None, far_delta=FAR_DELTA, far_mu=1e4)
                if T.omega(T.logq_pure(fpol, Etrain, S)) < T.omega(T.logq_pure(f, Etrain, S)):
                    f = fpol
                row = add(cname, f, {"Omega_lp": out["Omega_lp"], "Omega_exact_r": om_exact_r,
                                     "Omega_dual_lb": float(np.log(max(out["dual_lb_R"], 1e-300))) if out["dual_lb_R"] else np.nan,
                                     "lp_pmin": out["p_min_final"], "lp_cuts": out["n_cuts"], "lp_repair": out["repair"]},
                          time.time() - t1)
                np.save(f"results/windows/{key}__{cname}_r.npy", out["r"])
                if cname == "lp_farconstrained":
                    lp_factor = f
            else:
                rows.append(dict(cfg, window=cname, lp_status=str(out.get("message"))[:60]))

    # ---- pure optimisation in the f domain -----------------------------------------------------------------
    if do_pure:
        t1 = time.time()
        starts = [("kaiser_ramp", windows["kaiser_ramp"]), ("dpss_ramp", windows["dpss_ramp"])]
        if lp_factor is not None:
            starts.append(("lp_factor", lp_factor))
        rng = np.random.default_rng(1234 + N)
        for k in range(n_random):
            starts.append((f"random{k}", rng.normal(size=N) + 1j * rng.normal(size=N)))
        best = None
        for sname, f0 in starts:
            try:
                f, om_tr = T.optimize_pure(S, Etrain, f0, "complex", taus=(0.1, 0.03, 0.01, 0.003, 0.001),
                                           maxiter=300, far_D=FAR_D, far_delta=FAR_DELTA, far_mu=1e4)
            except Exception as e:
                continue
            fs = T.far_share(f, Etrain, S, FAR_D)
            score = om_tr + 1e4 * max(0.0, fs - FAR_DELTA) ** 2
            if best is None or score < best[0]:
                best = (score, f, sname, om_tr)
        add("pure_opt_complex", best[1], {"start": best[2]}, time.time() - t1)
        # ablation: real and nonnegative pure windows from the best start
        for mode in (("real", "nonneg") if ablation else ()):
            t1 = time.time()
            try:
                f0 = np.abs(best[1]) if mode == "nonneg" else np.real(best[1] * np.exp(-1j * np.angle(best[1][np.argmax(np.abs(best[1]))])))
                f, om_tr = T.optimize_pure(S, Etrain, f0 + 1e-3, mode, taus=(0.1, 0.03, 0.01, 0.003, 0.001),
                                           maxiter=400, far_D=FAR_D, far_delta=FAR_DELTA, far_mu=1e4)
                add(f"pure_opt_{mode}", f, None, time.time() - t1)
            except Exception as e:
                pass
    print(f"[{key}] done in {time.time()-t0:.0f}s :: " + " | ".join(
        f"{r['window']}={r['Omega_val']:.3g}" for r in rows if r.get("N") == N and r.get("B") == B and r.get("g") == g
        and r.get("model") == model and r.get("m", -1) == (m if model == "B" else -1) and "Omega_val" in r
        and r["window"] in ("kaiser_tuned", "kaiser_ramp", "lp_farconstrained", "pure_opt_complex")), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="experiment_grid.csv")
    ap.add_argument("--models", default="A,B")
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--extra", default=None, help="semicolon list N,B,g[,model,m]")
    ap.add_argument("--only_extra", action="store_true")
    ap.add_argument("--out", default="results/exp12_windows.csv")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_pure", action="store_true")
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()
    rows = []
    if os.path.exists(a.out):
        rows = pd.read_csv(a.out).to_dict("records")
    configs = []
    if not a.only_extra:
        grid = pd.read_csv(a.grid)
        for _, r in grid.iterrows():
            for model in a.models.split(","):
                configs.append((int(r.N), float(r.B), float(r.g), model, a.m))
    if a.extra:
        for item in a.extra.split(";"):
            p = item.split(",")
            configs.append((int(p[0]), float(p[1]), float(p[2]), p[3] if len(p) > 3 else "B", int(p[4]) if len(p) > 4 else a.m))
    for (N, B, g, model, m) in configs:
        run_config(N, B, g, model, m, rows, a.tag, do_pure=not a.no_pure, ablation=a.ablation)
        pd.DataFrame(rows).to_csv(a.out, index=False)
    print("done")
