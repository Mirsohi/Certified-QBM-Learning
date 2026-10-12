"""AISTATS E8 -- the N = 64 rows: B in {4, 8}, Model B (m = 3) and Model A, g = 0.1.

LP only (autocorr_lp.solve_lp with the far-leakage constraint, pos_mult = 64, max_cuts = 4, as in the brief; no pure-window
multistart), followed by a single f-domain polish of the spectral factor (taqpe.optimize_pure with the far penalty,
started from the LP factor only), plus the tuned classical families (rect, Kaiser, DPSS, Chebyshev, Kaiser+ramp,
DPSS+ramp, Chebyshev+ramp).  The LP value, the exact evaluation of the LP's own r, and the held-out Omega of the
(polished) factor are all recorded; the LP is called reliable only if the first two agree within 5 % and Omega_lp > 1e-5
(v0.2 criterion).  Stored v0.2 windows for N = 64, B = 4, Model A are reused.
Outputs: results/aistats/e8_N64.csv; windows in results/aistats/windows/.
Usage: python aistats_e8_N64.py [--quick]
"""
from __future__ import annotations
import argparse, time
import numpy as np
import pandas as pd
import aistats_common as A
import taqpe as T
import autocorr_lp as L

N, g = 64, 0.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    tt = A.Timer()
    rows = []
    configs = [(4.0, "B", 3), (8.0, "B", 3), (4.0, "A", 0), (8.0, "A", 0)]
    if a.quick:
        configs = configs[:1]
    for B, model, m in configs:
        S = A.make_setup(N, B, g, model, m)
        Etrain = S.train_grid(8)
        cfg = {"N": N, "B": B, "g": g, "eta": S.eta, "model": model, "m": m if model == "B" else -1, "jlo": S.jlo, "jhi": S.jhi,
               "gauge_factor": float(np.exp(S.gauge))}
        t0 = time.time()

        def add(name, f, extra=None, t=None):
            f = T.normalize(f)
            row = dict(cfg, window=name); row.update(A.evaluate(f, S, Etrain))
            if extra:
                row.update(extra)
            row["time_s"] = t
            rows.append(row)
            A.save_window(N, B, g, model, m, name, f)
            return row

        for name in ["rect", "kaiser_tuned", "dpss_tuned", "cheb_tuned", "kaiser_ramp", "dpss_ramp", "cheb_ramp"]:
            t1 = time.time()
            stored = A.load_window(N, B, g, model, m, name)
            if stored is not None and name != "kaiser_ramp":
                add(name, stored, {"source": "stored"}, time.time() - t1)
            else:
                f, ex = A.tune_classical(S, Etrain, (name,))[name]
                add(name, f, {"source": "tuned_now", **ex}, time.time() - t1)
        print(f"[N=64 B={B:g} model {model}] classical done ({time.time() - t0:.0f}s): " + " | ".join(f"{r['window']}={r['Omega_val']:.3g}" for r in rows if r["B"] == B and r["model"] == model), flush=True)
        # ---- LP --------------------------------------------------------------------------------------------------
        t1 = time.time()
        out = L.solve_lp(S, Etrain, pos_mult=64, max_cuts=4 if not a.quick else 1, far_D=A.FAR_D, far_delta=A.FAR_DELTA)
        if not out.get("success"):
            for kw in [dict(pos_mult=32, max_cuts=4), dict(pos_mult=64, max_cuts=4, method="highs-ipm")]:
                out = L.solve_lp(S, Etrain, far_D=A.FAR_D, far_delta=A.FAR_DELTA, **kw)
                if out.get("success"):
                    break
        if out.get("success"):
            f_lp = L.spectral_factor(out["r"])
            q_exact = L.q_linear_map(S, Etrain) @ L.r_to_x(out["r"])
            om_exact_r = T.omega(np.log(np.maximum(q_exact, 1e-300)))
            rel = abs(om_exact_r - out["Omega_lp"]) / max(abs(out["Omega_lp"]), 1e-300)
            reliable = bool(rel < 0.05 and out["Omega_lp"] > 1e-5)
            extra = {"source": "solved_now", "Omega_lp": out["Omega_lp"], "Omega_exact_r": om_exact_r, "lp_reliable": reliable,
                     "Omega_dual_lb": float(np.log(max(out["dual_lb_R"], 1e-300))) if out["dual_lb_R"] else np.nan,
                     "lp_pmin": out["p_min_final"], "lp_cuts": out["n_cuts"], "lp_repair": out["repair"], "lp_time_s": time.time() - t1}
            add("lp_factor_raw", f_lp, extra, time.time() - t1)
            A.save_window(N, B, g, model, m, "lp_farconstrained_r", out["r"])
            t2 = time.time()
            fpol, _ = T.optimize_pure(S, Etrain, f_lp, "complex", taus=(0.01, 0.003, 0.001, 0.0003), maxiter=300 if not a.quick else 50,
                                      far_D=A.FAR_D, far_delta=A.FAR_DELTA, far_mu=1e4)
            f_best = fpol if T.omega(T.logq_pure(fpol, Etrain, S)) < T.omega(T.logq_pure(f_lp, Etrain, S)) else f_lp
            add("lp_farconstrained", f_best, dict(extra, polished=bool(f_best is fpol)), time.time() - t2)
            print(f"   LP: Omega_lp={out['Omega_lp']:.3g} exact(r)={om_exact_r:.3g} reliable={reliable} cuts={out['n_cuts']} repair={out['repair']:.2g} "
                  f"| factor held-out {rows[-2]['Omega_val']:.3g} -> polished {rows[-1]['Omega_val']:.3g} (far {rows[-1]['far_share']:.2g}) ({time.time() - t1:.0f}s)", flush=True)
        else:
            rows.append(dict(cfg, window="lp_farconstrained", lp_status=str(out.get("message"))[:60], source="failed"))
            print("   LP failed:", out.get("message"), flush=True)
        pd.DataFrame(rows).to_csv(f"{A.RES}/e8_N64{'_quick' if a.quick else ''}.csv", index=False)
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(d[["B", "model", "window", "Omega_val", "qmin_val", "far_share", "Omega_lp", "Omega_exact_r", "lp_reliable", "time_s"]].to_string(float_format=lambda x: f"{x:.3g}"))
    print(f"done in {tt}")


if __name__ == "__main__":
    main()
