"""AISTATS E2 -- (guard width, extension) frontier of Model B at N = 32, B in {8, 16}.

Design variables: guard width in bins gN in {1.6, 3.2, 4.8, 6.4} (g in {0.05, 0.1, 0.15, 0.2}) and extension
m in {0, 1, 2, 3, 4} (j_lo = max(1, ceil(gN) - m)).  For every (g, m): tuned Dolph-Chebyshev (held-out Omega, q_min) and
the task-aware optimum (B = 8: far-constrained LP + f-domain polish; B = 16: f-domain best-found from tuned Chebyshev,
Chebyshev+ramp(1 bin), DPSS+ramp and the previous-m window with the far penalty), with the gauge factor
e^{-beta(Emin - Eref)} (constant acceptance cost of the extended reference).  Stored v0.2 windows are reused where the
configuration exists (g in {0.05, 0.1, 0.2}, m = 3 at B = 8; m in {0,1,2,3,4} at g = 0.1, B = 8).
Note: the energy per bin h = DeltaE / (N (1-2g)) depends on g, so eta = B/(N(1-2g)) varies with g at fixed B.
Outputs: results/aistats/e2_geometry.csv; figures/aistats/fig_e2_geometry.{pdf,png}
Usage: python aistats_e2_geometry.py [--quick]
"""
from __future__ import annotations
import argparse, time
import numpy as np
import pandas as pd
import aistats_common as A
import taqpe as T
import autocorr_lp as L

N = 32
GS = [0.05, 0.1, 0.15, 0.2]
MS = [0, 1, 2, 3, 4]


def taskaware(S, Etrain, B, g, m, W, prev, quick):
    stored = A.load_window(N, B, g, "B", m, "lp_farconstrained") if B <= 8 else None
    if stored is None:
        stored = A.load_window(N, B, g, "B", m, "pure_opt_complex")
    cands = []
    if stored is not None:
        cands.append(("stored", T.normalize(stored)))
    lp_info = {}
    if B <= 8:
        out = L.solve_lp(S, Etrain, pos_mult=64, max_cuts=8 if not quick else 2, far_D=A.FAR_D, far_delta=A.FAR_DELTA)
        if not out.get("success"):
            out = L.solve_lp(S, Etrain, pos_mult=32, max_cuts=8, far_D=A.FAR_D, far_delta=A.FAR_DELTA)
        if out.get("success"):
            f_lp = L.spectral_factor(out["r"])
            q_exact = L.q_linear_map(S, Etrain) @ L.r_to_x(out["r"])
            lp_info = {"Omega_lp": out["Omega_lp"], "Omega_exact_r": T.omega(np.log(np.maximum(q_exact, 1e-300)))}
            fpol, _ = T.optimize_pure(S, Etrain, f_lp, "complex", taus=(0.01, 0.003, 0.001, 0.0003), maxiter=300 if not quick else 50,
                                      far_D=A.FAR_D, far_delta=A.FAR_DELTA, far_mu=1e4)
            cands.append(("lp_factor", f_lp)); cands.append(("lp_polished", fpol))
    starts = [("cheb_tuned", W["cheb_tuned"]), ("cheb_ramp1", A.ramp(W["cheb_tuned"], 1.0)), ("dpss_ramp", W["dpss_ramp"])]
    if prev is not None:
        starts.append(("prev_m", prev))
    if quick:
        starts = starts[:1]
    for sname, f0 in starts:
        try:
            f, _ = T.optimize_pure(S, Etrain, f0, "complex", taus=(0.1, 0.03, 0.01, 0.003, 0.001), maxiter=300 if not quick else 50,
                                   far_D=A.FAR_D, far_delta=A.FAR_DELTA, far_mu=1e4)
            cands.append((f"f_{sname}", f))
        except Exception:
            pass
    best = None
    for cname, f in cands:
        om = T.omega(T.logq_pure(f, Etrain, S)); fs = T.far_share(f, Etrain, S, A.FAR_D)
        sc = om + 1e4 * max(0.0, fs - A.FAR_DELTA) ** 2
        if best is None or sc < best[0]:
            best = (sc, f, cname)
    return T.normalize(best[1]), best[2], lp_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    tt = A.Timer()
    rows = []
    Bs = [8.0, 16.0]
    gs, ms = (GS, MS) if not a.quick else ([0.1], [1, 3])
    for B in Bs:
        for g in gs:
            prev = None
            for m in ms:
                t0 = time.time()
                S = A.make_setup(N, B, g, "B", m)
                Etrain = S.train_grid(8)
                cfg = {"N": N, "B": B, "g": g, "guard_bins": g * N, "eta": S.eta, "model": "B", "m": m, "jlo": S.jlo, "jhi": S.jhi,
                       "gauge_factor": float(np.exp(S.gauge)), "ext_bins": int(np.ceil(g * N - 1e-9)) - S.jlo}
                W = {}
                for name in ["cheb_tuned", "kaiser_tuned", "dpss_ramp"]:
                    f = A.load_window(N, B, g, "B", m, name)
                    if f is None:
                        f, _ = A.tune_classical(S, Etrain, (name,))[name]
                        A.save_window(N, B, g, "B", m, name, f)
                    W[name] = T.normalize(f)
                    row = dict(cfg, window=name); row.update(A.evaluate(W[name], S, Etrain)); rows.append(row)
                f_ta, src, lp_info = taskaware(S, Etrain, B, g, m, W, prev, a.quick)
                A.save_window(N, B, g, "B", m, "taskaware_e2", f_ta)  # own key: must not overwrite the E1 window
                row = dict(cfg, window="taskaware", source=src, **lp_info); row.update(A.evaluate(f_ta, S, Etrain)); rows.append(row)
                prev = f_ta
                r = [x for x in rows if x["B"] == B and x["g"] == g and x["m"] == m]
                print(f"[B={B:g} g={g} (guard {g * N:.1f} bins) m={m} jlo={S.jlo} gauge={cfg['gauge_factor']:.3f}] " + " | ".join(
                    f"{x['window']}: Omega={x['Omega_val']:.3g} qmin={x['qmin_val']:.3f}" for x in r) + f"  [{src}] ({time.time() - t0:.0f}s, {tt})", flush=True)
                pd.DataFrame(rows).to_csv(f"{A.RES}/e2_geometry{'_quick' if a.quick else ''}.csv", index=False)
    make_figure(pd.DataFrame(rows), a.quick)
    print(f"done in {tt}")


def make_figure(d, quick=False):
    plt = A.set_style()
    suffix = "_quick" if quick else ""
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))
    markers = {0.05: "v", 0.1: "o", 0.15: "s", 0.2: "^"}
    for j, B in enumerate(sorted(d.B.unique())):
        for g in sorted(d.g.unique()):
            for w, col in [("cheb_tuned", A.C["cheb_tuned"]), ("taskaware", A.C["taskaware"])]:
                s = d[(d.B == B) & (d.g == g) & (d.window == w)].sort_values("m")
                if len(s) == 0:
                    continue
                axes[0, j].plot(s.m, np.maximum(s.Omega_val, 1e-8), "-" + markers[g], color=col, ms=4, lw=1.2, alpha=0.4 + 0.6 * (g / 0.2),
                                label=f"{A.LBL[w]}, guard {g * N:.1f} bins")
                axes[1, j].plot(s.m, s.qmin_val, "-" + markers[g], color=col, ms=4, lw=1.2, alpha=0.4 + 0.6 * (g / 0.2))
        axes[0, j].set_yscale("log"); axes[0, j].set_title(f"N=32, B={B:g}, Model B"); axes[0, j].set_xlabel("extension $m$ (bins accepted below the guard edge)")
        axes[1, j].set_xlabel("extension $m$"); axes[1, j].set_yscale("log")
    axes[0, 0].set_ylabel(r"held-out $\Omega$"); axes[1, 0].set_ylabel(r"worst-case throughput $q_{\min}$ (incl. gauge factor)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=6)
    fig.suptitle("Guard width (bins) and extension m: held-out $\\Omega$ and absolute throughput $q_{\\min}$ (N=32, Model B; note $\\eta=B/(N(1-2g))$ varies with g)", fontsize=8.5, y=1.0)
    fig.tight_layout()
    fig.savefig(f"{A.FIG}/fig_e2_geometry{suffix}.pdf", bbox_inches="tight"); fig.savefig(f"{A.FIG}/fig_e2_geometry{suffix}.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("saved figure fig_e2_geometry" + suffix)


if __name__ == "__main__":
    main()
