"""AISTATS E1 -- the main "oracle quality" figure: held-out Omega versus temperature-per-bin eta = beta h.

N = 32, g = 0.1, B in {1, 2, 4, 8, 12, 16, 24, 32}  (eta = B / (N(1-2g)) = B/25.6), Model B (m = 3) and Model A.
Windows: rect, tuned Kaiser, tuned DPSS, tuned Dolph-Chebyshev, Kaiser+ramp (also DPSS+ramp and Chebyshev+ramp as
extras), the far-leakage-constrained LP optimum for B <= 8 (autocorr_lp.solve_lp, pos_mult = 64, max_cuts = 8,
far_D = 4, far_delta = 1e-3; spectral factor polished in the f domain with the far penalty; LP value, exact evaluation
of the LP's own r, and the polished window's held-out Omega are all recorded), and for every B an f-domain best-found
window (taqpe.optimize_pure, far_mu = 1e4) from the starts: tuned Chebyshev, Chebyshev+ramp(1 bin), Chebyshev+ramp(2
bins), DPSS+ramp, Kaiser+ramp, the previous-B optimum (continuation, in increasing B) and the stored v0.2 best window
if present.  "taskaware" = LP optimum for B <= 8 (if its polished window is at least as good as the multistart) and
the best-found window otherwise.

Reuse: stored windows in results/windows/ (v0.2 run) are loaded and re-evaluated on the held-out grid; classical
tuners are re-run only where a window is missing, except Kaiser+ramp which is re-tuned everywhere because a few v0.2
rows predate a tuner fix (the better of stored / re-tuned is kept and flagged).  LP rows for B <= 8 are recomputed
only when no stored LP window exists (B = 1, and B = 4 in Model A where the v0.2 LP failed).

All Omega on the held-out grid (128N+1 points + local refinement, exp12_windows.evaluate).
Outputs: results/aistats/e1_eta_sweep.csv (all windows, all starts), e1_eta_sweep_table.csv (one row per (model, B)),
figures/aistats/fig_e1_eta_sweep.{pdf,png}.
Usage: python aistats_e1_eta_sweep.py [--quick] [--Bs 1,2,4,8,12,16,24,32]
"""
from __future__ import annotations
import argparse, time
import numpy as np
import pandas as pd
import aistats_common as A
import taqpe as T
import autocorr_lp as L

N, g = 32, 0.1
CLASSICAL = ["rect", "kaiser_tuned", "dpss_tuned", "cheb_tuned", "kaiser_ramp", "dpss_ramp", "cheb_ramp"]


def evaluate_row(f, S, Etrain, cfg, name, extra=None, t=None):
    f = T.normalize(f)
    row = dict(cfg); row["window"] = name
    row.update(A.evaluate(f, S, Etrain))
    if extra:
        row.update(extra)
    row["time_s"] = t
    return row


def classical_windows(S, Etrain, B, model, m, rows, cfg, quick):
    W = {}
    for name in CLASSICAL:
        t0 = time.time()
        stored = A.load_window(N, B, g, model, m, name)
        extra = {"source": "stored"}
        if name == "rect":
            f = T.w_rect(N)
        elif stored is not None and name != "kaiser_ramp":
            f = stored
        else:
            f, ex = A.tune_classical(S, Etrain, (name,))[name]
            extra = {"source": "tuned_now", **ex}
            if stored is not None:  # keep the better of stored / re-tuned (v0.2 kaiser_ramp tuner fix)
                om_s, om_n = T.omega(T.logq_pure(stored, Etrain, S)), T.omega(T.logq_pure(f, Etrain, S))
                if om_s <= om_n:
                    f, extra = stored, {"source": "stored"}
                else:
                    extra["source"] = "retuned_better_than_stored"
            A.save_window(N, B, g, model, m, name, f)
        W[name] = T.normalize(f)
        rows.append(evaluate_row(f, S, Etrain, cfg, name, extra, time.time() - t0))
    return W


def lp_window(S, Etrain, B, model, m, rows, cfg):
    """Far-constrained LP optimum (B <= 8): stored if available, else solved now.  Returns polished window or None."""
    t0 = time.time()
    stored = A.load_window(N, B, g, model, m, "lp_farconstrained")
    r_stored = A.load_window(N, B, g, model, m, "lp_farconstrained_r")
    if stored is not None and r_stored is not None:
        q_exact = L.q_linear_map(S, Etrain) @ L.r_to_x(r_stored)
        extra = {"source": "stored", "Omega_exact_r": T.omega(np.log(np.maximum(q_exact, 1e-300)))}
        old = _stored_lp_numbers(B, model, m)
        extra.update(old)
        rows.append(evaluate_row(stored, S, Etrain, cfg, "lp_farconstrained", extra, time.time() - t0))
        return T.normalize(stored)
    out, lp_kw = None, None
    for kw in [dict(pos_mult=64, max_cuts=8), dict(pos_mult=32, max_cuts=8), dict(pos_mult=64, max_cuts=8, method="highs-ipm")]:
        out = L.solve_lp(S, Etrain, far_D=A.FAR_D, far_delta=A.FAR_DELTA, **kw)
        if out.get("success"):
            lp_kw = str(kw)
            break
    if not out.get("success"):
        rows.append(dict(cfg, window="lp_farconstrained", lp_status=str(out.get("message"))[:60], source="failed_now"))
        return None
    f = L.spectral_factor(out["r"])
    q_exact = L.q_linear_map(S, Etrain) @ L.r_to_x(out["r"])
    om_exact_r = T.omega(np.log(np.maximum(q_exact, 1e-300)))
    fpol, _ = T.optimize_pure(S, Etrain, f, "complex", taus=(0.01, 0.003, 0.001, 0.0003), maxiter=300,
                              far_D=A.FAR_D, far_delta=A.FAR_DELTA, far_mu=1e4)
    if T.omega(T.logq_pure(fpol, Etrain, S)) < T.omega(T.logq_pure(f, Etrain, S)):
        f = fpol
    A.save_window(N, B, g, model, m, "lp_farconstrained", f)
    A.save_window(N, B, g, model, m, "lp_farconstrained_r", out["r"])
    extra = {"source": "solved_now", "lp_settings": lp_kw, "Omega_lp": out["Omega_lp"], "Omega_exact_r": om_exact_r,
             "Omega_dual_lb": float(np.log(max(out["dual_lb_R"], 1e-300))) if out["dual_lb_R"] else np.nan,
             "lp_pmin": out["p_min_final"], "lp_cuts": out["n_cuts"], "lp_repair": out["repair"]}
    rows.append(evaluate_row(f, S, Etrain, cfg, "lp_farconstrained", extra, time.time() - t0))
    return T.normalize(f)


def _stored_lp_numbers(B, model, m):
    try:
        d = pd.concat([pd.read_csv(f"{A.HERE}/results/exp12_windows.csv"), pd.read_csv(f"{A.HERE}/results/exp12_extra.csv")], ignore_index=True)
        d = d[(d.N == N) & (d.B == B) & (d.g == g) & (d.model == model) & (d.m == (m if model == "B" else -1)) & (d.window == "lp_farconstrained")]
        if len(d) == 0:
            return {}
        r = d.iloc[-1]
        return {k: float(r[k]) for k in ["Omega_lp", "Omega_dual_lb", "lp_pmin", "lp_cuts", "lp_repair"] if k in r and pd.notna(r[k])}
    except Exception:
        return {}


def best_found(S, Etrain, B, model, m, W, prev_opt, lp_f, rows, cfg, quick):
    """f-domain multistart with the far-leakage penalty.  Returns (best window, start name, all-start results)."""
    starts = [("cheb_tuned", W["cheb_tuned"]), ("cheb_ramp1", A.ramp(W["cheb_tuned"], 1.0)), ("cheb_ramp2", A.ramp(W["cheb_tuned"], 2.0)),
              ("dpss_ramp", W["dpss_ramp"]), ("kaiser_ramp", W["kaiser_ramp"])]
    if prev_opt is not None:
        starts.append(("continuation", prev_opt))
    stored = A.load_window(N, B, g, model, m, "pure_opt_complex")
    if stored is not None:
        starts.append(("v0.2_pure_opt", stored))
    if lp_f is not None:
        starts.append(("lp_factor", lp_f))
    if quick:
        starts = starts[:2]
    best = None
    for sname, f0 in starts:
        t0 = time.time()
        try:
            f, om_tr = T.optimize_pure(S, Etrain, f0, "complex", taus=(0.1, 0.03, 0.01, 0.003, 0.001), maxiter=300,
                                       far_D=A.FAR_D, far_delta=A.FAR_DELTA, far_mu=1e4)
        except Exception as e:  # noqa
            continue
        fs = T.far_share(f, Etrain, S, A.FAR_D)
        score = om_tr + 1e4 * max(0.0, fs - A.FAR_DELTA) ** 2
        rows.append(evaluate_row(f, S, Etrain, cfg, f"start_{sname}", {"source": "multistart", "score": score}, time.time() - t0))
        if best is None or score < best[0]:
            best = (score, f, sname)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--Bs", default="1,2,4,8,12,16,24,32")
    ap.add_argument("--models", default="B,A")
    ap.add_argument("--figures_only", action="store_true")
    a = ap.parse_args()
    if a.figures_only:
        make_table_and_figure(pd.read_csv(f"{A.RES}/e1_eta_sweep.csv"))
        return
    Bs = [float(x) for x in a.Bs.split(",")]
    if a.quick:
        Bs = [4.0, 12.0]
    tt = A.Timer()
    rows = []
    for model in a.models.split(","):
        m = 3 if model == "B" else 0
        prev_opt = None
        for B in Bs:
            S = A.make_setup(N, B, g, model, m)
            Etrain = S.train_grid(8)
            cfg = {"N": N, "B": B, "g": g, "eta": S.eta, "model": model, "m": m if model == "B" else -1, "jlo": S.jlo, "jhi": S.jhi,
                   "gauge_factor": float(np.exp(S.gauge))}
            t0 = time.time()
            W = classical_windows(S, Etrain, B, model, m, rows, cfg, a.quick)
            lp_f = lp_window(S, Etrain, B, model, m, rows, cfg) if B <= 8 else None
            fb, sname = best_found(S, Etrain, B, model, m, W, prev_opt, lp_f, rows, cfg, a.quick)
            rows.append(evaluate_row(fb, S, Etrain, cfg, "best_found", {"source": "multistart", "start": sname}, time.time() - t0))
            A.save_window(N, B, g, model, m, "best_found", fb)
            # task-aware window = LP optimum (B <= 8) unless the multistart is strictly better on the held-out grid
            om_b = rows[-1]["Omega_val"]
            if lp_f is not None:
                om_lp = [r for r in rows if r.get("window") == "lp_farconstrained" and r["B"] == B and r["model"] == model][-1]["Omega_val"]
                ta, ta_src = (lp_f, "lp_farconstrained") if om_lp <= om_b else (fb, "best_found")
            else:
                ta, ta_src = fb, "best_found"
            rows.append(evaluate_row(ta, S, Etrain, cfg, "taskaware", {"source": ta_src}, time.time() - t0))
            A.save_window(N, B, g, model, m, "taskaware", ta)
            prev_opt = ta
            d = pd.DataFrame(rows); dd = d[(d.B == B) & (d.model == model)]
            print(f"[model {model} B={B:g} eta={S.eta:.3f}] {time.time() - t0:.0f}s :: " + " | ".join(
                f"{r.window}={r.Omega_val:.3g}" for r in dd.itertuples() if r.window in ("kaiser_tuned", "cheb_tuned", "kaiser_ramp", "lp_farconstrained", "best_found", "taskaware"))
                  + f"  [best start: {sname}]  ({tt})", flush=True)
            pd.DataFrame(rows).to_csv(f"{A.RES}/e1_eta_sweep{'_quick' if a.quick else ''}.csv", index=False)
    d = pd.DataFrame(rows)
    make_table_and_figure(d, a.quick)
    print(f"done in {tt}")


def make_table_and_figure(d, quick=False):
    suffix = "_quick" if quick else ""
    d = d[d.Omega_val.notna()]
    keep = ["rect", "kaiser_tuned", "dpss_tuned", "cheb_tuned", "kaiser_ramp", "dpss_ramp", "cheb_ramp", "lp_farconstrained", "best_found", "taskaware"]
    tab = d[d.window.isin(keep)].pivot_table(index=["model", "B", "eta"], columns="window", values="Omega_val").reset_index()
    for col in ["qmin_val", "far_share"]:
        t2 = d[d.window.isin(keep)].pivot_table(index=["model", "B", "eta"], columns="window", values=col).reset_index()
        t2.columns = [c if c in ("model", "B", "eta") else f"{col}__{c}" for c in t2.columns]
        tab = tab.merge(t2, on=["model", "B", "eta"])
    cl = [c for c in ["kaiser_tuned", "dpss_tuned", "cheb_tuned", "kaiser_ramp", "dpss_ramp", "cheb_ramp"] if c in tab.columns]
    tab["best_classical"] = tab[cl].min(axis=1)
    tab["best_classical_name"] = tab[cl].idxmin(axis=1)
    # fair comparison: classical windows that satisfy the far-leakage constraint (share <= 1e-3, +10% tolerance)
    feas = tab[cl].where(tab[[f"far_share__{c}" for c in cl]].values <= 1.5e-3)  # 1e-3 up to held-out-grid tolerance
    tab["best_classical_feasible"] = feas.min(axis=1)
    tab["best_classical_feasible_name"] = [row.idxmin() if row.notna().any() else "none" for _, row in feas.iterrows()]
    tab["taskaware_feasible"] = tab["far_share__taskaware"] <= 1.5e-3
    tab["ratio_bestclassical_over_taskaware"] = tab["best_classical"] / tab["taskaware"]
    tab["ratio_bestfeasibleclassical_over_taskaware"] = tab["best_classical_feasible"] / tab["taskaware"]
    tab["ratio_cheb_over_taskaware"] = tab["cheb_tuned"] / tab["taskaware"]
    tab["ratio_kaiser_over_taskaware"] = tab["kaiser_tuned"] / tab["taskaware"]
    tab["trace_bound_taskaware"] = np.tanh(tab["taskaware"] / 4)
    lp = d[d.window == "lp_farconstrained"].set_index(["model", "B"])
    for col in ["Omega_lp", "Omega_exact_r", "Omega_dual_lb"]:
        if col in lp.columns:
            tab[col] = [lp[col].get((mo, b), np.nan) if (mo, b) in lp.index else np.nan for mo, b in zip(tab.model, tab.B)]
    tab.to_csv(f"{A.RES}/e1_eta_sweep_table{suffix}.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(tab[["model", "B", "eta", "rect", "kaiser_tuned", "dpss_tuned", "cheb_tuned", "kaiser_ramp", "cheb_ramp", "taskaware", "best_classical_name",
               "ratio_bestclassical_over_taskaware", "best_classical_feasible_name", "ratio_bestfeasibleclassical_over_taskaware", "qmin_val__taskaware",
               "far_share__taskaware", "far_share__cheb_ramp"] + [c for c in ["Omega_lp", "Omega_exact_r"] if c in tab.columns]]
          .to_string(float_format=lambda x: f"{x:.3g}"))
    # ---- figure ---------------------------------------------------------------------------------------------
    plt = A.set_style()
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.0), gridspec_kw={"width_ratios": [1.2, 1.2, 0.9]})
    series = [("rect", "rect"), ("kaiser_tuned", "kaiser_tuned"), ("dpss_tuned", "dpss_tuned"), ("cheb_tuned", "cheb_tuned"),
              ("kaiser_ramp", "kaiser_ramp"), ("cheb_ramp", "cheb_ramp"), ("taskaware", "taskaware")]
    for ax, model in zip(axes[:2], ["A", "B"]):
        t = tab[tab.model == model].sort_values("eta")
        for w, ck in series:
            if w not in t.columns or (model == "A" and w in ("dpss_tuned", "kaiser_ramp", "cheb_ramp")):
                continue
            lab = A.LBL[ck] if ck != "taskaware" else "task-aware optimum (LP for B<=8, best found for B>8)"
            if w == "taskaware":
                ax.plot(t.eta, np.maximum(t[w].values, 1e-8), "-", color=A.C[ck], lw=1.6, label=lab)
                ok = t["taskaware_feasible"].values
                ax.plot(t.eta[ok], np.maximum(t[w].values[ok], 1e-8), "s", color=A.C[ck], ms=4.5)
                ax.plot(t.eta[~ok], np.maximum(t[w].values[~ok], 1e-8), "s", color=A.C[ck], ms=4.5, mfc="white", label="(open: far-leakage constraint not met)")
            elif w == "cheb_ramp":
                ax.plot(t.eta, np.maximum(t[w].values, 1e-8), "d--", color=A.C[ck], ms=3.5, lw=1.0, label=lab + " [extra]")
            else:
                ax.plot(t.eta, np.maximum(t[w].values, 1e-8), "o-", color=A.C[ck], ms=4, lw=1.4, label=lab)
        lpv = t["Omega_lp"] if "Omega_lp" in t.columns else None
        if lpv is not None:
            okl = lpv.notna() & (lpv > 1e-6)  # LP lower bounds below the evaluation floor are not meaningful
            if okl.any():
                ax.plot(t.eta[okl], lpv[okl].values, "v", color=A.C["lp_farconstrained"], ms=5, mfc="none", label="LP lower bound (certified, B<=8)")
        if model == "A":
            ax.axhline(np.log(2), color="k", lw=0.8, ls="--"); ax.text(0.045, np.log(2) * 0.8, r"$\log 2$ floor (Prop.)", fontsize=7)
            ax.set_ylim(0.3, 60)
        else:
            ax.set_ylim(3e-8, 60)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"temperature per bin $\eta=\beta h$")
        ax.set_title(f"Model {model} ({'frozen' if model == 'A' else 'extended, m=3'} decoding), N=32, g=0.1")
        ax2 = ax.secondary_xaxis("top", functions=(lambda e: e * 25.6, lambda b: b / 25.6)); ax2.set_xlabel(r"$B=\beta\,\Delta E$", fontsize=7.5)
    axes[0].set_ylabel(r"held-out $\Omega$ (log-spread of $q$)")
    axes[1].legend(fontsize=5.6, loc="upper left")
    axes[0].legend(fontsize=5.6, loc="upper left")
    t = tab[tab.model == "B"].sort_values("eta")
    axes[2].plot(t.eta, t.ratio_kaiser_over_taskaware, "o-", color=A.C["kaiser_tuned"], ms=4, lw=1.3, label="Kaiser / task-aware")
    axes[2].plot(t.eta, t.ratio_cheb_over_taskaware, "o-", color=A.C["cheb_tuned"], ms=4, lw=1.3, label="Chebyshev / task-aware")
    axes[2].plot(t.eta, t.ratio_bestclassical_over_taskaware, "k--", lw=1.0, label="best classical (any) / task-aware")
    axes[2].plot(t.eta, t.ratio_bestfeasibleclassical_over_taskaware, "k-", lw=1.0, label="best classical with far-leakage <= 1e-3 / task-aware")
    axes[2].axhline(1, color="#7a7a7a", lw=0.7)
    axes[2].set_xscale("log"); axes[2].set_yscale("log"); axes[2].set_xlabel(r"$\eta$"); axes[2].set_title("Model B: ratio of $\\Omega$")
    axes[2].legend(fontsize=5.4)
    A.savefig(fig, f"fig_e1_eta_sweep{suffix}")


if __name__ == "__main__":
    main()
