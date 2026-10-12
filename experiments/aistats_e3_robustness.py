"""AISTATS E3 -- robustness benchmark: why the far-leakage constraint is needed.

Configurations: N = 32, g = 0.1, B in {8, 16}; Model B (m = 3) and Model A (frozen decoding).
Windows (stored in results/windows/ unless noted): tuned Kaiser, tuned Dolph-Chebyshev, Kaiser+ramp, the best
far-constrained pure window (pure_opt_complex), and where they exist the LP optima with and without the far-leakage
constraint (B = 8).  At B = 16 no LP exists (double precision), so an UNCONSTRAINED f-domain optimum is computed here
(multistart, no far-leakage penalty; stored in results/aistats/windows/ as pure_unconstrained) to test whether the
leakage exploit appears in the f domain as well.

Perturbation models (applied to the exactly evaluated kernel or window, decoding unchanged):
  (i)   additive uniform floor      K -> (1-eps) K + eps/N            eps in {1e-10 .. 1e-4}   (depolarising-type leakage)
  (ii)  Trotter-like phase error    phi(E) -> phi(E) + eps (E-Emin)^2/DeltaE^2, eps in {1e-5 .. 1e-2} (phase units,
        i.e. fractions of the full circle; eps = 1e-2 is 0.32 bins at N = 32 at the top of the enclosure)
  (iii) window-amplitude noise      f -> f + eps xi, xi_t ~ CN(0,1) i.i.d., renormalised; eps in {1e-6 .. 1e-2}; 20 draws.
For each we report the realised held-out Omega (grid 128N+1), the certificate tanh(Omega/4), q_min and far_share.

Outputs: results/aistats/e3_robustness.csv, figures/aistats/fig_e3_robustness{,_all}.{pdf,png}
Usage: python aistats_e3_robustness.py [--quick]
"""
from __future__ import annotations
import argparse, time
import numpy as np
import pandas as pd
import aistats_common as A
import taqpe as T

N, g = 32, 0.1
EPS_FLOOR = [1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
EPS_PHASE = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
EPS_NOISE = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
N_DRAWS = 20
WINDOWS = ["kaiser_tuned", "cheb_tuned", "kaiser_ramp", "pure_opt_complex", "lp_farconstrained", "lp_unconstrained", "pure_unconstrained"]


def unconstrained_optimum(S, Etrain, N, B, model, m, quick=False):
    """Best-found pure window WITHOUT the far-leakage penalty (multistart); stored as pure_unconstrained."""
    f = A.load_window(N, B, g, model, m, "pure_unconstrained")
    if f is not None:
        return f
    starts = []
    for name in ["kaiser_ramp", "cheb_tuned", "pure_opt_complex", "dpss_ramp"]:
        f0 = A.load_window(N, B, g, model, m, name)
        if f0 is not None:
            starts.append((name, f0))
    tmp = f"{A.HERE}/results/tmp_f_N32_B16.npy"  # unconstrained frozen-model window found in the v0.2 session (B = 16)
    if B == 16.0 and A.os.path.exists(tmp):
        starts.append(("v0.2_unconstrained_B16", np.load(tmp)))
    rng = np.random.default_rng(2027 + int(B))
    for k in range(1 if quick else 3):
        starts.append((f"random{k}", rng.normal(size=N) + 1j * rng.normal(size=N)))
    best = None
    t0 = time.time()
    for sname, f0 in starts:
        try:
            f, om = T.optimize_pure(S, Etrain, f0, "complex", taus=(0.1, 0.03, 0.01, 0.003, 0.001), maxiter=300, far_D=None)
        except Exception as e:  # noqa
            continue
        if best is None or om < best[1]:
            best = (f, om, sname)
    f = best[0]
    print(f"  unconstrained optimum {A.wkey(N, B, g, model, m)}: Omega_train={best[1]:.3g} from {best[2]} "
          f"far_share={T.far_share(f, Etrain, S):.3g} ({time.time() - t0:.0f}s)", flush=True)
    A.save_window(N, B, g, model, m, "pure_unconstrained", f)
    return f


def stats_from_kernel(K, E, S):
    lq = A.logq_from_kernel(K, E, S)
    om = T.omega(lq)
    return {"Omega": om, "trace_bound": T.trace_bound(om), "qmin": float(np.exp(lq.min())), "qmax": float(np.exp(lq.max())),
            "far_share": A.far_share_from_kernel(K, E, S)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    tt = A.Timer()
    Ev_mult = 32 if a.quick else 128
    n_draws = 4 if a.quick else N_DRAWS
    rows = []
    for B in [8.0, 16.0]:
        for model, m in [("B", 3), ("A", 0)]:
            S = A.make_setup(N, B, g, model, m)
            Etrain, Ev = S.train_grid(8), S.val_grid(Ev_mult)
            x = S.phi(Ev)
            W = {}
            for w in WINDOWS:
                if w == "pure_unconstrained":
                    if B > 8:
                        W[w] = unconstrained_optimum(S, Etrain, N, B, model, m, a.quick)
                    continue
                f = A.load_window(N, B, g, model, m, w)
                if f is not None:
                    W[w] = T.normalize(f)
            print(f"[B={B:g} model {model}] windows: {list(W)}  ({tt})", flush=True)
            for w, f in W.items():
                K0 = T.kernel_pure(f, Ev, S)
                base = dict(N=N, B=B, g=g, eta=S.eta, model=model, m=m if model == "B" else -1, window=w)
                rows.append(dict(base, perturbation="none", eps=0.0, draw=-1, **stats_from_kernel(K0, Ev, S)))
                # (i) additive floor
                for eps in EPS_FLOOR:
                    K = (1 - eps) * K0 + eps / N
                    rows.append(dict(base, perturbation="floor", eps=eps, draw=-1, **stats_from_kernel(K, Ev, S)))
                # (ii) smooth phase error
                for eps in EPS_PHASE:
                    K = A.kernel_at_phase(f, x + eps * ((Ev - S.Emin) / S.dE) ** 2, N)
                    rows.append(dict(base, perturbation="phase", eps=eps, draw=-1, **stats_from_kernel(K, Ev, S)))
                # (iii) window-amplitude noise
                rng = np.random.default_rng([int(B), 0 if model == "B" else 1, abs(hash(w)) % 10000])
                for eps in EPS_NOISE:
                    for d in range(n_draws):
                        xi = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
                        K = T.kernel_pure(T.normalize(f + eps * xi), Ev, S)
                        rows.append(dict(base, perturbation="noise", eps=eps, draw=d, **stats_from_kernel(K, Ev, S)))
                r = [x_ for x_ in rows if x_["window"] == w and x_["B"] == B and x_["model"] == model]
                print(f"   {w:20s} Omega0={r[0]['Omega']:.3g} far={r[0]['far_share']:.2g} | floor1e-8: {[x_['Omega'] for x_ in r if x_['perturbation']=='floor' and x_['eps']==1e-8][0]:.3g}"
                      f" | phase1e-3: {[x_['Omega'] for x_ in r if x_['perturbation']=='phase' and x_['eps']==1e-3][0]:.3g}"
                      f" | noise1e-4 (mean): {np.mean([x_['Omega'] for x_ in r if x_['perturbation']=='noise' and x_['eps']==1e-4]):.3g}", flush=True)
            pd.DataFrame(rows).to_csv(f"{A.RES}/e3_robustness{'_quick' if a.quick else ''}.csv", index=False, float_format="%.6g")
    d = pd.DataFrame(rows)
    # aggregated (noise draws averaged)
    agg = d.groupby(["N", "B", "eta", "model", "m", "window", "perturbation", "eps"]).agg(
        Omega_mean=("Omega", "mean"), Omega_median=("Omega", "median"), Omega_max=("Omega", "max"), Omega_min=("Omega", "min"),
        trace_bound_mean=("trace_bound", "mean"), qmin_mean=("qmin", "mean"), far_share_mean=("far_share", "mean"), n=("Omega", "size")).reset_index()
    agg.to_csv(f"{A.RES}/e3_robustness_agg{'_quick' if a.quick else ''}.csv", index=False, float_format="%.6g")
    make_figures(agg, a.quick)
    print(f"done in {tt}")


def make_figures(agg, quick=False):
    plt = A.set_style()
    suffix = "_quick" if quick else ""
    order = ["kaiser_tuned", "cheb_tuned", "kaiser_ramp", "pure_opt_complex", "lp_farconstrained", "lp_unconstrained", "pure_unconstrained"]
    lbl = dict(A.LBL); lbl["pure_unconstrained"] = "f-domain optimum w/o leakage constraint"
    col = dict(A.C); col["pure_unconstrained"] = "#e87ba4"
    ls = {w: "-" for w in order}; ls["pure_unconstrained"] = "--"
    pert = [("floor", r"additive kernel floor $\epsilon$  ($K\to(1-\epsilon)K+\epsilon/N$)"),
            ("phase", r"phase error $\epsilon$  ($\delta\phi=\epsilon\,(E-E_{\min})^2/\Delta E^2$)"),
            ("noise", r"window noise $\epsilon$  ($f\to f+\epsilon\,\xi$, mean of 20 draws)")]

    def panel(ax, B, model, p, title=True):
        s = agg[(agg.B == B) & (agg.model == model)]
        eps_all = None
        for w in order:
            r = s[(s.window == w) & (s.perturbation == p)].sort_values("eps")
            r0 = s[(s.window == w) & (s.perturbation == "none")]
            if len(r) == 0:
                continue
            eps_all = r.eps.values
            ax.plot(r.eps, r.Omega_mean, "o" + ls[w], color=col[w], ms=3.5, lw=1.3, label=lbl[w])
            ax.axhline(float(r0.Omega_mean.iloc[0]), color=col[w], lw=0.6, ls=":", alpha=0.7)
        ax.set_xscale("log"); ax.set_yscale("log")
        eta = B / (N * (1 - 2 * g))
        if eps_all is not None:  # universal sensitivity guides (same for every window)
            guide = {"floor": (eps_all * np.exp(B) / N, r"$\epsilon\,e^{B}/N$"), "phase": (eps_all * N * eta, r"$\epsilon N\eta$"),
                     "noise": (eps_all ** 2 * np.exp(B), r"$\epsilon^2 e^{B}$")}[p]
            ax.plot(eps_all, guide[0], "k--", lw=0.7, alpha=0.6)
            k = len(eps_all) // 2
            ax.annotate(guide[1], (eps_all[k], guide[0][k]), textcoords="offset points", xytext=(6, -9), fontsize=7.5, color="#444444")
        if model == "A":
            ax.axhline(np.log(2), color="k", lw=0.7, ls="-.", alpha=0.6); ax.text(ax.get_xlim()[0] * 1.5, np.log(2) * 1.15, "log 2", fontsize=6.5)
        ax.set_ylim(1e-7, 20)
        if title:
            ax.set_title(f"Model {model}, N=32, B={B:g} ($\\eta$={eta:.3g})")

    # ---- main: Model A B=8 (LP exploit vs certified) and Model B B=16 -------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.0))
    for i, (B, model) in enumerate([(8.0, "A"), (16.0, "B")]):
        for j, (p, xl) in enumerate(pert):
            panel(axes[i, j], B, model, p)
            axes[i, j].set_xlabel(xl, fontsize=7.5)
        axes[i, 0].set_ylabel(r"realised $\Omega$ (dotted: unperturbed)")
    axes[0, 2].legend(fontsize=6.3, loc="lower right")
    axes[1, 2].legend(fontsize=6.3, loc="lower right")
    fig.suptitle("Realised held-out $\\Omega$ under kernel/circuit perturbations (dashed: universal sensitivity guides)", fontsize=8.5, y=1.0)
    A.savefig(fig, f"fig_e3_robustness{suffix}")
    # ---- all four configurations -----------------------------------------------------------------------
    combos = [(8.0, "B"), (16.0, "B"), (8.0, "A"), (16.0, "A")]
    fig, axes = plt.subplots(4, 3, figsize=(8.6, 9.6))
    for i, (B, model) in enumerate(combos):
        for j, (p, xl) in enumerate(pert):
            panel(axes[i, j], B, model, p)
            if i == 3:
                axes[i, j].set_xlabel(xl, fontsize=7.5)
        axes[i, 0].set_ylabel(r"realised $\Omega$")
    axes[0, 2].legend(fontsize=6.3, loc="lower right")
    A.savefig(fig, f"fig_e3_robustness_all{suffix}")


if __name__ == "__main__":
    main()
