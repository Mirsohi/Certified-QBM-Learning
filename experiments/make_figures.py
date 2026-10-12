"""Figures for Draft v0.2 (matplotlib, vector PDF + PNG). Fixed categorical order, single axes, no rainbow."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import taqpe as T
from exp12_windows import make_setup

os.makedirs("figures", exist_ok=True)
C = {"kaiser_tuned": "#2a78d6", "kaiser_ramp": "#eb6834", "lp_farconstrained": "#1baf7a", "pure_opt_complex": "#008300",
     "dpss_tuned": "#eda100", "rect": "#7a7a7a", "lp_unconstrained": "#e87ba4", "exact": "#000000", "dpss_ramp": "#b05bd6"}
LBL = {"kaiser_tuned": "Kaiser (tuned)", "kaiser_ramp": "Kaiser + ramp (tuned)", "lp_farconstrained": "certified optimum (LP)",
       "pure_opt_complex": "best pure (f-domain)", "dpss_tuned": "DPSS (tuned)", "rect": "rectangular",
       "lp_unconstrained": "LP w/o leakage constraint", "exact": "exact Gibbs", "dpss_ramp": "DPSS + ramp"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figures/{name}.pdf"); fig.savefig(f"figures/{name}.png", dpi=200)
    plt.close(fig)
    print("saved", name)


def load_window(key, name):
    p = f"results/windows/{key}__{name}.npy"
    return np.load(p) if os.path.exists(p) else None


# ---------------------------------------------------------------- Fig 1: q(E) profiles, Model A vs B
def fig_profiles(N=32, B=8.0, g=0.1):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    for ax, (model, m, title) in zip(axes, [("A", 0, "Model A (frozen decoding)"), ("B", 3, "Model B (extended decoding, m=3)")]):
        S = make_setup(N, B, g, model, m)
        key = f"N{N}_B{B}_g{g}_{model}{m if model=='B' else ''}"
        E = S.val_grid(32)
        for name in ["kaiser_tuned", "kaiser_ramp", "lp_farconstrained"]:
            f = load_window(key, name)
            if f is None:
                continue
            lq = T.logq_pure(f, E, S)
            ax.plot(E, np.exp(lq), color=C[name], lw=1.6, label=f"{LBL[name]}  (Ω={T.omega(lq):.3g})")
        ax.set_yscale("log"); ax.set_xlabel("true energy $E$ (enclosure [0,1])"); ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("distortion $q(E)$ (acceptance / ideal)")
    save(fig, "fig1_q_profiles")


# ---------------------------------------------------------------- Fig 2: Omega vs eta across the grid (Model B), small multiples by N
def fig_grid():
    d = pd.read_csv("results/exp12_windows.csv")
    if os.path.exists("results/exp12_extra.csv"):
        d = pd.concat([d, pd.read_csv("results/exp12_extra.csv")], ignore_index=True)
    d = d[(d.g == 0.1) & (d.m.isin([3, -1])) & (d.N >= 16) & d.Omega_val.notna()]
    d = d.drop_duplicates(subset=["N", "B", "model", "m", "window"], keep="last")
    for model in ["B", "A"]:
        dd = d[d.model == model]
        Ns = [N for N in sorted(dd.N.unique()) if (dd.N == N).sum() >= 6]
        fig, axes = plt.subplots(1, len(Ns), figsize=(2.6 * len(Ns) + 1, 2.9), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, N in zip(axes, Ns):
            s = dd[dd.N == N].sort_values("B")
            for name, lab in [("kaiser_tuned", LBL["kaiser_tuned"]), ("dpss_tuned", LBL["dpss_tuned"]), ("cheb_tuned", "Dolph-Chebyshev (tuned)"),
                              ("kaiser_ramp", LBL["kaiser_ramp"]), ("pure_opt_complex", LBL["pure_opt_complex"]), ("lp_farconstrained", LBL["lp_farconstrained"])]:
                r = s[s.window == name].sort_values("eta")
                if len(r) == 0:
                    continue
                ax.plot(r.eta, r.Omega_val, "o-", color=C.get(name, "#8c4a1e"), ms=4, lw=1.4, label=lab)
            ax.set_yscale("log"); ax.set_xscale("log"); ax.set_title(f"Model {model}, N={N}, g=0.1", fontsize=9); ax.set_xlabel(r"$\eta=\beta h$")
        axes[0].set_ylabel(r"$\Omega$ (held-out, refined)")
        axes[-1].legend(fontsize=6, loc="lower right")
        save(fig, f"fig2_grid_model{model}")


# ---------------------------------------------------------------- Fig 3: Pareto frontier
def fig_pareto():
    if not os.path.exists("results/exp1_pareto.csv"):
        return
    d = pd.read_csv("results/exp1_pareto.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, B in zip(axes, [4.0, 8.0]):
        for model, mk in [("A", "s"), ("B", "o")]:
            s = d[(d.B == B) & (d.model == model)]
            lp = s[(s.window == "lp_farconstrained") & s.Omega_val.notna()].sort_values("qmin_val")
            ax.plot(lp.qmin_val, lp.Omega_val, "-" + mk, color=C["lp_farconstrained"], ms=4, lw=1.4,
                    label=f"LP frontier, model {model}", alpha=1.0 if model == "B" else 0.55)
            ks = s[s.window == "kaiser_sweep"]
            ax.plot(ks.qmin_val, ks.Omega_val, mk, color=C["kaiser_tuned"], ms=3, alpha=1.0 if model == "B" else 0.45, label=f"Kaiser family, model {model}")
            kr = s[s.window == "kaiser_ramp"]
            ax.plot(kr.qmin_val, kr.Omega_val, mk, color=C["kaiser_ramp"], ms=6, label=f"Kaiser+ramp, model {model}", alpha=1.0 if model == "B" else 0.55)
        ax.set_yscale("log"); ax.set_xlabel(r"worst-case relative throughput $q_{\min}$"); ax.set_title(f"N=32, B={B:g}, g=0.1", fontsize=9)
    axes[0].set_ylabel(r"$\Omega$"); axes[1].legend(fontsize=6, loc="upper left")
    save(fig, "fig3_pareto")


# ---------------------------------------------------------------- Fig 4: scaling
def fig_scaling():
    if not os.path.exists("results/exp3_scaling.csv"):
        return
    d = pd.read_csv("results/exp3_scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, sl, title in zip(axes, ["fixedB8", "fixedeta0.25"], ["fixed $B=8$", r"fixed $\eta=0.25$ ($B=0.2N$)"]):
        s = d[d["slice"] == sl]
        for name, lab in [("kaiser_tuned", LBL["kaiser_tuned"]), ("kaiser_ramp", LBL["kaiser_ramp"]), ("optimum", "certified / best-found optimum")]:
            r = s[s.window == name].sort_values("N")
            ax.plot(r.N, r.Omega_val, "o-", color=C.get(name, C["lp_farconstrained"]), ms=4, lw=1.4, label=lab)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("$N$"); ax.set_title(title, fontsize=9)
    axes[0].set_ylabel(r"$\Omega$"); axes[0].legend(fontsize=6.5)
    save(fig, "fig4_scaling")


# ---------------------------------------------------------------- Fig 5: kernel structure
def fig_kernel(N=32, B=8.0, g=0.1, suffix=""):
    S = make_setup(N, B, g, "B", 3)
    key = f"N{N}_B{B}_g{g}_B3"
    fo, fk, fr = load_window(key, "lp_farconstrained"), load_window(key, "kaiser_tuned"), load_window(key, "cheb_tuned")
    if fo is None:
        fo = load_window(key, "pure_opt_complex")
    if fo is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.7))
    E0 = 0.5
    x0 = S.phi(E0) * N
    j = np.arange(N)
    for f, name, lab in [(fk, "kaiser_tuned", LBL["kaiser_tuned"]), (fr, "dpss_tuned", "Dolph-Chebyshev (tuned)"), (fo, "lp_farconstrained", "task-aware optimum")]:
        K = T.kernel_pure(f, np.array([E0]), S)[:, 0]
        axes[0].plot(j - x0, K, "o-", ms=3, lw=1.2, color=C[name], label=lab)
    axes[0].set_yscale("log"); axes[0].set_ylim(1e-12, 1.5); axes[0].set_xlim(-12, 12)
    axes[0].set_xlabel(r"decoded bin offset $j - N\phi(E)$ (bins)"); axes[0].set_ylabel("kernel $K(j\\mid E=0.5)$"); axes[0].legend(fontsize=6.5)
    t = np.arange(N)
    axes[1].plot(t, np.abs(fk), "-", color=C["kaiser_tuned"], lw=1.4, label="|Kaiser|")
    axes[1].plot(t, np.abs(fo), "-", color=C["lp_farconstrained"], lw=1.4, label="|optimum| (late factor)")
    axes[1].plot(t, np.abs(np.conj(fo[::-1])), "--", color=C["lp_farconstrained"], lw=1.0, label="|optimum| (early factor)")
    axes[1].set_xlabel("control index $t$"); axes[1].set_ylabel("$|f_t|$"); axes[1].legend(fontsize=6.5)
    inc = np.angle(fo[1:] * np.conj(fo[:-1])) / (2 * np.pi) * N
    axes[2].plot(t[1:], inc, "o-", ms=3, lw=1.2, color=C["lp_farconstrained"])
    axes[2].set_xlabel("control index $t$"); axes[2].set_ylabel("local frequency (bins)\n$N\\,\\arg(f_{t}\\bar f_{t-1})/2\\pi$")
    axes[1].set_title(f"N={N}, B={B:g}, g=0.1, Model B", fontsize=9)
    save(fig, "fig5_kernel_structure" + suffix)


# ---------------------------------------------------------------- Fig 6: Exp 4
def fig_hamiltonians():
    if not os.path.exists("results/exp4_hamiltonians.csv"):
        return
    d = pd.read_csv("results/exp4_hamiltonians.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, model in zip(axes, ["B", "A"]):
        s = d[(d.model == model) & (d.B == 8.0)]
        for name in ["rect", "kaiser_tuned", "kaiser_ramp", "lp_farconstrained"]:
            r = s[s.window == name]
            if len(r) == 0:
                continue
            for fam, mk in [("ising", "o"), ("tfim", "^")]:
                rr = r[r.family == fam]
                ax.plot(rr.cert_spec, rr.trace_distance, mk, ms=4, color=C[name], alpha=0.75,
                        label=f"{LBL[name]} ({fam})" if True else None)
        lim = [1e-6, 1]
        ax.plot(lim, lim, "k-", lw=0.8); ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"certificate $\tanh(\Omega_{\rm spec}/4)$"); ax.set_title(f"Model {model}, $B=8$", fontsize=9)
    axes[0].set_ylabel("realised trace distance"); axes[1].legend(fontsize=5.5, loc="lower right", ncol=1)
    save(fig, "fig6_hamiltonians")


# ---------------------------------------------------------------- Fig 7: Exp 5
def fig_qbm():
    if not os.path.exists("results/exp5_qbm.csv"):
        return
    d = pd.read_csv("results/exp5_qbm.csv")
    d = d[d.B == 8.0]
    for kind in d.kind.unique():
        s = d[d.kind == kind]
        fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8))
        for model, ls in [("B", "-"), ("A", ":")]:
            ss = s[s.model == model]
            for name in ["exact", "rect", "kaiser_tuned", "kaiser_ramp", "lp_farconstrained"]:
                r = ss[ss.window == name]
                if len(r) == 0:
                    continue
                g_ = r.groupby("iter").agg(loss=("loss", "median"), bias=("grad_bias_max", "median"), ct=("cum_evolution_time", "median"), obs=("obs_err_max", "median")).reset_index()
                lab = f"{LBL[name]}" + ("" if model == "B" else " [A]")
                axes[0].plot(g_["iter"], g_.loss, ls, color=C[name], lw=1.3, label=lab)
                axes[1].plot(g_["iter"], g_.bias, ls, color=C[name], lw=1.3)
                if name != "exact":
                    axes[2].plot(g_.ct, g_.loss, ls, color=C[name], lw=1.3)
        axes[0].set_yscale("log"); axes[0].set_xlabel("iteration"); axes[0].set_ylabel(r"$S(\eta\Vert\rho_\theta)$ (median over seeds)")
        axes[1].set_yscale("log"); axes[1].set_xlabel("iteration"); axes[1].set_ylabel("max systematic gradient bias")
        axes[2].set_yscale("log"); axes[2].set_xscale("log"); axes[2].set_xlabel("cumulative simulated evolution time"); axes[2].set_ylabel("loss")
        axes[0].legend(fontsize=5.5)
        fig.suptitle(f"QBM teacher-student ({kind}), N=32, B=8", fontsize=9, y=1.02)
        save(fig, f"fig7_qbm_{kind}")


if __name__ == "__main__":
    for fn in [fig_profiles, fig_grid, fig_pareto, fig_scaling, fig_kernel, lambda: fig_kernel(32, 16.0, 0.1, "_B16"), fig_hamiltonians, fig_qbm]:
        try:
            fn()
        except Exception as e:
            print("skipped", fn.__name__, "->", repr(e)[:120])
