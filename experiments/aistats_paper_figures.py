"""Paper figures (round 2), rendered from the stored CSVs.  PDF + PNG in figures/aistats/, fixed palette (aistats_common.C).

  fig_e1_eta_sweep       : Omega vs eta, Model A | Model B | ratios.  FILLED task-aware markers = LP-certified rows (AUDIT criterion:
                           Omega_lp > 1e-5 and |Omega_lp - Omega_exact_r| <= 5 %), OPEN = best found.  Model B also shows the certified
                           N = 16 rows (dashed).  Model A: log-2 line and the certified optima.
  fig_e5_main_2col / _1col: learning figure, one panel per (teacher, eta): loss vs iteration (expected gradients; Model B solid, Model A dotted,
                           exact black, rect grey; median + IQR) and loss vs cumulative evolution time at S = 1000 (Model B).
                           2col = 2 x 4 at 6.75 in width; 1col = 4 x 2 at 3.25 in width (fonts >= 6 pt).  fig_e5_main = the 2col version.
  fig_e3_robustness      : re-rendered with larger legend fonts (aistats_e3_robustness.make_figures).
  fig_e1b_cert_vs_realised: certificate vs realised trace distance at eta = 1.25 for Kaiser, Chebyshev, truncated optimum (W-cap, Q_cap 1.5 and 10)
                           and the full-interval optimum.
Usage: python aistats_paper_figures.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import aistats_common as A

R = A.RES
plt = A.set_style()
N, g = 32, 0.1


def certified(om_lp, om_r):
    return bool(np.isfinite(om_lp) and np.isfinite(om_r) and om_lp > 1e-5 and abs(om_lp - om_r) <= 0.05 * abs(om_lp))


# =========================================================================================== fig_e1_eta_sweep
def _e1_data():
    d = pd.read_csv(f"{R}/e1_eta_sweep.csv")
    tab = pd.read_csv(f"{R}/e1_eta_sweep_table.csv")
    e16 = pd.read_csv(f"{A.HERE}/results/exp12_windows.csv")
    e16 = e16[(e16.N == 16) & (e16.g == 0.1) & (e16.m.isin([3, -1]))]
    cf = {}
    for model in ["A", "B"]:
        for B in sorted(d[d.model == model].B.unique()):
            r = d[(d.model == model) & (d.B == B) & (d.window == "lp_farconstrained")]
            cf[(model, B)] = certified(float(r.Omega_lp.iloc[-1]), float(r.Omega_exact_r.iloc[-1])) if len(r) and pd.notna(r.Omega_lp.iloc[-1]) else False
    return d, tab, e16, cf


def _e1_panel_model(ax, model, tab, e16, cf, fs):
    """Omega vs eta for one model.  Task-aware: filled squares = LP-certified; open squares = best found (Model B, B > 8);
    Model A, B >= 12: open circles = non-converged f-domain local search (not optima), no connecting line."""
    t = tab[tab.model == model].sort_values("eta")
    series = [("rect", "o-"), ("kaiser_tuned", "o-"), ("dpss_tuned", "o-"), ("cheb_tuned", "o-"), ("kaiser_ramp", "o-"), ("cheb_ramp", "d--")]
    for w, mk in series:
        if model == "A" and w in ("dpss_tuned", "kaiser_ramp", "cheb_ramp"):
            continue
        ax.plot(t.eta, np.maximum(t[w].values, 1e-8), mk, color=A.C[w], ms=3.2, lw=1.0 if w == "cheb_ramp" else 1.3, label=A.LBL[w])
    isc = np.array([cf.get((model, B), False) for B in t.B])
    if model == "A":
        conv = t.B.values <= 8  # B >= 12: local f-domain search, not converged
        ax.plot(t.eta[conv], np.maximum(t.taskaware.values[conv], 1e-8), "-", color=A.C["taskaware"], lw=1.6, label="task-aware optimum (LP)")
        ax.plot(t.eta[conv & isc], np.maximum(t.taskaware.values[conv & isc], 1e-8), "s", color=A.C["taskaware"], ms=4.5, label="filled: LP-certified")
        ax.plot(t.eta[~conv], np.maximum(t.taskaware.values[~conv], 1e-8), "o", color=A.C["taskaware"], ms=4.5, mfc="white", label="f-domain search, not converged")
        ax.axhline(np.log(2), color="k", lw=0.8, ls="--"); ax.text(0.045, np.log(2) * 0.72, r"$\log 2$", fontsize=fs)
        s16 = e16[e16.model == "A"]
        Bs = [1.0, 2.0, 4.0, 8.0]
        ta = [float(s16[(s16.B == b) & (s16.window == "lp_farconstrained")].Omega_lp.iloc[0]) for b in Bs]
        ax.plot([b / 12.8 for b in Bs], ta, "s--", color=A.C["taskaware"], ms=4, lw=0.9, alpha=0.9, label="N=16: certified optimum (floor)")
        ax.set_ylim(0.3, 400)
    else:
        ax.plot(t.eta, np.maximum(t.taskaware.values, 1e-8), "-", color=A.C["taskaware"], lw=1.6, label="task-aware optimum (LP / best found)")
        ax.plot(t.eta[isc], np.maximum(t.taskaware.values[isc], 1e-8), "s", color=A.C["taskaware"], ms=4.5, label="filled: LP-certified")
        ax.plot(t.eta[~isc], np.maximum(t.taskaware.values[~isc], 1e-8), "s", color=A.C["taskaware"], ms=4.5, mfc="white", label="open: best found")
        s16 = e16[e16.model == "B"]
        Bs = [1.0, 2.0, 4.0, 8.0]
        ta = [float(s16[(s16.B == b) & (s16.window == "lp_farconstrained")].Omega_lp.iloc[0]) for b in Bs]
        ch = [float(s16[(s16.B == b) & (s16.window == "cheb_tuned")].Omega_val.iloc[0]) for b in Bs]
        eta16 = [b / 12.8 for b in Bs]
        ax.plot(eta16, ch, "d--", color=A.C["cheb_tuned"], ms=3.5, lw=0.9, alpha=0.8, label="N=16: Chebyshev (tuned)")
        ax.plot(eta16, ta, "s--", color=A.C["taskaware"], ms=4, lw=0.9, alpha=0.9, label="N=16: certified optimum (LP value)")
        ax.set_ylim(3e-8, 60)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"temperature per bin $\eta=\beta h$", fontsize=fs); ax.set_ylabel(r"held-out $\Omega$", fontsize=fs)
    ax.set_title(f"Model {model} ({'frozen' if model == 'A' else 'extended, m=3'} decoding), N=32, g=0.1", fontsize=fs + 0.5)
    ax.tick_params(labelsize=fs - 0.5)
    ax2 = ax.secondary_xaxis("top", functions=(lambda e: e * 25.6, lambda b: b / 25.6)); ax2.set_xlabel(r"$B=\beta\,\Delta E$ (N=32)", fontsize=fs - 0.5); ax2.tick_params(labelsize=fs - 0.5)


def _e1_panel_ratio(ax, tab, e16, fs):
    t = tab[tab.model == "B"].sort_values("eta")
    ax.plot(t.eta, t.ratio_kaiser_over_taskaware, "o-", color=A.C["kaiser_tuned"], ms=3.2, lw=1.2, label="Kaiser / task-aware")
    ax.plot(t.eta, t.ratio_cheb_over_taskaware, "o-", color=A.C["cheb_tuned"], ms=3.2, lw=1.2, label="Chebyshev / task-aware")
    ax.plot(t.eta, t.ratio_bestclassical_over_taskaware, "k--", lw=1.0, label="best classical (any) / task-aware")
    ax.plot(t.eta, t.ratio_bestfeasibleclassical_over_taskaware, "k-", lw=1.0, label="best classical, far share <= 1.5e-3")
    e16b = e16[e16.model == "B"]
    r16 = []
    for b in [1.0, 2.0, 4.0, 8.0]:
        s_ = e16b[e16b.B == b]
        cl = min(float(s_[s_.window == w].Omega_val.iloc[0]) for w in ["kaiser_tuned", "dpss_tuned", "cheb_tuned", "kaiser_ramp", "dpss_ramp"])
        ta = min(float(s_[s_.window == "lp_farconstrained"].Omega_val.iloc[0]), float(s_[s_.window == "pure_opt_complex"].Omega_val.iloc[0]))
        r16.append(cl / ta)
    ax.plot([b / 12.8 for b in [1.0, 2.0, 4.0, 8.0]], r16, "s:", color="#444444", ms=4, lw=0.9, label="N=16 (certified): best classical / task-aware")
    ax.axhline(1, color="#7a7a7a", lw=0.7)
    ax.set_ylim(0.4, 2000)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$\eta$", fontsize=fs); ax.set_ylabel(r"ratio of $\Omega$", fontsize=fs)
    ax.set_title("Model B: classical / task-aware", fontsize=fs + 0.5); ax.tick_params(labelsize=fs - 0.5)


def fig_e1():
    """Single-column version (3.25 in wide, three stacked panels, fonts >= 7 pt) = fig_e1_eta_sweep; wide version = fig_e1_eta_sweep_wide."""
    d, tab, e16, cf = _e1_data()
    fs = 7.5
    fig = plt.figure(figsize=(3.25, 9.2))
    axes = [fig.add_axes([0.18, 0.755, 0.79, 0.20]), fig.add_axes([0.18, 0.425, 0.79, 0.20]), fig.add_axes([0.18, 0.04, 0.79, 0.18])]
    _e1_panel_model(axes[0], "A", tab, e16, cf, fs)
    axes[0].legend(fontsize=6.6, loc="upper left", ncol=1, handlelength=1.5, borderaxespad=0.3)
    _e1_panel_model(axes[1], "B", tab, e16, cf, fs)
    axes[1].legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, handlelength=1.5, columnspacing=0.9, borderaxespad=0)
    _e1_panel_ratio(axes[2], tab, e16, fs)
    axes[2].legend(fontsize=6.6, loc="upper left", handlelength=1.5, borderaxespad=0.3)
    fig.savefig(f"{A.FIG}/fig_e1_eta_sweep.pdf", bbox_inches="tight"); fig.savefig(f"{A.FIG}/fig_e1_eta_sweep.png", dpi=220, bbox_inches="tight")
    plt.close(fig); print("saved figure fig_e1_eta_sweep")
    # wide variant (double column)
    fs = 7.5
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.4), gridspec_kw={"width_ratios": [1.15, 1.25, 0.85]})
    _e1_panel_model(axes[0], "A", tab, e16, cf, fs); axes[0].legend(fontsize=6.6, loc="upper left", bbox_to_anchor=(-0.02, -0.26), ncol=1, borderaxespad=0, handlelength=1.5)
    _e1_panel_model(axes[1], "B", tab, e16, cf, fs); axes[1].legend(fontsize=6.6, loc="upper left", bbox_to_anchor=(-0.02, -0.26), ncol=2, borderaxespad=0, columnspacing=0.8, handlelength=1.5)
    _e1_panel_ratio(axes[2], tab, e16, fs); axes[2].legend(fontsize=6.6, loc="upper left", bbox_to_anchor=(-0.02, -0.26), ncol=1, borderaxespad=0, handlelength=1.5)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.40, wspace=0.30)
    fig.savefig(f"{A.FIG}/fig_e1_eta_sweep_wide.pdf", bbox_inches="tight"); fig.savefig(f"{A.FIG}/fig_e1_eta_sweep_wide.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("saved figure fig_e1_eta_sweep_wide")


# =========================================================================================== fig_e5_main (1col / 2col)
def fig_e5(layout):
    d = pd.read_csv(f"{R}/e5_learning.csv")
    panels = [(k, B) for k in ["ising", "tfim"] for B in sorted(d.B.unique())]
    order = ["exact", "rect", "kaiser_tuned", "cheb_tuned", "kaiser_ramp", "pure_opt_complex"]
    floor = 1e-9
    S_main = 1000

    def curves(sub, w, col, model):
        r = sub[(sub.window == w) & ((sub.model == model) | (w == "exact"))]
        if len(r) == 0:
            return None, None
        piv = r.pivot_table(index="seed", columns="iter", values=col)
        return piv.columns.values, piv.values

    def med_iqr(ax, x, Y, color, label, ls="-", lw=1.3):
        ax.plot(x, np.median(Y, axis=0), ls, color=color, lw=lw, label=label)
        ax.fill_between(x, np.percentile(Y, 25, axis=0), np.percentile(Y, 75, axis=0), color=color, alpha=0.15, lw=0)

    if layout == "2col":
        fig, axes = plt.subplots(2, 4, figsize=(6.75, 3.9)); fs, lfs = 7, 5.4
        ax_it = {j: axes[0, j] for j in range(4)}; ax_ct = {j: axes[1, j] for j in range(4)}
    else:
        fig, axes = plt.subplots(4, 2, figsize=(3.25, 6.9)); fs, lfs = 6.2, 5.0
        ax_it = {j: axes[j, 0] for j in range(4)}; ax_ct = {j: axes[j, 1] for j in range(4)}
    for j, (kind, B) in enumerate(panels):
        eta = B / (N * (1 - 2 * g))
        sub = d[(d.kind == kind) & (d.B == B) & (d.shots == 0)]
        for w in order:
            for model, ls in [("B", "-"), ("A", ":")]:
                if w == "exact" and model == "A":
                    continue
                it, Lo = curves(sub, w, "loss", model)
                if Lo is None:
                    continue
                suffix = "" if model == "B" or w == "exact" else (" [Model A]" if layout == "2col" else " [A]")
                med_iqr(ax_it[j], it, np.maximum(Lo, floor), A.C[w], A.LBL[w] + suffix, ls=ls, lw=1.4 if ls == "-" else 1.1)
        sub = d[(d.kind == kind) & (d.B == B) & (d.shots == S_main)]
        for w in order:
            it, Lo = curves(sub, w, "loss", "B")
            if Lo is None:
                continue
            _, ct = curves(sub, w, "cum_evolution_time", "B")
            ctm = np.median(ct, axis=0); mask = ctm > 0
            med_iqr(ax_ct[j], ctm[mask], np.maximum(Lo[:, mask], floor), A.C[w], A.LBL[w])
        ttl = f"{'Ising n=6' if kind == 'ising' else 'TFIM n=4'}, $\\eta$={eta:.3g}"
        ax_it[j].set_yscale("log"); ax_ct[j].set_yscale("log"); ax_ct[j].set_xscale("log")
        sep = "\n"
        ax_it[j].set_title(ttl + sep + "(expected gradients)", fontsize=fs); ax_ct[j].set_title(ttl + sep + f"(S={S_main}, Model B)", fontsize=fs)
        ax_it[j].set_xlabel("iteration", fontsize=fs); ax_ct[j].set_xlabel("cumulative evolution time", fontsize=fs)
        for ax in (ax_it[j], ax_ct[j]):
            ax.tick_params(labelsize=fs - 0.5)
            ax.set_ylabel(r"$S(\eta\,\Vert\,\rho_\theta)$", fontsize=fs)
    h0, l0 = ax_it[0].get_legend_handles_labels(); h1, l1 = ax_ct[0].get_legend_handles_labels()
    if layout == "2col":
        fig.legend(h0, l0, loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=6, fontsize=lfs, title="top: solid = Model B (extended decoding), dotted = Model A (frozen decoding); bottom: Model B, S=1000 accepted samples per gradient", title_fontsize=lfs + 0.3)
    else:
        fig.legend(h0, l0, loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=2, fontsize=lfs, title="left: solid = Model B, dotted = Model A; right: Model B, S=1000 per gradient", title_fontsize=lfs + 0.3)
    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    for ext, kw in [("pdf", {}), ("png", {"dpi": 220})]:
        fig.savefig(f"{A.FIG}/fig_e5_main_{layout}.{ext}", bbox_inches="tight", **kw)
        if layout == "2col":
            fig.savefig(f"{A.FIG}/fig_e5_main.{ext}", bbox_inches="tight", **kw)
    plt.close(fig); print("saved figure fig_e5_main_" + layout)


# =========================================================================================== fig_e1b_cert_vs_realised
def fig_e1b_cert():
    w10 = pd.read_csv(f"{R}/e1b_truncated_windows.csv"); i10 = pd.read_csv(f"{R}/e1b_truncated_instances.csv")
    w15 = pd.read_csv(f"{R}/e1b_truncated_windows_Qcap1.5.csv"); i15 = pd.read_csv(f"{R}/e1b_truncated_instances_Qcap1.5.csv")
    c = 10.0
    items = [("Kaiser\n(tuned)", w10, i10, "kaiser_tuned", A.C["kaiser_tuned"]), ("Cheby-\nshev", w10, i10, "cheb_tuned", A.C["cheb_tuned"]),
             ("trunc.\n$Q_{cap}$=1.5", w15, i15, "trunc_opt", A.C["trunc_opt"]), ("trunc.\n$Q_{cap}$=10", w10, i10, "trunc_opt", A.C["trunc_opt"]),
             ("full-\ninterval", w10, i10, "full_opt", A.C["pure_opt_complex"])]
    fig, ax = plt.subplots(1, 1, figsize=(3.25, 3.3))
    for k, (lab, w, i, wn, col) in enumerate(items):
        r = w[(w.N == 32) & (w.B == 32.0) & (w.window == wn)].iloc[-1]
        ii = i[(i.N == 32) & (i.B == 32.0) & (i.window == wn)].trace_distance.values
        cert = float(r.cert_trunc_max)  # max form of Cor. cor:app-recipe with E_0^+ = Emin + 0.02 range (valid certificate)
        ax.bar(k - 0.2, cert, width=0.38, color=col, alpha=0.85, label="truncated certificate (max form, n=8, c=10)" if k == 0 else None)
        ax.bar(k + 0.2, min(r.cert_full, 1.0), width=0.38, color="none", edgecolor=col, hatch="///", lw=0.8, label="full-interval certificate tanh($\\Omega$/4)" if k == 0 else None)
        ax.plot(np.full(len(ii), k - 0.2) + np.random.default_rng(1).uniform(-0.1, 0.1, len(ii)), ii, "o", ms=2.2, color="k", alpha=0.55, label="realised $D_{tr}$, 30 Ising n=8 instances" if k == 0 else None)
    ax.set_yscale("log"); ax.set_ylim(1e-6, 2)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([it[0] for it in items], fontsize=7)
    ax.set_xlabel("trunc. = truncated-objective optimum (W-cap)", fontsize=6.5)
    ax.set_ylabel("trace distance", fontsize=7.5); ax.tick_params(labelsize=7)
    ax.set_title(r"$\eta=1.25$ (N=32, B=32, Model B): certificate vs realised $D_{tr}$", fontsize=7.5)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=1, borderaxespad=0)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.9, bottom=0.42)
    fig.savefig(f"{A.FIG}/fig_e1b_cert_vs_realised.pdf", bbox_inches="tight"); fig.savefig(f"{A.FIG}/fig_e1b_cert_vs_realised.png", dpi=220, bbox_inches="tight")
    plt.close(fig); print("saved figure fig_e1b_cert_vs_realised")


if __name__ == "__main__":
    fig_e1()
    fig_e5("2col"); fig_e5("1col")
    fig_e1b_cert()
    import aistats_e3_robustness as E3
    E3.make_figures(pd.read_csv(f"{R}/e3_robustness_agg.csv"))
