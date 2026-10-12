"""Build LaTeX tables from results CSVs for Draft v0.2 (written to ../tables/)."""
import os, numpy as np, pandas as pd

os.makedirs("../tables", exist_ok=True)


def fmt(x, digits=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    if abs(x) >= 0.01:
        return f"{x:.{digits}g}"
    return f"{x:.2e}".replace("e-0", "e-").replace("e+0", "e+")


def main_table():
    d = pd.read_csv("results/exp12_windows.csv")
    x = pd.read_csv("results/exp12_extra.csv") if os.path.exists("results/exp12_extra.csv") else None
    if x is not None:
        d = pd.concat([d, x], ignore_index=True)
    d = d[(d.g == 0.1) & (d.m.isin([3, -1])) & d.Omega_val.notna()]
    d = d.drop_duplicates(subset=["N", "B", "model", "m", "window"], keep="last")
    d = d[d.N >= 16]
    cols = [("kaiser_tuned", "Kaiser"), ("dpss_tuned", "DPSS"), ("kaiser_ramp", "Kaiser+ramp"), ("dpss_ramp", "DPSS+ramp")]
    out_rows = []
    for model in ["A", "B"]:
        dd = d[d.model == model]
        lines = [r"\begin{tabular}{@{}rrr" + "r" * len(cols) + r"rrr@{}}", r"\toprule",
                 r"$N$ & $B$ & $\eta$ & " + " & ".join(c[1] for c in cols) + r" & best task-aware & $q_{\min}$ & LP lower bd.\\", r"\midrule"]
        for (N, B), s in dd.groupby(["N", "B"]):
            eta = s.eta.iloc[0]
            vals = []
            for w, _ in cols:
                r = s[s.window == w]
                vals.append(fmt(float(r.Omega_val.iloc[0])) if len(r) else "--")
            ta = s[s.window.isin(["lp_farconstrained", "pure_opt_complex"])]
            if len(ta):
                k = ta.Omega_val.idxmin(); best = float(ta.loc[k, "Omega_val"]); qmin = fmt(float(ta.loc[k, "qmin_val"]), 3)
            else:
                best, qmin = np.nan, "--"
            r = s[s.window == "lp_farconstrained"]
            lb = "--"
            if len(r) and np.isfinite(r.Omega_lp.iloc[0]) and r.Omega_lp.iloc[0] > 1e-5 and abs(r.Omega_lp.iloc[0] - r.Omega_exact_r.iloc[0]) <= max(1e-3, 0.05 * r.Omega_lp.iloc[0]):
                lb = fmt(float(r.Omega_lp.iloc[0]))
            lines.append(f"{N} & {B:g} & {eta:.3f} & " + " & ".join(vals) + f" & {fmt(best)} & {qmin} & {lb}" + r"\\")
            cl = s[s.window.isin(["kaiser_tuned", "kaiser_ramp", "dpss_tuned", "dpss_ramp", "cheb_tuned", "gauss_tuned"])].Omega_val.min()
            out_rows.append({"model": model, "N": N, "B": B, "eta": eta, "best_classical": cl, "best_taskaware": best, "ratio": cl / best if best > 0 else np.nan})
        lines += [r"\bottomrule", r"\end{tabular}"]
        open(f"../tables/exp12_model{model}.tex", "w").write("\n".join(lines))
    r = pd.DataFrame(out_rows); r.to_csv("../tables/exp12_ratio.csv", index=False)
    return r


def ablation_tables():
    d = pd.read_csv("results/exp12_windows.csv")
    d = d[d.Omega_val.notna()]
    # guard band ablation at N=32, B=8
    s = d[(d.N == 32) & (d.B == 8.0)]
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule", r"model & $g$ / $m$ & accepted bins & gauge factor & Kaiser & Kaiser+ramp & LP optimum ($q_{\min}$)\\", r"\midrule"]
    for (model, g, m), t in s.groupby(["model", "g", "m"]):
        def get(w, col="Omega_val"):
            r = t[t.window == w]
            return float(r[col].iloc[0]) if len(r) else np.nan
        lab = f"$g={g:g}$" + (f", $m={m}$" if model == "B" else "")
        lines.append(f"{model} & {lab} & {int(t.jlo.iloc[0])}--{int(t.jhi.iloc[0])} & {t.gauge_factor.iloc[0]:.3f} & {fmt(get('kaiser_tuned'))} & {fmt(get('kaiser_ramp'))} & {fmt(get('lp_farconstrained'))} ({fmt(get('lp_farconstrained','qmin_val'),3)})" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open("../tables/ablation_geometry.tex", "w").write("\n".join(lines))


def exp4_table():
    if not os.path.exists("results/exp4_hamiltonians.csv"):
        return
    d = pd.read_csv("results/exp4_hamiltonians.csv")
    lines = [r"\begin{tabular}{@{}rllrrrrrr@{}}", r"\toprule",
             r"$B$ & model & window & family & $D_{\rm tr}$ (mean) & $D_{\rm tr}$ (max) & cert.\ $\tanh(\Omega_{\rm spec}/4)$ & $p_{\rm acc}/p_{\rm id}$ & guard rej.\\", r"\midrule"]
    for (B, model, fam, w), s in d.groupby(["B", "model", "family", "window"]):
        if fam != "ising":
            continue
        lines.append(f"{B:g} & {model} & {w.replace('_', ' ')} & {fam} & {fmt(s.trace_distance.mean())} & {fmt(s.trace_distance.max())} & {fmt(s.cert_spec.mean())} & {s.p_acc.mean()/s.p_ideal.mean():.2f} & {fmt(s.guard_reject.mean())}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open("../tables/exp4.tex", "w").write("\n".join(lines))


def exp5_table():
    if not os.path.exists("results/exp5_qbm.csv"):
        return
    d = pd.read_csv("results/exp5_qbm.csv")
    last = d[d["iter"] == d["iter"].max()]
    lines = [r"\begin{tabular}{@{}rlllrrrr@{}}", r"\toprule",
             r"$B$ & teacher & model & window & final loss (median) & final max obs.\ err & max grad.\ bias & mean $p_{\rm acc}$\\", r"\midrule"]
    for (B, kind, model, w), s in last.groupby(["B", "kind", "model", "window"]):
        traj = d[(d.B == B) & (d.kind == kind) & (d.model == model) & (d.window == w)]
        lines.append(f"{B:g} & {kind} & {model} & {w.replace('_',' ')} & {fmt(max(s.loss.median(), 0))} & {fmt(s.obs_err_max.median())} & {fmt(traj.grad_bias_max.max())} & {traj.p_acc.mean():.3f}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open("../tables/exp5.tex", "w").write("\n".join(lines))


def exp3_table():
    if not os.path.exists("results/exp3_scaling.csv"):
        return
    d = pd.read_csv("results/exp3_scaling.csv")
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule", r"slice & $N$ & $B$ & $\eta$ & Kaiser & Kaiser+ramp & optimum (LP/best found)\\", r"\midrule"]
    for (sl, N, B), s in d.groupby(["slice", "N", "B"]):
        def get(w):
            r = s[s.window == w]
            return float(r.Omega_val.iloc[0]) if len(r) else np.nan
        lines.append(f"{sl} & {N} & {B:g} & {s.eta.iloc[0]:.3f} & {fmt(get('kaiser_tuned'))} & {fmt(get('kaiser_ramp'))} & {fmt(min(get('optimum'), get('kaiser_tuned'), get('kaiser_ramp')))}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open("../tables/exp3.tex", "w").write("\n".join(lines))


if __name__ == "__main__":
    r = main_table(); print(r.to_string())
    ablation_tables(); exp3_table(); exp4_table(); exp5_table()
    print("tables written")
