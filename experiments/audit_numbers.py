"""audit_numbers.py -- AUDIT items 3 and 5: recompute from the CSVs (i) the 'best classical / best task-aware' ratios with
best classical = min(cheb_tuned, kaiser_tuned, dpss_tuned, kaiser_ramp, dpss_ramp) and task-aware = min(lp_farconstrained,
pure_opt_complex); (ii) which rows are truly certified (Omega_lp > 1e-5 and |Omega_lp - Omega_exact_r| <= 5% Omega_lp);
(iii) the Chebyshev-specific ratios; (iv) assorted numbers quoted in Sections 5-8.  No heavy compute.  Run from experiments/.
"""
import numpy as np, pandas as pd

pd.set_option("display.width", 250)
d = pd.concat([pd.read_csv("results/exp12_windows.csv"), pd.read_csv("results/exp12_extra.csv")], ignore_index=True)
d = d[d.Omega_val.notna()].drop_duplicates(subset=["N", "B", "g", "model", "m", "window"], keep="last")
CL = ["cheb_tuned", "kaiser_tuned", "dpss_tuned", "kaiser_ramp", "dpss_ramp"]
rows = []
for (N, B, g, model, m), s in d.groupby(["N", "B", "g", "model", "m"]):
    def om(w):
        r = s[s.window == w]; return float(r.Omega_val.iloc[0]) if len(r) else np.nan
    cl = {w: om(w) for w in CL}; best_cl = min(cl, key=lambda w: cl[w] if np.isfinite(cl[w]) else np.inf)
    ta = {w: om(w) for w in ["lp_farconstrained", "pure_opt_complex"]}; best_ta = min(ta, key=lambda w: ta[w] if np.isfinite(ta[w]) else np.inf)
    lp = s[s.window == "lp_farconstrained"]
    Olp = float(lp.Omega_lp.iloc[0]) if len(lp) and np.isfinite(lp.Omega_lp.iloc[0]) else np.nan
    Oex = float(lp.Omega_exact_r.iloc[0]) if len(lp) else np.nan
    fs_ta = float(s[s.window == best_ta].far_share.iloc[0]) if np.isfinite(ta[best_ta]) else np.nan
    certified = bool(np.isfinite(Olp) and Olp > 1e-5 and abs(Olp - Oex) <= 0.05 * Olp)
    rows.append(dict(N=N, B=B, g=g, model=model, m=m, eta=float(s.eta.iloc[0]), best_classical=best_cl, Omega_best_classical=cl[best_cl], Omega_cheb=cl["cheb_tuned"],
                     best_taskaware=best_ta, Omega_taskaware=ta[best_ta], far_share_taskaware=fs_ta, ratio=cl[best_cl] / ta[best_ta], ratio_cheb=cl["cheb_tuned"] / ta[best_ta],
                     Omega_lp=Olp, Omega_exact_r=Oex, lp_rel_gap=(abs(Olp - Oex) / Olp if np.isfinite(Olp) and Olp > 0 else np.nan), certified=certified,
                     window_over_lp=(ta[best_ta] / Olp if np.isfinite(Olp) and Olp > 0 else np.nan)))
R = pd.DataFrame(rows).sort_values(["model", "g", "m", "N", "B"])
print("=== ratios and certification status (all configs) ===")
print(R.to_string(float_format=lambda v: f"{v:.4g}", index=False))
R.to_csv("results/audit_ratios_certification.csv", index=False)
print("\n=== TRULY CERTIFIED rows (Omega_lp > 1e-5 and |Omega_lp - Omega_exact_r| <= 5%) ===")
C = R[R.certified]
print(C[["N", "B", "g", "model", "m", "eta", "Omega_lp", "Omega_exact_r", "lp_rel_gap", "Omega_taskaware", "far_share_taskaware", "window_over_lp"]].to_string(float_format=lambda v: f"{v:.4g}", index=False))
print("\n=== Model B, g=0.1, m=3, eta <= 0.63: ratio best-classical / best task-aware and Chebyshev / best task-aware ===")
S = R[(R.model == "B") & (R.g == 0.1) & (R.m == 3) & (R.eta <= 0.63) & (R.N >= 16)]
print(S[["N", "B", "eta", "best_classical", "Omega_best_classical", "Omega_cheb", "Omega_taskaware", "ratio", "ratio_cheb", "certified"]].to_string(float_format=lambda v: f"{v:.4g}", index=False))
Sc = S[S.Omega_taskaware > 1e-6]
print(f"\nrange of ratio (best classical/task-aware) excluding rows at the 1e-6 floor: {Sc.ratio.min():.2f} .. {Sc.ratio.max():.2f};  Chebyshev/task-aware: {Sc.ratio_cheb.min():.2f} .. {Sc.ratio_cheb.max():.2f}")
print(f"rows where Chebyshev is NOT the best classical taper: {S[S.best_classical != 'cheb_tuned'][['N','B','best_classical']].values.tolist()}")
print(f"certified rows among them: {Sc[Sc.certified][['N','B']].values.tolist()}")

# ---- exp4 / exp5 numbers quoted in the draft
e4 = pd.read_csv("results/exp4_hamiltonians.csv")
print("\n=== Exp 4: means over instances, per (B, model, window), ising / tfim / both ===")
for (B, model, w), s in e4.groupby(["B", "model", "window"]):
    i, t = s[s.family == "ising"], s[s.family == "tfim"]
    print(f"B={B:g} {model} {w:18s} D_tr ising {i.trace_distance.mean():.3g} tfim {t.trace_distance.mean():.3g} both {s.trace_distance.mean():.3g} | cert ising {i.cert_spec.mean():.3g} | Omega_spec {s.Omega_spec.mean():.3g} | p_acc/p_id ising {i.p_acc.mean()/i.p_ideal.mean():.2f}")
e5 = pd.read_csv("results/exp5_qbm.csv")
last = e5[e5["iter"] == 149]
print("\n=== Exp 5: final loss (median over seeds), max grad bias along all trajectories, mean p_acc ===")
for (B, kind, model, w), s in last.groupby(["B", "kind", "model", "window"]):
    traj = e5[(e5.B == B) & (e5.kind == kind) & (e5.model == model) & (e5.window == w)]
    print(f"B={B:g} {kind:5s} {model} {w:18s} final loss med {s.loss.median():.3g} (min {s.loss.min():.3g}, max {s.loss.max():.3g}) | max bias {traj.grad_bias_max.max():.3g} | mean p_acc {traj.p_acc.mean():.4f}")
