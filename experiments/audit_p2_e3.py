"""audit_p2_e3.py -- Phase 2, item 1(g): Proposition prop:app-universal vs the E3 aggregates.
Floor: Omega' ~ eps e^B/(N q_min (1-e^-eta)) (Model B); phase: Omega' ~ eps N eta; amplitude (E3 convention xi_t ~ CN(0,1),
||xi||^2 ~ N): per-bin floor ~ eps^2  =>  Omega' ~ eps^2 e^B/(q_min (1-e^-eta)).  Also the numbers quoted in main.tex Sec 4.2.
Run from experiments/.
"""
import numpy as np, pandas as pd
agg = pd.read_csv("results/aistats/e3_robustness_agg.csv")
N = 32
print("Model B: observed Omega (mean) vs universal formulas, at eps where the formula is in the linear regime (<= 0.1) and above the unperturbed Omega")
rows = []
for B in (8.0, 16.0):
    eta = B / (N * 0.8)
    for w in ["kaiser_tuned", "cheb_tuned", "kaiser_ramp", "pure_opt_complex"]:
        s = agg[(agg.B == B) & (agg.model == "B") & (agg.window == w)]
        if not len(s):
            continue
        q_min = float(s.qmin_mean.iloc[0]); Om0 = float(s[(s.perturbation == "floor")].sort_values("eps").Omega_mean.iloc[0])
        for pert in ("floor", "phase", "noise"):
            ss = s[s.perturbation == pert].sort_values("eps")
            for _, r in ss.iterrows():
                eps = r.eps
                if pert == "floor":
                    pred = eps * np.exp(B) / (N * q_min * (1 - np.exp(-eta)))
                elif pert == "phase":
                    pred = eps * N * eta
                else:
                    pred = eps ** 2 * np.exp(B) / (q_min * (1 - np.exp(-eta)))
                if 5 * Om0 < pred <= 0.1 or (pert == "noise" and 5 * Om0 < pred <= 1.0):
                    rows.append(dict(B=B, window=w, pert=pert, eps=eps, observed=r.Omega_mean, predicted=pred, ratio=r.Omega_mean / pred))
R = pd.DataFrame(rows)
print(R.to_string(float_format=lambda v: f"{v:.3g}", index=False))
for pert in ("floor", "phase", "noise"):
    s = R[R.pert == pert]
    print(f"   {pert}: observed/predicted in [{s.ratio.min():.2f}, {s.ratio.max():.2f}] over {len(s)} (window, eps) pairs")
# main-text numbers (Sec 4.2)
b16 = agg[(agg.B == 16.0) & (agg.model == "B")]
print("\nmain.tex Sec 4.2 numbers, B=16 Model B:")
for w in ["kaiser_tuned", "cheb_tuned", "kaiser_ramp", "pure_opt_complex"]:
    s = b16[b16.window == w]
    fl = float(s[(s.perturbation == "floor") & ((np.abs(np.log10(s.eps)+8)<0.05))].Omega_mean.iloc[0]); ph = float(s[(s.perturbation == "phase") & ((np.abs(np.log10(s.eps)+3)<0.05))].Omega_mean.iloc[0])
    am = float(s[(s.perturbation == "noise") & ((np.abs(np.log10(s.eps)+4)<0.05))].Omega_mean.iloc[0]); qm = float(s.qmin_mean.iloc[0])
    print(f"   {w:18s}: floor 1e-8 -> {fl:.4f} (formula {1e-8*np.exp(16)/(N*qm*(1-np.exp(-0.625))):.4f} with q_min {qm:.3f}); phase 1e-3 -> {ph:.4f} (formula {1e-3*N*0.625:.4f}); amp 1e-4 -> {am:.3f} (formula, unnormalised xi: {1e-8*np.exp(16)/(qm*(1-np.exp(-0.625))):.3f}; with ||xi||=1 as in Prop (iii): {1e-8*np.exp(16)/(N*qm*(1-np.exp(-0.625))):.4f})")
a8 = agg[(agg.B == 8.0) & (agg.model == "A")]
print("\nmain.tex Sec 4.2: Model A, B=8 exploit and constrained certificate under perturbations")
for w in ["lp_unconstrained", "lp_farconstrained"]:
    s = a8[a8.window == w]
    def val(p, e):
        return float(s[(s.perturbation == p) & (np.abs(np.log10(s.eps)-np.log10(e))<0.05)].Omega_mean.iloc[0])
    print(f"   {w:18s}: unperturbed {val('floor',1e-10):.4g}; floor 1e-8 {val('floor',1e-8):.4g}, 1e-6 {val('floor',1e-6):.4g}; phase 1e-5 {val('phase',1e-5):.4g}, 1e-3 {val('phase',1e-3):.4g}; amp 1e-6 {val('noise',1e-6):.4g}, 1e-4 {val('noise',1e-4):.4g}")
