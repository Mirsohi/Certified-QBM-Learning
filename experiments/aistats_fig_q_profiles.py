"""Replacement for the v0.2 figure fig1_q_profiles: distortion profiles q(E) at N = 32, B = 8, g = 0.1, Model A vs Model B (m = 3),
for tuned Kaiser, Kaiser+ramp (RE-TUNED here with exp12_windows.tune_2param, because the stored v0.2 Model-B window predates the
tuner fix: 2.97e-4 -> 1.96e-5), tuned Dolph-Chebyshev and the best task-aware window (Model A: the LP-certified optimum
0.6935 (LP value 0.6926); Model B: the best-found window of E1, 2.53e-6 -- NOT certified, labelled 'best found').
Output: figures/aistats/fig_q_profiles.{pdf,png}.   Usage: python aistats_fig_q_profiles.py
"""
from __future__ import annotations
import numpy as np
import aistats_common as A
import taqpe as T
from exp12_windows import tune_2param

N, B, g = 32, 8.0, 0.1
plt = A.set_style()


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, (model, m, title) in zip(axes, [("A", 0, "Model A (frozen decoding)"), ("B", 3, "Model B (extended decoding, m=3)")]):
        S = A.make_setup(N, B, g, model, m)
        Etrain, E = S.train_grid(8), S.val_grid(32)
        f_kr, ex = tune_2param(T.w_kaiser, ((0.0, 60.0), (-6, 6)), S, Etrain)
        stored = A.load_window(N, B, g, model, m, "kaiser_ramp")
        if stored is not None and T.omega(T.logq_pure(stored, Etrain, S)) < T.omega(T.logq_pure(f_kr, Etrain, S)):
            f_kr = stored
        ta_name = "lp_farconstrained" if model == "A" else "taskaware"
        ta_label = "certified optimum (LP, far-constrained)" if model == "A" else "task-aware window (best found, not certified)"
        wins = [("kaiser_tuned", A.load_window(N, B, g, model, m, "kaiser_tuned"), A.LBL["kaiser_tuned"], A.C["kaiser_tuned"]),
                ("kaiser_ramp", f_kr, "Kaiser + ramp (re-tuned)", A.C["kaiser_ramp"]),
                ("cheb_tuned", A.load_window(N, B, g, model, m, "cheb_tuned"), A.LBL["cheb_tuned"], A.C["cheb_tuned"]),
                (ta_name, A.load_window(N, B, g, model, m, ta_name), ta_label, A.C["lp_farconstrained"] if model == "A" else A.C["pure_opt_complex"])]
        for name, f, lab, col in wins:
            if f is None:
                print("missing", model, name); continue
            f = T.normalize(f)
            ev = A.evaluate(f, S, Etrain)
            lq = T.logq_pure(f, E, S)
            q = np.exp(lq)
            if model == "A":
                ax.plot(E, q, color=col, lw=1.5, label=f"{lab}  ($\\Omega$={ev['Omega_val']:.3g})")
            else:  # deviations are 1e-5 relative: show (q / mean q - 1) in units of 1e-5, absolute level in the legend
                ax.plot(E, (q / q.mean() - 1) * 1e5, color=col, lw=1.5, label=f"{lab}  ($\\Omega$={ev['Omega_val']:.3g}, $\\bar q$={q.mean():.3f})")
            print(f"{model} {name:18s} Omega_val={ev['Omega_val']:.4g} qmin={ev['qmin_val']:.3f} far={ev['far_share']:.2e}" + (f" ramp={ex}" if name == "kaiser_ramp" and f is not stored else ""))
        ax.set_xlabel("true energy $E$ (enclosure [0, 1])"); ax.set_title(title + "\nN=32, B=8, g=0.1", fontsize=8.5)
        if model == "A":
            ax.set_yscale("log"); ax.set_ylabel("distortion $q(E)$ (accepted weight / ideal)"); ax.legend(fontsize=6.0, loc="lower center")
        else:
            ax.set_ylabel(r"relative deviation $q(E)/\bar q - 1$  [$10^{-5}$]"); ax.legend(fontsize=5.8, loc="lower center")
            ax.axhline(0, color="#7a7a7a", lw=0.6)
    A.savefig(fig, "fig_q_profiles")


if __name__ == "__main__":
    main()
