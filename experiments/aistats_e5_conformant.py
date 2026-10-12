"""AISTATS E5-conformant -- QBM training with the step size of the learning theorem.

Same setting as aistats_e5_learning.py (Ising teacher n = 6, tight enclosure 1.25 x spectral range, N = 32, g = 0.1,
Model B m = 3) at eta = 0.625 (B = 16), but with the step size the theorem requires, lr = 1/(beta^2 m) (m = 12
generators; beta^2 m = L is the smoothness constant of S(eta || rho_theta), since Hess = beta^2 Cov(A) and
lambda_max(Cov) <= m), T = 400 projected-GD steps, 5 teachers, windows: exact gradients, tuned Dolph-Chebyshev, the
best task-aware window of E1 (results/aistats/windows/N32_B16.0_g0.1_B3__taskaware.npy, Omega = 1.28e-4, far share
1.1e-4), rectangular; deterministic gradients and S in {100, 1000} accepted samples per gradient.

Recorded per iteration: the exact loss of the iterate theta_t and of the running average theta_bar_t = (1/(t+1)) sum_{s<=t}
theta_s (the theorem bounds the averaged iterate), the gradient error ||g~_t - g_t||_2 and _inf, p_acc and the cumulative
simulated evolution time.  The summary also reports our reading of the theorem's floor for the averaged iterate,
   floor_T = L ||theta_0 - theta*||^2 / (2T) + D_box * max_t ||g~_t - g_t||_2,   D_box = 2 sqrt(m),
i.e. the optimisation term of projected GD with lr = 1/L plus a diameter-times-gradient-error term (the exact constants
are the theory agent's; both terms are tabulated separately so any other combination can be formed).

Outputs: results/aistats/e5_conformant.csv (per iteration), e5_conformant_summary.csv, figures/aistats/fig_e5_conformant.
Usage: python aistats_e5_conformant.py [--quick] [--seeds 5] [--iters 400]
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import aistats_common as A
import taqpe as T
import aistats_e5_learning as E5

N, g, B = 32, 0.1, 16.0
S_NOMINAL = 1000


def train_avg(teacher, window, S_base, iters, lr, shots, rng, box=1.0):
    beta, m = teacher.beta, teacher.m
    theta = np.zeros(m); theta_sum = np.zeros(m)
    hist = []
    cum_time = 0.0
    tau = 2 * np.pi * (1 - 2 * g) / S_base.dE
    t_attempt = tau * N * (N - 1) / 2
    S_eff = shots if shots > 0 else S_NOMINAL
    for it in range(iters):
        E, p, gdiag, loss = E5.student_state(teacher, theta)
        theta_sum += theta
        _, _, _, loss_avg = E5.student_state(teacher, theta_sum / (it + 1))
        model_obs_exact = gdiag @ p
        if window is None:
            pt = p
            p_acc = float(np.mean(np.exp(-beta * (E - S_base.Emin))))
        else:
            lq = T.logq_pure(window, E, S_base)
            lt = -beta * (E - S_base.Emin) + lq
            pt = np.exp(lt - lt.max()); pt /= pt.sum()
            p_acc = float(np.mean(np.exp(-beta * (E - S_base.Emin) + lq)))
        model_obs_det = gdiag @ pt
        model_obs = gdiag @ (rng.multinomial(shots, pt / pt.sum()) / shots) if shots > 0 else model_obs_det
        grad = beta * (teacher.target_obs - model_obs)
        grad_exact = beta * (teacher.target_obs - model_obs_exact)
        err = grad - grad_exact
        hist.append({"iter": it, "loss": loss, "loss_avg_iterate": loss_avg, "grad_err_2": float(np.linalg.norm(err)),
                     "grad_err_inf": float(np.abs(err).max()), "grad_bias_inf": float(np.abs(beta * (model_obs_det - model_obs_exact)).max()),
                     "p_acc": p_acc, "cum_evolution_time": cum_time, "theta_err_2": float(np.linalg.norm(theta - teacher.theta_star)),
                     "out_of_enclosure_frac": float(np.mean((E < S_base.Emin) | (E > S_base.Emax)))})
        cum_time += S_eff / max(p_acc, 1e-300) * t_attempt
        theta = np.clip(theta - lr * grad, -box, box)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=400)
    a = ap.parse_args()
    n_seeds, iters = (2, 60) if a.quick else (a.seeds, a.iters)
    shots_levels = [0, 100, 1000]
    tt = A.Timer()
    teachers = E5.make_teachers("ising", 6, range(n_seeds))
    W = {"exact": None, "cheb_tuned": A.load_window(N, B, g, "B", 3, "cheb_tuned"), "taskaware": A.load_window(N, B, g, "B", 3, "taskaware"),
         "rect": T.w_rect(N)}
    assert W["taskaware"] is not None and W["cheb_tuned"] is not None
    S0 = A.make_setup(N, B, g, "B", 3)
    wprops = {w: (A.evaluate(T.normalize(f), S0, S0.train_grid(8)) if f is not None else {}) for w, f in W.items()}
    rows = []
    for seed, te in enumerate(teachers):
        S_base, beta, (Emin, Emax) = E5.enclosure_and_setup(te, B, "B", 3)
        te.set_beta(beta)
        lr = 1.0 / (beta ** 2 * te.m)
        for wname, f in W.items():
            for shots in shots_levels:
                rng = np.random.default_rng([seed, 16, shots, list(W).index(wname), 7])
                hist = train_avg(te, None if f is None else T.normalize(f), S_base, iters, lr, shots, rng)
                for h in hist:
                    rows.append(dict(h, kind="ising", n=6, seed=seed, model="B" if wname != "exact" else "-", window=wname, shots=shots,
                                     B=B, N=N, g=g, eta=S0.eta, beta=beta, lr=lr, lr_rule="1/(beta^2 m)", m=te.m,
                                     theta_star_norm2=float(np.sum(te.theta_star ** 2)), Emin_enc=Emin, Emax_enc=Emax,
                                     Omega_window=wprops[wname].get("Omega_val", np.nan), far_share_window=wprops[wname].get("far_share", np.nan)))
        d = pd.DataFrame([r for r in rows if r["seed"] == seed and r["iter"] == iters - 1])
        print(f"seed {seed} (beta={beta:.3f}, lr={lr:.4f}): " + " | ".join(f"{r.window}/S={r.shots}: L={r.loss:.2e} Lavg={r.loss_avg_iterate:.2e}" for r in d.itertuples()), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(f"{A.RES}/e5_conformant{'_quick' if a.quick else ''}.csv", index=False, float_format="%.6g")
    # ---- summary with the theorem's floor -------------------------------------------------------------------
    last = d[d["iter"] == iters - 1]
    per_run = d.groupby(["window", "shots", "seed"]).agg(loss_final=("loss", "last"), loss_avg_final=("loss_avg_iterate", "last"),
                                                        loss_min=("loss", "min"), grad_err_2_max=("grad_err_2", "max"), grad_err_inf_max=("grad_err_inf", "max"),
                                                        grad_bias_inf_max=("grad_bias_inf", "max"), p_acc_mean=("p_acc", "mean"), cum_time=("cum_evolution_time", "last"),
                                                        beta=("beta", "first"), lr=("lr", "first"), m=("m", "first"), th2=("theta_star_norm2", "first"),
                                                        out_frac_max=("out_of_enclosure_frac", "max")).reset_index()
    per_run["L_smooth"] = per_run.beta ** 2 * per_run.m
    per_run["opt_term"] = per_run.L_smooth * per_run.th2 / (2 * iters)          # L ||theta0 - theta*||^2 / (2T)
    per_run["D_box"] = 2 * np.sqrt(per_run.m)
    per_run["bias_term"] = per_run.D_box * per_run.grad_err_2_max              # D * max_t ||g~ - g||_2
    per_run["floor_T"] = per_run.opt_term + per_run.bias_term
    per_run["ratio_avg_to_floor"] = per_run.loss_avg_final / per_run.floor_T
    per_run.to_csv(f"{A.RES}/e5_conformant_runs{'_quick' if a.quick else ''}.csv", index=False, float_format="%.5g")
    summ = per_run.groupby(["window", "shots"]).agg(loss_final_median=("loss_final", "median"), loss_final_q25=("loss_final", lambda x: x.quantile(.25)),
                                                    loss_final_q75=("loss_final", lambda x: x.quantile(.75)), loss_avg_final_median=("loss_avg_final", "median"),
                                                    loss_avg_final_max=("loss_avg_final", "max"), grad_err_2_max_median=("grad_err_2_max", "median"),
                                                    grad_bias_inf_max_median=("grad_bias_inf_max", "median"), p_acc_mean=("p_acc_mean", "mean"),
                                                    cum_time_median=("cum_time", "median"), opt_term_median=("opt_term", "median"),
                                                    bias_term_median=("bias_term", "median"), floor_T_median=("floor_T", "median"),
                                                    ratio_avg_to_floor_median=("ratio_avg_to_floor", "median"), ratio_avg_to_floor_max=("ratio_avg_to_floor", "max"),
                                                    out_frac_max=("out_frac_max", "max"), lr_median=("lr", "median")).reset_index()
    summ.to_csv(f"{A.RES}/e5_conformant_summary{'_quick' if a.quick else ''}.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(summ.to_string(float_format=lambda x: f"{x:.3g}"))
    # ---- figure ---------------------------------------------------------------------------------------------
    plt = A.set_style()
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.7))
    col = dict(A.C); col["taskaware"] = A.C["taskaware"]
    lbl = {"exact": "exact gradients", "cheb_tuned": "Dolph-Chebyshev (tuned)", "taskaware": "task-aware window (best found)", "rect": "rectangular"}
    for j, shots in enumerate(shots_levels):
        ax = axes[j]
        for w in ["exact", "rect", "cheb_tuned", "taskaware"]:
            r = d[(d.window == w) & (d.shots == shots)]
            piv = r.pivot_table(index="seed", columns="iter", values="loss"); pav = r.pivot_table(index="seed", columns="iter", values="loss_avg_iterate")
            it = piv.columns.values
            E5._median_iqr(ax, it, np.maximum(piv.values, 1e-12), col[w], lbl[w] + " (iterate)")
            ax.plot(it, np.maximum(np.median(pav.values, axis=0), 1e-12), "--", color=col[w], lw=1.0, label=lbl[w] + " (averaged iterate)" if w == "exact" else None)
        ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_title("expected gradients" if shots == 0 else f"S = {shots} accepted samples per gradient", fontsize=8.5)
    axes[0].set_ylabel(r"$S(\eta\,\Vert\,\rho_\theta)$")
    axes[0].legend(fontsize=5.6, loc="lower left", title="solid: iterate; dashed: running average", title_fontsize=5.8)
    fig.suptitle(f"Step lr = 1/(β²m) (theorem): Ising n=6 teacher, tight enclosure, N=32, B=16 (η=0.625), Model B m=3, {n_seeds} teachers (median, IQR)", fontsize=8.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{A.FIG}/fig_e5_conformant{'_quick' if a.quick else ''}.pdf", bbox_inches="tight"); fig.savefig(f"{A.FIG}/fig_e5_conformant{'_quick' if a.quick else ''}.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("saved figure fig_e5_conformant")
    print(f"done in {tt}")


if __name__ == "__main__":
    main()
