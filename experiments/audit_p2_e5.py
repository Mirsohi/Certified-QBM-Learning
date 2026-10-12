"""audit_p2_e5.py -- Phase 2: learning-theorem checks on E5 / the theorem-conformant run (THEORY_NOTES C checks).
(1) Re-run a few E5 deterministic trajectories (tight enclosure) with the E5 code, recompute Omega_spec on the student's
    spectrum at every iterate, check grad_bias_max <= 2 beta max||A_l|| tanh(Omega_spec/4) and reproduce the CSV.
(2) lambda_max of the Hessian beta^2 Cov(A) along the trajectory (Ising teacher) vs beta^2 m and beta^2 m / 8.
(3) Conformant run (e5_conformant.csv): loss(theta_bar_T) <= 2 beta^2 R^2 m^2 / T + 2 R m eps_bias (deterministic);
    per-iterate |g~ - g|_inf <= grad_bias_inf + eps_shot for S in {100, 1000} (expect violations <= delta fraction);
    the paper's numbers 1.2e-2 (averaged iterate), 0.11 (optimisation term with ||theta*||^2), 5.7e-5 / 1.4e-6 (bias term).
Light compute (~1 min).  Run from experiments/.
"""
from __future__ import annotations
import numpy as np, pandas as pd
import taqpe as T
import aistats_e5_learning as E5

OUT = []
def rep(name, ok, detail):
    OUT.append((name, ok, detail)); print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

csv = pd.read_csv("results/aistats/e5_learning.csv", usecols=["iter", "loss", "grad_bias_max", "p_acc", "kind", "seed", "model", "window", "B", "shots"])
summ = pd.read_csv("results/aistats/e5_learning_summary.csv")
lrt = pd.read_csv("results/aistats/e5_lr.csv")
print(lrt.head(3).to_string())

def load_window(B, model, wname):
    key = f"N32_B{B}_g0.1_{model}{3 if model=='B' else ''}"
    for d, nm in [("results/windows/", wname), ("results/aistats/windows/", wname)]:
        try:
            return np.load(f"{d}{key}__{nm}.npy")
        except FileNotFoundError:
            pass
    return None

def lam_max_hessian(teacher, theta):
    E, p, gdiag, _ = E5.student_state(teacher, theta)
    mu = gdiag @ p; C = (gdiag * p) @ gdiag.T - np.outer(mu, mu)
    return float(np.linalg.eigvalsh(teacher.beta ** 2 * C).max())

rows = []; worst_ratio = 0.0; worst_repro = 0.0; lam_rows = []
for kind, n in [("ising", 6), ("tfim", 4)]:
    for seed in (0, 3):
        te = E5.make_teachers(kind, n, [seed])[0]
        for B in (16.0, 32.0):
            for model in ("B", "A"):
                S_base, beta, (Emin, Emax) = E5.enclosure_and_setup(te, B, model, 3)
                te.set_beta(beta)
                crow = lrt[(lrt.kind == kind) & (lrt.seed == seed) & (lrt.B == B) & (lrt.chosen == True)] if "seed" in lrt.columns else None
                c = float(crow.c.iloc[0]) if crow is not None and len(crow) and "c" in crow.columns else None
                if c is None:
                    # fall back: parse lr_c_list of the summary (seed order)
                    lst = summ[(summ.kind == kind) & (summ.B == B) & (summ.window == "exact") & (summ.shots == 0)].lr_c_list.iloc[0].split("/")
                    c = float(lst[seed])
                lr = c / (beta ** 2 * te.m)
                for wname in ["kaiser_tuned", "cheb_tuned", "kaiser_ramp", "pure_opt_complex"]:
                    f = load_window(B, model, wname)
                    if f is None:
                        continue
                    f = T.normalize(f)
                    # replicate train() with Omega_spec / D_tr bookkeeping
                    theta = np.zeros(te.m); hist = []
                    for it in range(400):
                        E, p, gdiag, loss = E5.student_state(te, theta)
                        lq = T.logq_pure(f, E, S_base); lt = -beta * (E - S_base.Emin) + lq; pt = np.exp(lt - lt.max()); pt /= pt.sum()
                        grad = beta * (te.target_obs - gdiag @ pt); grad_exact = beta * (te.target_obs - gdiag @ p)
                        om = T.omega(lq); D = T.trace_distance_diag(p, pt)
                        hist.append(dict(it=it, loss=loss, bias=float(np.abs(grad - grad_exact).max()), Om=om, bound=2 * beta * np.tanh(om / 4), boundD=2 * beta * D))
                        if kind == "ising" and model == "B" and wname == "cheb_tuned" and it % 50 == 0:
                            lam_rows.append(dict(seed=seed, B=B, it=it, lam_max=lam_max_hessian(te, theta), beta2m=beta ** 2 * te.m, c=c))
                        theta = np.clip(theta - lr * grad, -1.0, 1.0)
                    h = pd.DataFrame(hist)
                    ref = csv[(csv.kind == kind) & (csv.seed == seed) & (csv.B == B) & (csv.model == model) & (csv.window == wname) & (csv.shots == 0)].sort_values("iter")
                    if len(ref):
                        rr = h.set_index("it").loc[ref["iter"].values]
                        worst_repro = max(worst_repro, float(np.abs(rr.loss.values - ref.loss.values).max()), float(np.abs(rr.bias.values - ref.grad_bias_max.values).max()))
                    ratio = float((h.bias / np.maximum(h.bound, 1e-300)).max()); ratioD = float((h.bias / np.maximum(h.boundD, 1e-300)).max())
                    worst_ratio = max(worst_ratio, ratio)
                    rows.append(dict(kind=kind, seed=seed, B=B, model=model, window=wname, c=c, final_loss=h.loss.iloc[-1], max_bias=h.bias.max(), max_Omega_spec=h.Om.max(),
                                     worst_bias_over_bound=ratio, worst_bias_over_2betaD=ratioD, D_max=(h.boundD / (2 * beta)).max()))
R = pd.DataFrame(rows)
print(R.to_string(float_format=lambda v: f"{v:.3g}", index=False))
rep("1_E5_trajectories_reproduced (to CSV print precision)", worst_repro < 1e-5, f"max abs dev of loss/grad_bias vs e5_learning.csv {worst_repro:.1e} over {len(R)} trajectories")
rep("1_E5_grad_bias<=2beta_tanh(Omega_spec/4)_every_iterate", worst_ratio <= 1 + 1e-9, f"worst bias/bound {worst_ratio:.4f}; worst bias/(2 beta D_tr) {R.worst_bias_over_2betaD.max():.4f}")
print(f"   realised D_tr(rho_theta, rho~_theta) along trajectories, Model B eta=0.625: max {R[(R.model=='B')&(R.B==16)].D_max.max():.2e}, min {R[(R.model=='B')&(R.B==16)].D_max.min():.2e}  (paper: 1e-8..1e-6)")
L = pd.DataFrame(lam_rows)
print("\n(2) Hessian lambda_max along Chebyshev/Model-B trajectories (Ising):")
print(L.groupby(["seed", "B"]).agg(lam_max=("lam_max", "max"), beta2m=("beta2m", "first"), c=("c", "first")).assign(ratio=lambda d: d.lam_max / d.beta2m).to_string(float_format=lambda v: f"{v:.3g}"))
rep("2_Hessian_lam_max<=beta^2m (theorem's L_s)", bool((L.lam_max <= L.beta2m).all()), f"max ratio lam_max/(beta^2 m) = {(L.lam_max/L.beta2m).max():.3f}; tuned step c=8 is stable iff ratio <= 2/8 = 0.25 along the trajectory")

# ---------------------------------------------------------------- (3) conformant run
cf = pd.read_csv("results/aistats/e5_conformant.csv")
last = cf[cf["iter"] == cf["iter"].max()]
m_, R_, Tn = 12, 1.0, 400
print("\n(3) theorem-conformant run (lr = 1/(beta^2 m)):")
out = []
for (w, sh), s in last.groupby(["window", "shots"]):
    for _, r in s.iterrows():
        beta = r.beta
        term1_box = 2 * beta ** 2 * R_ ** 2 * m_ ** 2 / Tn
        term1_real = beta ** 2 * m_ * r.theta_star_norm2 / (2 * Tn)
        traj = cf[(cf.window == w) & (cf.shots == sh) & (cf.seed == r.seed)]
        eps_bias = float(traj.grad_bias_inf.max())          # realised systematic bias (<= 2 beta tanh(Omega*/4))
        eps_shot = beta * np.sqrt(2 * np.log(2 * m_ * Tn / 0.05) / sh) if sh > 0 else 0.0
        viol_frac = float(np.mean(traj.grad_err_inf > traj.grad_bias_inf + eps_shot + 1e-12)) if sh > 0 else 0.0
        out.append(dict(window=w, shots=sh, seed=r.seed, beta=beta, loss_avg=r.loss_avg_iterate, loss_last=r.loss, term1_box=term1_box, term1_realised=term1_real,
                        bias_term_2Rm=2 * R_ * m_ * eps_bias, eps_shot=eps_shot, bound_det=term1_box + 2 * R_ * m_ * eps_bias, ok=r.loss_avg_iterate <= term1_box + 2 * R_ * m_ * eps_bias,
                        frac_iter_shot_bound_violated=viol_frac))
C = pd.DataFrame(out)
g = C.groupby(["window", "shots"]).agg(loss_avg_med=("loss_avg", "median"), loss_last_med=("loss_last", "median"), term1_box_med=("term1_box", "median"), term1_real_med=("term1_realised", "median"),
                                        bias_term_med=("bias_term_2Rm", "median"), eps_shot=("eps_shot", "first"), all_ok=("ok", "all"), shot_viol_frac_max=("frac_iter_shot_bound_violated", "max"))
g["loss_avg/term1_real"] = g.loss_avg_med / g.term1_real_med
print(g.to_string(float_format=lambda v: f"{v:.4g}"))
rep("3_conformant_deterministic_bound_holds", bool(C[C.shots == 0].ok.all()), f"loss(theta_bar_T) <= 2beta^2R^2m^2/T + 2Rm eps_bias for all seeds/windows (bound {C[C.shots==0].bound_det.min():.2f}..{C[C.shots==0].bound_det.max():.2f} vs loss {C[C.shots==0].loss_avg.max():.3g})")
rep("3_conformant_shot_bound_per_iterate", bool((C.frac_iter_shot_bound_violated <= 0.05).all()), f"max fraction of iterates with |g~-g|_inf > bias + eps_shot(delta=0.05): {C.frac_iter_shot_bound_violated.max():.4f}")
paper = g.loc[[("task-aware (E1 best, 1.28e-4)" if "task-aware (E1 best, 1.28e-4)" in g.index.get_level_values(0) else g.index.get_level_values(0)[0], 0)]] if False else None
print("   paper: averaged iterate 1.2e-2, optimisation term beta^2 m ||theta*||^2/(2T) = 0.11, ratio 0.11; window-bias term (D_box max||g~-g||_2) 5.7e-5 task-aware / 1.4e-6 Chebyshev (paper_numbers (e.conformant))")

print("\nSUMMARY")
for n_, ok, d in OUT:
    print(f"  [{'PASS' if ok else 'FAIL'}] {n_}")
