"""AISTATS E5 -- teacher/student QBM training with a TIGHT enclosure, finite shots and a resource axis.

Fully visible QBM  H_theta = sum_l theta_l A_l,  rho_theta = e^{-beta H_theta}/Z,  loss = S(eta || rho_theta),
gradient_l = beta (<A_l>_eta - <A_l>_rho_theta).  The quantum primitive (windowed QPE + Boltzmann acceptance on a
maximally mixed input) replaces rho_theta by rho~_theta = sum_a W(E_a) Pi_a / norm with W(E) = e^{-beta(E-Emin)} q(E).

Teachers: classical Ising ring with fields, n = 6 (12 parameters); quantum TFIM-type model, n = 4 with generators
Z_i, Z_i Z_{i+1}, X_i (12 parameters).  theta* ~ U(-0.8, 0.8)^12 per seed; the student starts at theta = 0 and is
trained by projected GD (box |theta_l| <= 1), 150 steps.

Enclosure (documented deviation from exp5's box enclosure): FIXED during training, equal to the teacher's exact
spectral range scaled by 1.25 about its centre:  [Ec - 1.25 R/2, Ec + 1.25 R/2],  R = Emax* - Emin*,  Ec = midpoint.
beta = B / (1.25 R) so that B = beta * (enclosure width) in {16, 32} at N = 32, g = 0.1, i.e.
eta = beta h = B / (N (1-2g)) in {0.625, 1.25}.  Student eigenvalues that leave the enclosure wrap around in phase
exactly as they would in the circuit (no clipping); the fraction of such eigenvalues is recorded.

Gradient estimators:
  * deterministic ("shots = 0"): expected value under rho~_theta (isolates the systematic QPE bias);
  * finite shots S in {100, 1000, 10000}: S accepted samples are drawn (multinomial) from the accepted eigenstate
    distribution p~_a; each accepted eigenstate a contributes <a|A_l|a> for ALL l exactly (for diagonal generators this is
    the sampled configuration; for the TFIM generators this is the simplification that one accepted sample yields all m
    expectation values of that eigenstate exactly -- measurement shot noise of non-diagonal observables is NOT modelled).
    Teacher expectations <A_l>_eta are exact (infinite data).  The exact-gradient baseline with finite shots samples the
    exact Gibbs distribution and is charged p_acc = ideal acceptance (perfect QPE, same enclosure).
Learning rate: lr = c / (beta^2 m) with c tuned ONCE per (teacher, eta) on the exact-gradient deterministic run
(geometric grid), then used for every window and shot level.
Resource axis: cumulative simulated evolution time = sum_iters (S / p_acc) * tau N (N-1)/2, tau = 2 pi (1-2g)/DeltaE,
with S = 1000 nominal for the deterministic runs.

Outputs: results/aistats/e5_learning.csv (per iteration), e5_learning_summary.csv, e5_lr.csv, figures/aistats/fig_e5_*.
Usage: python aistats_e5_learning.py [--quick] [--seeds 10] [--iters 150]
"""
from __future__ import annotations
import argparse, itertools, time
import numpy as np
import pandas as pd
import aistats_common as A
import taqpe as T

N, g = 32, 0.1
WINDOWS = ["rect", "kaiser_tuned", "cheb_tuned", "kaiser_ramp", "lp_farconstrained", "pure_opt_complex"]
SHOTS = [0, 100, 1000, 10000]
S_NOMINAL = 1000  # resource accounting for deterministic runs


def ising_generators(n):
    conf = np.array(list(itertools.product([1, -1], repeat=n)))
    gens = [conf[:, i].astype(float) for i in range(n)] + [conf[:, i] * conf[:, (i + 1) % n] for i in range(n)]
    return np.array(gens)  # (m, 2^n) diagonal generators


def tfim_generators(n):
    I = np.eye(2); Z = np.diag([1.0, -1.0]); X = np.array([[0, 1.0], [1.0, 0]])

    def op(P, i):
        mats = [I] * n; mats[i] = P
        out = mats[0]
        for m_ in mats[1:]:
            out = np.kron(out, m_)
        return out
    return np.array([op(Z, i) for i in range(n)] + [op(Z, i) @ op(Z, (i + 1) % n) for i in range(n)] + [op(X, i) for i in range(n)])


class Teacher:
    def __init__(self, kind, theta_star, gens):
        self.kind, self.theta_star, self.gens = kind, theta_star, gens
        self.m = len(theta_star)
        if kind == "ising":
            self.E = theta_star @ gens
        else:
            H = np.einsum("l,lij->ij", theta_star, gens)
            self.E, self.U = np.linalg.eigh(H)
        self.Emin_star, self.Emax_star = float(self.E.min()), float(self.E.max())

    def set_beta(self, beta):
        self.beta = beta
        if self.kind == "ising":
            lp = -beta * (self.E - self.E.min()); p = np.exp(lp); p /= p.sum()
            self.p = p
            self.target_obs = self.gens @ p
            self.logp = np.log(np.maximum(p, 1e-300))
        else:
            pt = np.exp(-beta * (self.E - self.E.min())); pt /= pt.sum()
            self.rho_t = (self.U * pt) @ self.U.conj().T
            self.target_obs = np.real(np.einsum("lij,ji->l", self.gens, self.rho_t))
            self.log_rho_t = (self.U * np.log(np.maximum(pt, 1e-300))) @ self.U.conj().T
            self.entropy_term = float(np.real(np.trace(self.rho_t @ self.log_rho_t)))


def student_state(teacher, theta):
    """Exact Gibbs data of the student: eigenvalues E, probabilities p, generator diagonals gdiag (m, d), loss."""
    beta, gens = teacher.beta, teacher.gens
    if teacher.kind == "ising":
        E = theta @ gens
        lp = -beta * (E - E.min()); p = np.exp(lp); p /= p.sum()
        gdiag = gens
        loss = float(np.sum(teacher.p * (teacher.logp - np.log(np.maximum(p, 1e-300)))))
    else:
        H = np.einsum("l,lij->ij", theta, gens)
        E, U = np.linalg.eigh(H)
        p = np.exp(-beta * (E - E.min())); p /= p.sum()
        gdiag = np.real(np.einsum("lij,ia,ja->la", gens, U.conj(), U))
        logrho = (U * np.log(np.maximum(p, 1e-300))) @ U.conj().T
        loss = float(teacher.entropy_term - np.real(np.trace(teacher.rho_t @ logrho)))
    return E, p, gdiag, max(loss, 0.0)


def train(teacher, window, S_base, iters, lr, shots, rng, box=1.0):
    """One training run.  window=None: exact oracle.  shots=0: deterministic.  Returns list of per-iteration dicts."""
    beta, m = teacher.beta, teacher.m
    theta = np.zeros(m)
    hist = []
    cum_time = 0.0
    tau = 2 * np.pi * (1 - 2 * g) / S_base.dE
    t_attempt = tau * N * (N - 1) / 2
    S_eff = shots if shots > 0 else S_NOMINAL
    for it in range(iters):
        E, p, gdiag, loss = student_state(teacher, theta)
        model_obs_exact = gdiag @ p
        out_frac = float(np.mean((E < S_base.Emin) | (E > S_base.Emax)))
        if window is None:
            pt = p
            p_acc = float(np.mean(np.exp(-beta * (E - S_base.Emin))))  # ideal acceptance, perfect QPE
        else:
            lq = T.logq_pure(window, E, S_base)
            lt = -beta * (E - S_base.Emin) + lq
            pt = np.exp(lt - lt.max()); pt /= pt.sum()
            p_acc = float(np.mean(np.exp(-beta * (E - S_base.Emin) + lq)))
        model_obs_det = gdiag @ pt
        if shots > 0:
            counts = rng.multinomial(shots, pt / pt.sum())
            model_obs = gdiag @ (counts / shots)
        else:
            model_obs = model_obs_det
        grad = beta * (teacher.target_obs - model_obs)
        grad_exact = beta * (teacher.target_obs - model_obs_exact)
        grad_det = beta * (teacher.target_obs - model_obs_det)
        hist.append({"iter": it, "loss": loss, "obs_err_max": float(np.abs(model_obs_exact - teacher.target_obs).max()),
                     "grad_bias_max": float(np.abs(grad_det - grad_exact).max()),
                     "grad_err_max": float(np.abs(grad - grad_exact).max()),
                     "p_acc": p_acc, "cum_evolution_time": cum_time, "out_of_enclosure_frac": out_frac,
                     "theta_err_max": float(np.abs(theta - teacher.theta_star).max())})
        cum_time += S_eff / max(p_acc, 1e-300) * t_attempt
        theta = np.clip(theta - lr * grad, -box, box)
    return hist


def make_teachers(kind, n, seeds):
    gens = ising_generators(n) if kind == "ising" else tfim_generators(n)
    m = len(gens)
    out = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 5, 0 if kind == "ising" else 1])
        out.append(Teacher(kind, rng.uniform(-0.8, 0.8, m), gens))
    return out


def enclosure_and_setup(teacher, B, model, mext):
    R = teacher.Emax_star - teacher.Emin_star
    Ec = 0.5 * (teacher.Emax_star + teacher.Emin_star)
    Emin, Emax = Ec - 1.25 * R / 2, Ec + 1.25 * R / 2
    beta = B / (Emax - Emin)
    Sb = A.make_setup(N, B, g, model, mext)
    S_base = T.Setup(N, beta, g, Emin, Emax, jlo=None if model == "A" else Sb.jlo, jhi=None if model == "A" else Sb.jhi)
    return S_base, beta, (Emin, Emax)


def tune_lr(teacher, B, iters, cs=(1, 2, 4, 8)):
    """c in lr = c/(beta^2 m) chosen ONCE PER TEACHER on the exact-gradient deterministic run and then used for every
    oracle and shot level of that teacher: the c with the smallest final loss among those whose loss trajectory is
    monotonically non-increasing (projected GD is monotone for lr <= 1/L; larger steps oscillate).
    The grid is capped at c = 8: with c = 32 (admissible for the exact oracle on 2 of the 40 teachers) the FIRST step
    from theta = 0 already pushes part of the student's spectrum outside the tight enclosure, the wrapped-around
    energies create a spurious fixed point for every window, and training stalls (loss 0.4-1.8).  This is the
    tight-enclosure failure mode; a guard-band monitor would detect it (recorded as out_of_enclosure_frac)."""
    rows = []
    S_base, beta, _ = enclosure_and_setup(teacher, B, "B", 3)
    teacher.set_beta(beta)
    for c in cs:
        h = train(teacher, None, S_base, iters, c / (beta ** 2 * teacher.m), 0, np.random.default_rng(0))
        L = np.array([x["loss"] for x in h])
        mono = bool(np.isfinite(L).all() and np.all(L[1:] <= L[:-1] * (1 + 1e-9) + 1e-14))
        rows.append({"c": c, "final_loss": float(L[-1]), "loss_150": float(L[min(149, iters - 1)]), "monotone": mono})
    ok = [r for r in rows if r["monotone"]]
    best = min(ok, key=lambda r: r["final_loss"]) if ok else min(rows, key=lambda r: r["final_loss"])
    return best["c"], rows


def keep_iter(it, iters):
    """Thinning of the stored per-iteration rows: every iteration below 100, then every 4th, plus 150 and the last."""
    return it < 100 or it % 4 == 0 or it == 149 or it == iters - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--Bs", default="16,32")
    ap.add_argument("--figures_only", action="store_true")
    a = ap.parse_args()
    if a.figures_only:
        d = pd.read_csv(f"{A.RES}/e5_learning.csv")
        make_figures(d, int(d["iter"].max()) + 1)
        make_main_figure(d, int(d["iter"].max()) + 1)
        return
    n_seeds = 2 if a.quick else a.seeds
    iters = 40 if a.quick else a.iters
    shots_levels = [0, 1000] if a.quick else SHOTS
    Bs = [float(x) for x in a.Bs.split(",")]
    plt = A.set_style()
    tt = A.Timer()
    rows, lr_rows, missing = [], [], []
    for kind, n in [("ising", 6), ("tfim", 4)]:
        teachers = make_teachers(kind, n, range(n_seeds))
        for B in Bs:
            eta = B / (N * (1 - 2 * g))
            cs = {}
            for seed, te in enumerate(teachers):
                c, tune_rows = tune_lr(te, B, iters)
                cs[seed] = c
                for r in tune_rows:
                    lr_rows.append(dict(r, kind=kind, B=B, eta=eta, seed=seed, chosen=(r["c"] == c)))
            print(f"[{kind} B={B:g} eta={eta:.3f}] lr c per seed = {list(cs.values())}  ({tt})", flush=True)
            # windows per model (tune missing classical ones; the task-aware window must be stored)
            W = {}
            for model, mext in [("B", 3), ("A", 0)]:
                W[model] = {}
                for wname in WINDOWS:
                    f = A.load_window(N, B, g, model, mext, wname)
                    if f is None and wname in ("rect", "kaiser_tuned", "cheb_tuned", "kaiser_ramp"):
                        f = A.get_or_make_window(N, B, g, model, mext, wname)
                    if f is None:
                        missing.append((kind, B, model, wname))
                        continue
                    W[model][wname] = T.normalize(f)
            for seed, te in enumerate(teachers):
                for model, mext in [("B", 3), ("A", 0)]:
                    S_base, beta, (Emin, Emax) = enclosure_and_setup(te, B, model, mext)
                    te.set_beta(beta)
                    c = cs[seed]
                    lr = c / (beta ** 2 * te.m)
                    runs = {"exact": None, **W[model]} if model == "B" else dict(W[model])
                    for wname, f in runs.items():
                        for shots in shots_levels:
                            rng = np.random.default_rng([seed, int(B), shots, WINDOWS.index(wname) if wname in WINDOWS else 99, 0 if model == "B" else 1])
                            hist = train(te, f, S_base, iters, lr, shots, rng)
                            for h in hist:
                                if not keep_iter(h["iter"], iters):
                                    continue
                                rows.append(dict(h, kind=kind, n=n, seed=seed, model=model if wname != "exact" else "-",
                                                 window=wname, shots=shots, B=B, N=N, g=g, eta=eta, beta=beta, lr=lr, lr_c=c,
                                                 Emin_enc=Emin, Emax_enc=Emax, Emin_star=te.Emin_star, Emax_star=te.Emax_star,
                                                 gauge_factor=float(np.exp(S_base.gauge)), jlo=S_base.jlo, jhi=S_base.jhi))
                d = pd.DataFrame([r for r in rows if r["kind"] == kind and r["seed"] == seed and r["B"] == B and r["shots"] == 0 and r["iter"] == iters - 1])
                print(f"  seed {seed} (beta={beta:.2f}, range*={te.Emax_star - te.Emin_star:.2f}) det.: " + " | ".join(
                    f"{r.model}/{r.window}: L={r.loss:.1e} bias={r.grad_bias_max:.1e} pacc={r.p_acc:.2f}" for r in d.itertuples()), flush=True)
            pd.DataFrame(rows).to_csv(f"{A.RES}/e5_learning{'_quick' if a.quick else ''}.csv", index=False, float_format="%.6g")
    pd.DataFrame(lr_rows).to_csv(f"{A.RES}/e5_lr{'_quick' if a.quick else ''}.csv", index=False)
    if missing:
        print("missing windows (skipped):", missing)
    d = pd.DataFrame(rows)
    # ---- summary -----------------------------------------------------------------------------------------------
    last = d[d["iter"] == iters - 1]
    summ = last.groupby(["kind", "B", "eta", "model", "window", "shots"]).agg(
        loss_median=("loss", "median"), loss_q25=("loss", lambda x: x.quantile(0.25)), loss_q75=("loss", lambda x: x.quantile(0.75)),
        loss_max=("loss", "max"), obs_err_median=("obs_err_max", "median"), cum_time_median=("cum_evolution_time", "median"),
        p_acc_mean=("p_acc", "mean"), out_frac_max=("out_of_enclosure_frac", "max"), n_seeds=("seed", "nunique")).reset_index()
    ck = d[d["iter"] == min(149, iters - 1)].groupby(["kind", "B", "model", "window", "shots"]).agg(
        loss150_median=("loss", "median"), cum_time150_median=("cum_evolution_time", "median")).reset_index()
    # trajectory maxima per run, then median / max over seeds
    per_run = d.groupby(["kind", "B", "model", "window", "shots", "seed"]).agg(bias_max=("grad_bias_max", "max"), err_max=("grad_err_max", "max"),
                                                                             p_acc_min=("p_acc", "min"), lr_c=("lr_c", "first")).reset_index()
    bias = per_run.groupby(["kind", "B", "model", "window", "shots"]).agg(grad_bias_trajmax_median=("bias_max", "median"),
                                                                        grad_bias_trajmax=("bias_max", "max"),
                                                                        grad_err_trajmax_median=("err_max", "median"),
                                                                        p_acc_min=("p_acc_min", "min"), lr_c_list=("lr_c", lambda x: "/".join(str(int(v)) for v in x))).reset_index()
    summ = summ.merge(ck, on=["kind", "B", "model", "window", "shots"]).merge(bias, on=["kind", "B", "model", "window", "shots"])
    summ.to_csv(f"{A.RES}/e5_learning_summary{'_quick' if a.quick else ''}.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(summ[summ.shots.isin([0, 1000])][["kind", "B", "model", "window", "shots", "loss_median", "loss150_median", "obs_err_median",
                                            "p_acc_mean", "cum_time_median", "grad_bias_trajmax_median", "lr_c_list"]].to_string(float_format=lambda x: f"{x:.3g}"))
    make_figures(d, iters, a.quick)
    make_main_figure(d, iters, a.quick)
    print(f"done in {tt}")


def _median_iqr(ax, x, Y, color, label, ls="-", lw=1.4, logx=False):
    med = np.median(Y, axis=0); lo = np.percentile(Y, 25, axis=0); hi = np.percentile(Y, 75, axis=0)
    ax.plot(x, med, ls, color=color, lw=lw, label=label)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)


def make_figures(d, iters, quick=False):
    plt = A.set_style()
    suffix = "_quick" if quick else ""
    panels = [(k, B) for k in ["ising", "tfim"] for B in sorted(d.B.unique())]
    order = ["exact", "rect", "kaiser_tuned", "cheb_tuned", "kaiser_ramp", "lp_farconstrained", "pure_opt_complex"]
    floor = 1e-16

    def curves(sub, wname, col, model):
        r = sub[(sub.window == wname) & ((sub.model == model) | (wname == "exact"))]
        if len(r) == 0:
            return None, None
        piv = r.pivot_table(index="seed", columns="iter", values=col)
        return piv.columns.values, piv.values

    for model in ["B", "A"]:
        for shots in sorted(d.shots.unique()):
            fig, axes = plt.subplots(2, len(panels), figsize=(2.55 * len(panels) + 0.6, 4.6), squeeze=False)
            for j, (kind, B) in enumerate(panels):
                sub = d[(d.kind == kind) & (d.B == B) & (d.shots == shots)]
                eta = B / (N * (1 - 2 * g))
                for wname in order:
                    it, L = curves(sub, wname, "loss", model)
                    if L is None:
                        continue
                    L = np.maximum(L, floor)
                    _median_iqr(axes[0, j], it, L, A.C[wname], A.LBL[wname])
                    _, ct = curves(sub, wname, "cum_evolution_time", model)
                    ct_med = np.median(ct, axis=0)
                    mask = ct_med > 0
                    _median_iqr(axes[1, j], ct_med[mask], L[:, mask], A.C[wname], A.LBL[wname])
                axes[0, j].set_yscale("log"); axes[1, j].set_yscale("log"); axes[1, j].set_xscale("log")
                axes[0, j].set_title(f"{'Ising n=6' if kind == 'ising' else 'TFIM n=4'}, $\\eta={eta:.3g}$ (B={B:g})")
                axes[0, j].set_xlabel("iteration"); axes[1, j].set_xlabel("cumulative evolution time (median over seeds)", fontsize=7.5)
            axes[0, 0].set_ylabel(r"$S(\eta\,\Vert\,\rho_\theta)$ of the student's exact Gibbs state")
            axes[1, 0].set_ylabel(r"$S(\eta\,\Vert\,\rho_\theta)$")
            axes[0, -1].legend(loc="upper right", fontsize=5.8)
            fig.suptitle(f"QBM teacher-student training, tight enclosure (1.25x spectral range), N=32, g=0.1, Model {model}, "
                         + ("expected gradients" if shots == 0 else f"S={shots} accepted samples per gradient")
                         + "\n(median over 10 teachers, shaded IQR)", fontsize=8.5, y=1.0)
            A.savefig(fig, f"fig_e5_model{model}_S{shots}{suffix}")
    # ---- final loss vs shots (Model B) --------------------------------------------------------------------
    last = d[d["iter"] == iters - 1]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.55 * len(panels) + 0.6, 2.7), squeeze=False)
    for j, (kind, B) in enumerate(panels):
        ax = axes[0, j]
        sub = last[(last.kind == kind) & (last.B == B)]
        eta = B / (N * (1 - 2 * g))
        for wname in order:
            r = sub[(sub.window == wname) & ((sub.model == "B") | (wname == "exact"))]
            if len(r) == 0:
                continue
            gg = r.groupby("shots").loss.agg(["median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
            gg.columns = ["med", "q25", "q75"]
            xs = np.array([s if s > 0 else 1e5 for s in gg.index])
            o = np.argsort(xs)
            ax.errorbar(xs[o], np.maximum(gg.med.values[o], floor), yerr=[np.maximum(gg.med.values[o] - gg.q25.values[o], 0), np.maximum(gg.q75.values[o] - gg.med.values[o], 0)],
                        fmt="o-", color=A.C[wname], ms=3.5, lw=1.2, capsize=2, label=A.LBL[wname])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([1e2, 1e3, 1e4, 1e5]); ax.set_xticklabels(["$10^2$", "$10^3$", "$10^4$", r"$\infty$"])
        ax.set_xlabel("accepted samples per gradient $S$"); ax.set_title(f"{'Ising n=6' if kind == 'ising' else 'TFIM n=4'}, $\\eta={eta:.3g}$")
    axes[0, 0].set_ylabel(f"final loss after {iters} steps (median, IQR)")
    axes[0, -1].legend(fontsize=5.8)
    A.savefig(fig, f"fig_e5_final_vs_shots{suffix}")


def make_main_figure(d, iters, quick=False):
    """Paper figure: row 1 = expected gradients (Model B solid, Model A dotted, exact black, rect grey);
    row 2 = loss versus cumulative simulated evolution time with S = 1000 accepted samples per gradient (Model B)."""
    plt = A.set_style()
    suffix = "_quick" if quick else ""
    panels = [(k, B) for k in ["ising", "tfim"] for B in sorted(d.B.unique())]
    order = ["exact", "rect", "kaiser_tuned", "cheb_tuned", "kaiser_ramp", "pure_opt_complex"]
    floor = 1e-9
    shots_main = 1000 if 1000 in set(d.shots.unique()) else int(sorted(d.shots.unique())[-1])

    def curves(sub, wname, col, model):
        r = sub[(sub.window == wname) & ((sub.model == model) | (wname == "exact"))]
        if len(r) == 0:
            return None, None
        piv = r.pivot_table(index="seed", columns="iter", values=col)
        return piv.columns.values, piv.values

    fig, axes = plt.subplots(2, len(panels), figsize=(2.55 * len(panels) + 0.6, 4.7), squeeze=False)
    for j, (kind, B) in enumerate(panels):
        eta = B / (N * (1 - 2 * g))
        sub = d[(d.kind == kind) & (d.B == B) & (d.shots == 0)]
        for wname in order:
            for model, ls in [("B", "-"), ("A", ":")]:
                if wname == "exact" and model == "A":
                    continue
                it, L = curves(sub, wname, "loss", model)
                if L is None:
                    continue
                lab = A.LBL[wname] + ("" if model == "B" or wname == "exact" else " [Model A]")
                _median_iqr(axes[0, j], it, np.maximum(L, floor), A.C[wname], lab, ls=ls, lw=1.5 if ls == "-" else 1.2)
        sub = d[(d.kind == kind) & (d.B == B) & (d.shots == shots_main)]
        for wname in order:
            it, L = curves(sub, wname, "loss", "B")
            if L is None:
                continue
            _, ct = curves(sub, wname, "cum_evolution_time", "B")
            ct_med = np.median(ct, axis=0); mask = ct_med > 0
            _median_iqr(axes[1, j], ct_med[mask], np.maximum(L[:, mask], floor), A.C[wname], A.LBL[wname])
        axes[0, j].set_yscale("log"); axes[1, j].set_yscale("log"); axes[1, j].set_xscale("log")
        axes[0, j].set_title(f"{'Ising n=6' if kind == 'ising' else 'TFIM n=4'}, $\\eta={eta:.3g}$ (B={B:g})")
        axes[0, j].set_xlabel("iteration (expected gradients)")
        axes[1, j].set_xlabel(f"cumulative evolution time, S={shots_main} per gradient", fontsize=7.5)
    axes[0, 0].set_ylabel(r"$S(\eta\,\Vert\,\rho_\theta)$ (student's exact Gibbs state)")
    axes[1, 0].set_ylabel(r"$S(\eta\,\Vert\,\rho_\theta)$")
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=6, fontsize=6.2, title="top row: expected gradients; solid = Model B (extended decoding), dotted = Model A (frozen decoding)", title_fontsize=6.5)
    fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=6, fontsize=6.2, title=f"bottom row: S={shots_main} accepted samples per gradient, Model B; x = cumulative simulated evolution time", title_fontsize=6.5)
    fig.suptitle("QBM teacher-student training, tight enclosure (1.25x spectral range), N=32, g=0.1 (median over 10 teachers, shaded IQR)", fontsize=8.5, y=1.0)
    fig.tight_layout()
    fig.savefig(f"{A.FIG}/fig_e5_main{suffix}.pdf", bbox_inches="tight"); fig.savefig(f"{A.FIG}/fig_e5_main{suffix}.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("saved figure fig_e5_main" + suffix)


if __name__ == "__main__":
    main()
