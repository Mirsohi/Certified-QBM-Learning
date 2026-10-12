"""audit_certificates.py -- AUDIT item 4(a,b,c): LP lower bounds vs stored windows, the Model-A 'log 2 floor'
(edge-rejection masses for fractional gN), and the thermally truncated certificate on the Exp-4 instances
(B = 32, c = 10, n = 8 Ising and n = 6 TFIM) with the corrected constant.  Light compute (~1 min).
Run from experiments/:  python audit_certificates.py
"""
from __future__ import annotations
import os, sys, glob
import numpy as np
import pandas as pd
import taqpe as T
from exp12_windows import make_setup

OUT = []


def rep(name, ok, detail):
    OUT.append((name, ok, detail)); print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


d = pd.read_csv("results/exp12_windows.csv")
x = pd.read_csv("results/exp12_extra.csv")
d = pd.concat([d, x], ignore_index=True)
d = d[d.Omega_val.notna()].drop_duplicates(subset=["N", "B", "g", "model", "m", "window"], keep="last")

# ---------------------------------------------------------------- 4(a) exp(Omega) >= LP bound for every stored window
print("4(a) LP lower bounds vs every stored window (the bound applies to windows with far_share <= 1e-3 for the constrained LP)")
for (N, B, model, m) in [(32, 8.0, "B", 3), (16, 8.0, "B", 3), (32, 8.0, "A", -1), (16, 8.0, "A", -1)]:
    s = d[(d.N == N) & (d.B == B) & (d.g == 0.1) & (d.model == model) & (d.m == m)]
    lpc = s[s.window == "lp_farconstrained"]; lpu = s[s.window == "lp_unconstrained"]
    if not len(lpc):
        print(f"   N={N} B={B} {model}{m}: no constrained LP row"); continue
    Olp, Odual, Oex = float(lpc.Omega_lp.iloc[0]), float(lpc.Omega_dual_lb.iloc[0]), float(lpc.Omega_exact_r.iloc[0])
    Olpu = float(lpu.Omega_lp.iloc[0]) if len(lpu) and np.isfinite(lpu.Omega_lp.iloc[0]) else -np.inf
    print(f"   N={N} B={B} {model}{m}: Omega_lp(far)={Olp:.4e} Omega_exact_r={Oex:.4e} Omega_dual_lb(csv)={Odual:.4e} Omega_lp(unconstrained)={Olpu:.4e}")
    bad_lp, bad_dual, bad_unc = [], [], []
    for _, r in s.iterrows():
        if r.far_share <= 1e-3 * 1.0001 and r.Omega_val < Olp * (1 - 1e-6):
            bad_lp.append((r.window, r.Omega_val, r.far_share))
        if r.far_share <= 1e-3 * 1.0001 and r.Omega_val < Odual * (1 - 1e-6):
            bad_dual.append((r.window, r.Omega_val, r.far_share))
        if r.Omega_val < Olpu * (1 - 1e-6):
            bad_unc.append((r.window, r.Omega_val))
        if r.window in ("lp_farconstrained", "pure_opt_complex") and r.far_share > 1e-3 * 1.0001:
            print(f"      note: {r.window} violates the far constraint after polishing: far_share={r.far_share:.3e} (> 1e-3), Omega_val={r.Omega_val:.4e}")
    rep(f"4a_no_far-feasible_window_beats_Omega_lp N={N} B={B:g} {model}{m}", not bad_lp, f"violators: {bad_lp}")
    rep(f"4a_no_window_beats_unconstrained_Omega_lp N={N} B={B:g} {model}{m}", not bad_unc, f"violators: {bad_unc}")
    if bad_dual:
        print(f"      windows below the stored Omega_dual_lb column (which is wrong, see audit_gauge): {bad_dual}")

# ---------------------------------------------------------------- 4(b) log 2 floor in Model A
print("\n4(b) Model A: windows with far_share <= 1e-2 and Omega_val < log 2 - 0.02")
A = d[(d.model == "A") & (d.far_share <= 1e-2)]
exc = A[A.Omega_val < np.log(2) - 0.02]
print(exc[["N", "B", "g", "window", "Omega_val", "far_share", "qmin_val", "qmax_val"]].to_string(float_format=lambda v: f"{v:.4g}"))
rep("4b_log2_floor_all_ModelA_far<=1e-2", len(exc) == 0, f"{len(exc)} exceptions out of {len(A)} rows; all exceptions have fractional gN with frac(gN)=0.6 (N=16 g=0.1; N=32 g=0.05) or g=0.2 (gN=6.4)")


def edge_masses(f, S):
    """Rejected kernel mass at E_min (R-) and E_max (R+), q at both edges and the interior bias in bins."""
    E = np.array([S.Emin, S.Emax, 0.5 * (S.Emin + S.Emax)])
    K = T.kernel_pure(f, E, S)
    Rm = 1.0 - K[S.pbins, 0].sum(); Rp = 1.0 - K[S.pbins, 1].sum()
    q = np.exp(T.logq_pure(f, E, S))
    # accepted-offset mean at the mid energy
    x = float(S.phi(E[2])) * S.N
    off = (S.pbins - x)
    w = K[S.pbins, 2] / K[S.pbins, 2].sum()
    return Rm, Rp, q[0], q[1], q[2], float((w * off).sum())


print("\n   edge rejection masses for Model A lp_farconstrained / kaiser_tuned windows (frac(gN), frac((1-g)N)):")
for key, N, B, g in [("N32_B8.0_g0.1_A", 32, 8.0, 0.1), ("N16_B8.0_g0.1_A", 16, 8.0, 0.1), ("N16_B1.0_g0.1_A", 16, 1.0, 0.1),
                     ("N32_B8.0_g0.05_A", 32, 8.0, 0.05), ("N32_B2.0_g0.1_A", 32, 2.0, 0.1), ("N64_B4.0_g0.1_A", 64, 4.0, 0.1)]:
    S = T.Setup(N, B, g)
    for w in ("lp_farconstrained", "pure_opt_complex", "kaiser_tuned"):
        p = f"results/windows/{key}__{w}.npy"
        if not os.path.exists(p):
            continue
        f = np.load(p)
        Rm, Rp, q0, q1, qm, bias = edge_masses(f, S)
        om = float(d[(d.N == N) & (d.B == B) & (d.g == g) & (d.model == "A") & (d.window == w)].Omega_val.iloc[0])
        print(f"   {key:18s} {w:18s} gN={g*N:5.2f} (1-g)N={(1-g)*N:5.2f}  R-={Rm:.3f} R+={Rp:.3f}  q(Emin)={q0:.3f} q(Emax)={q1:.3f} q(mid)={qm:.3f} bias(mid)={bias:+.2f} bins  "
              f"Omega_val={om:.4f}  lower-edge floor log((1-R-)^-1 * q(mid)) = {np.log(qm/q0):.4f}")

# ---------------------------------------------------------------- 4(c) truncated certificate on Exp-4 instances at B = 32
print("\n4(c) truncated certificate on the Exp-4 B=32 instances (Model B, m=3, N=32, g=0.1); c=10")
sys.argv = ["exp4_hamiltonians.py", "32", "32"]
import exp4_hamiltonians as X  # noqa: E402  (module-level rng seed 4; instances drawn in the same order as the experiment: model B, ising x30 then tfim x30)
ex4 = pd.read_csv("results/exp4_hamiltonians.csv")
ex4 = ex4[(ex4.B == 32.0) & (ex4.model == "B")]
W = X.load_windows("B", 3)
c = 10.0
rows = []
worst_repro = 0.0
for fam, n, builder in [("ising", 8, X.ising_instance), ("tfim", 6, X.tfim_instance)]:
    for inst in range(30):
        E, gd = builder(n)
        margin = 0.02 * (E.max() - E.min())
        Emin, Emax = E.min() - margin, E.max() + margin
        Sb = make_setup(32, 32.0, 0.1, "B", 3)
        S = T.Setup(32, 32.0 / (Emax - Emin), 0.1, Emin, Emax, jlo=Sb.jlo, jhi=Sb.jhi)
        Ecut = S.Emin + (n * np.log(2) + c) / S.beta
        p = np.exp(-S.beta * (E - E.min())); p /= p.sum()
        tail = float(p[E > Ecut].sum())
        for name, f in W.items():
            lq = T.logq_pure(f, E, S)
            q = np.exp(lq)
            _, pt = T.approx_gibbs_weights(E, lambda EE: T.logq_pure(f, EE, S), S)
            D = T.trace_distance_diag(p, pt)
            csv = ex4[(ex4.family == fam) & (ex4.instance == inst) & (ex4.window == name)]
            if len(csv):
                worst_repro = max(worst_repro, abs(float(csv.trace_distance.iloc[0]) - D) / max(D, 1e-300))
            inS = E <= Ecut
            OmS = float(lq[inS].max() - lq[inS].min())
            qmin = float(q[inS].min()); Q = float(q[~inS].max()) if (~inS).any() else 0.0
            eps = np.exp(-c)
            bound_draft = np.tanh(OmS / 4) + 0.5 * eps * (1 + Q / qmin)
            bound_corr = np.tanh(OmS / 4) + eps * (1 + Q / (qmin * (1 - eps)))
            bound_corr_actual_tail = np.tanh(OmS / 4) + tail * (1 + Q / (qmin * (1 - tail)))
            plain = np.tanh(T.omega(lq) / 4)
            rows.append(dict(family=fam, instance=inst, window=name, D=D, plain_cert=plain, OmegaS=OmS, Q_over_qmin=Q / qmin, tail=tail,
                             bound_draft=bound_draft, bound_corrected=bound_corr, bound_corrected_actual_tail=bound_corr_actual_tail, Ecut_frac=(Ecut - S.Emin) / S.dE))
R = pd.DataFrame(rows)
rep("4c_instances_reproduced_from_seed", worst_repro < 1e-8, f"max rel dev of D_tr vs CSV {worst_repro:.1e}")
rep("4c_plain_certificate_tanh(Omega_spec/4)>=D_tr (B=32 rows)", bool((R.D <= R.plain_cert * (1 + 1e-12)).all()), f"{int((R.D > R.plain_cert).sum())} violations of {len(R)}")
rep("4c_truncated_certificate_corrected_constant_holds", bool((R.D <= R.bound_corrected * (1 + 1e-12)).all()), f"{int((R.D > R.bound_corrected).sum())} violations of {len(R)}")
rep("4c_truncated_certificate_corrected_constant_with_actual_tail_holds", bool((R.D <= R.bound_corrected_actual_tail * (1 + 1e-12)).all()), f"{int((R.D > R.bound_corrected_actual_tail).sum())} violations of {len(R)}")
print("   draft constant (1/2)e^{-c}(1+Q/qmin):", int((R.D > R.bound_draft).sum()), "violations of", len(R), "(uninformative here because the true tail weight is far below e^{-c})")
g = R.groupby(["family", "window"]).agg(D_mean=("D", "mean"), D_max=("D", "max"), plain=("plain_cert", "mean"), OmegaS=("OmegaS", "mean"),
                                        Q_over_qmin=("Q_over_qmin", "max"), tail_max=("tail", "max"), bnd_corr=("bound_corrected", "mean"), bnd_draft=("bound_draft", "mean"))
print(g.to_string(float_format=lambda v: f"{v:.3g}"))
print(f"   S_c fraction of enclosure: {R.Ecut_frac.iloc[0]:.3f} (ising), {R[R.family=='tfim'].Ecut_frac.iloc[0]:.3f} (tfim)")
R.to_csv("results/audit_truncated_certificate_B32.csv", index=False)

# synthetic counter-example to the draft's tail constant: q = 0 on the tail (never accepted), Omega_S = 0
for n_, c_ in [(8, 10.0), (4, 3.0)]:
    E = np.arange(2 ** n_, dtype=float)  # one state per integer energy
    beta = 1.0
    p = np.exp(-beta * E); p /= p.sum()
    Ecut = (n_ * np.log(2) + c_) / beta
    tail = p[E > Ecut].sum()
    q = np.where(E > Ecut, 0.0, 1.0)
    pt = p * q; pt /= pt.sum()
    D = T.trace_distance_diag(p, pt)
    print(f"   synthetic (n={n_}, c={c_}): tail weight {tail:.3e} <= e^-c {np.exp(-c_):.3e}; D_tr = {D:.3e}; draft bound (1/2)e^-c(1+0) = {0.5*np.exp(-c_):.3e}; corrected e^-c = {np.exp(-c_):.3e}")
# the same with a dense tail at the cut (worst case saturating the proposition): 2^n - 1 states at E = Ecut+, one ground state
n_, c_ = 6, 2.0
E = np.concatenate([[0.0], np.full(2 ** n_ - 1, (n_ * np.log(2) + c_) * 1.0000001)])
p = np.exp(-E); p /= p.sum(); tail = p[1:].sum()
for Q in (0.0, 5.0):
    q = np.where(E > 0, Q, 1.0); pt = p * q; pt /= pt.sum(); D = T.trace_distance_diag(p, pt)
    draft = 0.5 * np.exp(-c_) * (1 + Q); corr = np.exp(-c_) * (1 + Q / (1 - np.exp(-c_)))
    print(f"   saturated tail (n={n_}, c={c_}, Q={Q}): tail={tail:.4e} (e^-c={np.exp(-c_):.4e})  D_tr={D:.4e}  draft bound={draft:.4e} {'VIOLATED' if D > draft else 'ok'}  corrected bound={corr:.4e} {'VIOLATED' if D > corr else 'ok'}")
    OUT.append((f"1_draft_truncated_constant_Q={Q}", D <= draft, "draft (1/2)e^-c(1+Q/qmin) is violated by an explicit instance"))

print("\nSUMMARY")
for n, ok, dd in OUT:
    print(f"  [{'PASS' if ok else 'FAIL'}] {n}")
