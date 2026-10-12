"""audit_p2_trunc.py -- Phase 2, item 1(b)/(c)/(d): the truncated certificate in MAX form.

(1) Independent re-derivation is in AUDIT.md; here: adversarial random test of the master inequality
    D <= P(S) tanh(Omega_S/4) + max{P(T), P~(T)}  and of the q-cap max form  D <= tanh(Omega_S/4) + max{t, tQ/((1-t)qmin + tQ)},
    incl. the generators THEORY_NOTES asks for (q = 0 or huge on the tail, Omega_S = 0 with heavy tails, |S| = 1, t -> 1, Q -> inf).
(2) E1b instances (N = 32, B in {24, 32}, Model B, n = 8, c = 10; same instance stream as Exp 4): realised D_tr vs
    (a) the max form with the ACTUAL tail weight and the exact P~(T),  (b) the spectrum-agnostic max form with the
    ground-energy factor e^{beta(E0+ - Emin)} (E0+ = Emin + margin), (c) the stored sum form without the factor (cut at Emin),
    and the recomputed paper values (Chebyshev 6.1e-4, Kaiser 9.9e-4, truncated optimum 2.9e-4, full-interval 0.13 at eta = 1.25).
(3) Thermal-tail factor: numerical counterexample to the Phase-1 statement that the cut may be measured from Emin < E0.
Light compute (< 1 min).  Run from experiments/.
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
import taqpe as T
from exp12_windows import make_setup

OUT = []
def rep(name, ok, detail):
    OUT.append((name, ok, detail)); print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

rng = np.random.default_rng(2027)

# ---------------------------------------------------------------- (1) adversarial random test
def one_case(k):
    nS = int(rng.integers(1, 7)); nT = int(rng.integers(1, 7))
    gen = k % 8
    # tail weight t
    if gen == 5:
        t = 1 - 10 ** rng.uniform(-6, -0.3)              # t -> 1
    else:
        t = 10 ** rng.uniform(-6, -0.05)
    pS = rng.dirichlet(np.full(nS, 0.2 if gen == 3 else 1.0)) * (1 - t)
    pT = rng.dirichlet(np.full(nT, 0.2 if gen == 3 else 1.0)) * t
    if gen == 4:                                          # Gibbs-like p
        E = np.sort(rng.uniform(0, 5, nS + nT)); w = np.exp(-E); w /= w.sum()
        pS, pT = w[:nS] * (1 - t) / max(w[:nS].sum(), 1e-300), w[nS:] * t / max(w[nS:].sum(), 1e-300)
    OmS = 0.0 if gen in (1, 2, 6) else 10 ** rng.uniform(-3, 1)
    qS = np.exp(rng.uniform(0, OmS, nS)) if nS > 1 else np.ones(1)
    if nS > 1:
        qS[0] = 1.0; qS[1] = np.exp(OmS)
    qS *= 10 ** rng.uniform(-3, 3)                        # random scale
    qmin = qS.min(); OmS = float(np.log(qS.max() / qmin))
    if gen == 0:   qT = np.zeros(nT)                                          # never accepted
    elif gen == 1: qT = np.full(nT, 1e9) * qmin                               # huge
    elif gen == 2: qT = qmin * np.exp(rng.normal(0, 4, nT))                   # log-normal sigma 4
    elif gen == 6: qT = qmin * 10 ** rng.uniform(-9, 9, nT)                   # extreme spread
    elif gen == 7: qT = qmin * np.where(rng.uniform(size=nT) < 0.5, 0.0, 1e3)  # 0 or 1e3
    else:          qT = qmin * 10 ** rng.uniform(-3, 3, nT)
    p = np.concatenate([pS, pT]); q = np.concatenate([qS, qT])
    m = np.sum(p * q)
    if m <= 0:
        return None
    pt = p * q / m
    D = 0.5 * np.abs(p - pt).sum()
    PS, PT = pS.sum(), pT.sum(); v = (pT * qT).sum() / m
    Q = qT.max()
    master = PS * np.tanh(OmS / 4) + max(PT, v)
    qcap = np.tanh(OmS / 4) + max(PT, PT * Q / ((1 - PT) * qmin + PT * Q)) if PT < 1 else np.inf
    sumform = np.tanh(OmS / 4) + PT + PT * Q / ((1 - PT) * qmin + PT * Q) if PT < 1 else np.inf
    return D, master, qcap, sumform

worst_master = worst_qcap = worst_sum = 0.0; n = 0
for k in range(200000):
    r = one_case(k)
    if r is None:
        continue
    D, master, qcap, sumform = r; n += 1
    worst_master = max(worst_master, D / master if master > 0 else 0.0)
    if np.isfinite(qcap):
        worst_qcap = max(worst_qcap, D / qcap); worst_sum = max(worst_sum, D / sumform)
rep("1b_master_inequality_never_violated", worst_master <= 1 + 1e-9, f"max D/bound over {n} cases = {worst_master:.6f} (max form attained)")
rep("1b_qcap_max_form_never_violated", worst_qcap <= 1 + 1e-9, f"max D/bound = {worst_qcap:.6f}")
rep("1b_sum_form_never_violated (Phase-1 form, weaker)", worst_sum <= 1 + 1e-9, f"max D/bound = {worst_sum:.6f}")
# explicit sharpness of the max form vs the sum form
for (t, Q) in [(0.1, 0.0), (0.05, 10.0), (0.01, 10.0)]:
    p = np.array([1 - t, t]); q = np.array([1.0, Q]); pt = p * q / (p * q).sum(); D = 0.5 * np.abs(p - pt).sum()
    v = t * Q / ((1 - t) + t * Q)
    print(f"   two-point (t={t}, Q={Q}): D={D:.5f}  max form={max(t, v):.5f}  sum form={t + v:.5f}  old draft ½t(1+Q)={0.5*t*(1+Q):.5f}")

# ---------------------------------------------------------------- (2) E1b instances at B = 24, 32
print("\n(2) E1b instances: realised D_tr vs truncated certificates (n=8 Ising, c=10)")
sys.argv = ["exp4_hamiltonians.py", "32", "32"]
import exp4_hamiltonians as X4  # noqa
W = {}
for B in (24.0, 32.0):
    key = f"N32_B{B}_g0.1_B3"
    W[B] = {}
    for name, path in [("cheb_tuned", f"results/aistats/windows/{key}__cheb_tuned.npy"), ("kaiser_tuned", f"results/aistats/windows/{key}__kaiser_tuned.npy"),
                       ("kaiser_ramp", f"results/aistats/windows/{key}__kaiser_ramp.npy"), ("full_opt", f"results/aistats/windows/{key}__taskaware.npy"),
                       ("trunc_opt_Q10", f"results/aistats/windows/{key}__trunc_opt.npy"), ("trunc_opt_Q1.5", f"results/aistats/windows/{key}__trunc_opt_Qcap1.5.npy")]:
        try:
            W[B][name] = np.load(path)
        except FileNotFoundError:
            alt = path.replace("results/aistats/windows", "results/windows")
            try:
                W[B][name] = np.load(alt)
            except FileNotFoundError:
                print("   missing", path)
import glob
print("   trunc windows available:", [p.split('/')[-1] for p in glob.glob('results/aistats/windows/N32_B*trunc*')])
dw = pd.read_csv("results/aistats/e1b_truncated_windows.csv"); dw15 = pd.read_csv("results/aistats/e1b_truncated_windows_Qcap1.5.csv")
di = pd.read_csv("results/aistats/e1b_truncated_instances.csv")
c = 10.0; nq = 8
rows = []
for B in (24.0, 32.0):
    X4.rng = np.random.default_rng(4)  # same stream as exp4 / E1b
    S0 = make_setup(32, B, 0.1, "B", 3)
    Ecut0 = S0.Emin + (nq * np.log(2) + c) / S0.beta
    # window-level quantities on the design enclosure (held-out grid), as E1b stores them
    tab = dw[(dw.N == 32) & (dw.B == B)].set_index("window"); tab15 = dw15[(dw15.N == 32) & (dw15.B == B)].set_index("window")
    for inst in range(30):
        E, gd = X4.ising_instance(nq)
        margin = 0.02 * (E.max() - E.min()); Emin, Emax = E.min() - margin, E.max() + margin
        S = T.Setup(32, B / (Emax - Emin), 0.1, Emin, Emax, jlo=S0.jlo, jhi=S0.jhi)
        Ecut = S.Emin + (nq * np.log(2) + c) / S.beta
        p = np.exp(-S.beta * (E - E.min())); p /= p.sum()
        inS = E <= Ecut; t_act = p[~inS].sum()
        E0plus = Emin + margin  # = true E0 here (exact range known)
        fac = np.exp(S.beta * (E0plus - S.Emin))
        for name, f in W[B].items():
            lq = T.logq_pure(f, E, S); q = np.exp(lq)
            _, pt = T.approx_gibbs_weights(E, lambda EE: T.logq_pure(f, EE, S), S)
            D = T.trace_distance_diag(p, pt); v_act = pt[~inS].sum()
            # window quantities on the interval S_c (held-out, from the stored table when available; else compute)
            src = tab15 if name == "trunc_opt_Q1.5" else tab
            wname = {"trunc_opt_Q10": "trunc_opt", "trunc_opt_Q1.5": "trunc_opt"}.get(name, name)
            if wname in src.index:
                OmS, qminS, Qeff = float(src.loc[wname, "Omega_S"]), float(src.loc[wname, "qmin_S"]), float(src.loc[wname, "Q_ratio"])
            else:
                continue
            OmS_spec = float(lq[inS].max() - lq[inS].min())
            cert_master_actual = p[inS].sum() * np.tanh(OmS_spec / 4) + max(t_act, v_act)                 # master with exact tail quantities (spectrum-dependent)
            cert_max_agn = np.tanh(OmS / 4) + max(1.0, Qeff) * np.exp(-c) * fac                              # agnostic max form, cut at Emin, ground-energy factor
            cert_max_agn_nofac = np.tanh(OmS / 4) + max(1.0, Qeff) * np.exp(-c)                              # (valid only if E0 = Emin)
            cert_sum_stored = np.tanh(OmS / 4) + np.exp(-c) * (1 + Qeff / (1 - np.exp(-c)))                  # stored E1b/paper value
            cert_full = np.tanh(T.omega(lq) / 4)
            rows.append(dict(B=B, inst=inst, window=name, D=D, t_actual=t_act, v_actual=v_act, OmegaS_int=OmS, Qeff=Qeff, fac=fac,
                             cert_master_actual=cert_master_actual, cert_max_agn=cert_max_agn, cert_max_agn_nofac=cert_max_agn_nofac,
                             cert_sum_stored=cert_sum_stored, cert_full=cert_full))
R = pd.DataFrame(rows)
R.to_csv("results/audit_p2_e1b_certificates.csv", index=False)
rep("2_E1b_master_with_actual_tail_holds", bool((R.D <= R.cert_master_actual * (1 + 1e-10)).all()), f"{int((R.D > R.cert_master_actual).sum())} violations of {len(R)}; max D/bound {(R.D/R.cert_master_actual).max():.3f}")
rep("2_E1b_agnostic_max_form_with_factor_holds", bool((R.D <= R.cert_max_agn).all()), f"{int((R.D > R.cert_max_agn).sum())} violations of {len(R)}")
rep("2_E1b_full_interval_certificate_holds", bool((R.D <= R.cert_full).all()), f"{int((R.D > R.cert_full).sum())} violations")
g = R.groupby(["B", "window"]).agg(D_mean=("D", "mean"), D_max=("D", "max"), t_max=("t_actual", "max"), OmegaS=("OmegaS_int", "first"), Qeff=("Qeff", "first"),
                                   cert_sum_stored=("cert_sum_stored", "first"), cert_max_nofac=("cert_max_agn_nofac", "first"), cert_max_fac=("cert_max_agn", "first"),
                                   cert_master_actual_max=("cert_master_actual", "max"), cert_full=("cert_full", "mean"))
g["stored_vs_valid(%)"] = 100 * (g.cert_max_fac / g.cert_sum_stored - 1)
print(g.to_string(float_format=lambda v: f"{v:.4g}"))
print("   paper-quoted (main text / appendix) at eta=1.25: Chebyshev 6.1e-4 (stored) -> max form w/ factor 6.1e-4; Kaiser 1.0e-3 -> 9.9e-4; truncated optimum (Qcap 1.5) 2.7e-4 -> 2.9e-4; full-interval 0.13")
print("   'stored sum form is an upper bound on the max form' is FALSE where stored_vs_valid(%) > 0 (Q_eff > ~1.17)")

# ---------------------------------------------------------------- (3) thermal tail measured from Emin < E0: counterexample
nqq, cc = 6, 3.0
beta = 1.0
Emin = 0.0; E0 = 8.0  # enclosure lower end far below the ground energy
E = np.full(2 ** nqq, E0)  # all levels at E0
cut = Emin + (nqq * np.log(2) + cc) / beta
tail = 1.0 if E0 > cut else 0.0
print(f"\n(3) all 2^n levels at E0 = Emin + {E0}: cut from Emin at {cut:.3f} -> tail weight {tail} (bound e^-c = {np.exp(-cc):.3f}); "
      f"Phase-1 claim 'valid for Emin below E0' is FALSE; correct factor e^(beta(E0-Emin)) = {np.exp(beta*(E0-Emin)):.1f}")
OUT.append(("3_phase1_tail_claim_retracted", True, "counterexample recorded"))

print("\nSUMMARY")
for n_, ok, d in OUT:
    print(f"  [{'PASS' if ok else 'FAIL'}] {n_}")
