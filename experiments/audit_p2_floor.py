"""audit_p2_floor.py -- Phase 2, items 1(e), 1(f), 2: the boundary-floor proposition against stored windows, the E1
Model-A LP rows (log(2-delta) certification, dual multipliers), the Model-B local bound, and the E1 CSV facts quoted
in the paper (Cheb+ramp ramp size, far shares, certification flags).  Light compute.  Run from experiments/.
"""
from __future__ import annotations
import numpy as np, pandas as pd
import taqpe as T
from exp12_windows import make_setup

OUT = []
def rep(name, ok, detail):
    OUT.append((name, ok, detail)); print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

def kappa_of(f, S):
    """kappa(Delta) for real offsets Delta (bins), N-periodic: K(j|E) = kappa(j - x(E))."""
    f = T.normalize(f); N = S.N; t = np.arange(N)
    return lambda D: np.abs(np.sum(f[:, None] * np.exp(-2j * np.pi * t[:, None] * np.atleast_1d(D)[None, :] / N), axis=0)) ** 2 / N

def modelA_edge_quantities(f, S):
    N, g = S.N, S.g
    jlo = int(np.ceil(g * N - 1e-9)); a = jlo - g * N; nP = N - 2 * jlo + 1
    k = kappa_of(f, S)
    kap_lt = float(k(a - np.arange(1, jlo + 1)).sum())
    w_min = float(k(a + np.arange(nP, nP + jlo - 1)).sum()) if jlo >= 2 else 0.0
    kap_gt = float(k(np.arange(1, jlo) - a).sum()) if jlo >= 2 else 0.0
    w_max = float(k(np.arange(jlo, 2 * jlo) - a).sum())
    eta = S.eta
    eps_plus = np.exp(-eta * (a + nP - jlo))
    floor_i = 1 + (np.exp(eta * (1 - a)) * kap_lt - eps_plus) / (1 - kap_lt - w_min)
    return dict(a=a, jlo=jlo, nP=nP, kap_lt=kap_lt, w_min=w_min, kap_gt=kap_gt, w_max=w_max, eps_plus=eps_plus, floor_i=max(floor_i, 1.0),
                sym_identity_dev=abs(kap_gt - (kap_lt - float(k(np.array([a - jlo]))[0]))))

# ---------------------------------------------------------------- (e) floor proposition on stored Model-A windows
print("(e) Proposition prop:app-floor (i) on stored Model-A windows: e^Omega_A >= floor_i; kappa_<(a) vs 1/2; symmetric identity")
e1 = pd.read_csv("results/aistats/e1_eta_sweep.csv")
v02 = pd.concat([pd.read_csv("results/exp12_windows.csv"), pd.read_csv("results/exp12_extra.csv")], ignore_index=True)
e8 = pd.read_csv("results/aistats/e8_N64.csv")
rows = []
def check_row(N, B, g, wname, f, om):
    S = T.Setup(N, B, g); q = modelA_edge_quantities(f, S)
    rows.append(dict(N=N, B=B, g=g, window=wname, Omega=om, **q, holds=np.exp(om) >= q["floor_i"] * (1 - 1e-9), symmetric=bool(np.abs(np.imag(f)).max() < 1e-12 or np.abs(np.imag(f * np.conj(f[0]))).max() < 1e-9)))
for _, r in e1[(e1.model == "A") & e1.Omega_val.notna()].iterrows():
    key = f"N32_B{r.B}_g0.1_A__{r.window}.npy"
    for d in ("results/aistats/windows/", "results/windows/"):
        try:
            f = np.load(d + key); break
        except FileNotFoundError:
            f = None
    if f is None or r.window in ("rect",) and False:
        continue
    check_row(32, float(r.B), 0.1, r.window, f, float(r.Omega_val))
for _, r in v02[(v02.model == "A") & v02.Omega_val.notna() & (v02.N.isin([16, 64]) | ((v02.N == 32) & (v02.g != 0.1)))].iterrows():
    key = f"N{int(r.N)}_B{r.B}_g{r.g}_A__{r.window}.npy"
    try:
        f = np.load("results/windows/" + key)
    except FileNotFoundError:
        continue
    check_row(int(r.N), float(r.B), float(r.g), r.window, f, float(r.Omega_val))
for _, r in e8[(e8.model == "A") & e8.Omega_val.notna()].iterrows():
    key = f"N64_B{r.B}_g0.1_A__{r.window}.npy"
    try:
        f = np.load("results/aistats/windows/" + key)
    except FileNotFoundError:
        continue
    check_row(64, float(r.B), 0.1, r.window, f, float(r.Omega_val))
R = pd.DataFrame(rows)
R.to_csv("results/audit_p2_floor.csv", index=False)
rep("e_floor_i_holds_for_all_stored_ModelA_windows", bool(R.holds.all()), f"{int((~R.holds).sum())} violations of {len(R)}; min e^Omega/floor_i = {(np.exp(R.Omega)/R.floor_i).min():.4f}")
symm = R[R.window.isin(["kaiser_tuned", "cheb_tuned", "dpss_tuned", "rect", "hann", "hamming", "sine", "gauss_tuned", "dpss_NW1", "dpss_NW2"])]
rep("e_symmetric_identity kappa_>=kappa_<-kappa(a-jlo)", bool((symm.sym_identity_dev < 1e-10).all()), f"max dev {symm.sym_identity_dev.max():.1e} over {len(symm)} symmetric windows")
tap = symm[symm.window.isin(["kaiser_tuned", "cheb_tuned", "dpss_tuned"])]
for (N, g), s in tap.groupby(["N", "g"]):
    print(f"   N={N} g={g}: a={s.a.iloc[0]:.2f}  kappa_<(a) of tuned symmetric tapers: min {s.kap_lt.min():.3f} max {s.kap_lt.max():.3f}  -> {'>= 1/2' if s.kap_lt.min() >= 0.5 else '< 1/2 for some'};  Omega min {s.Omega.min():.4f}")
ok_half = bool((tap[(tap.g == 0.1) & (tap.N.isin([32, 64]))].kap_lt >= 0.5).all()) and bool((tap[(tap.N == 16) | ((tap.N == 32) & (tap.g == 0.05))].kap_lt < 0.5).all())
rep("e_kappa_<_ge_half_at_(32|64,0.1)_and_lt_half_at_a=0.4", ok_half, "see per-geometry lines above")
lp = R[R.window.isin(["lp_farconstrained", "taskaware", "best_found", "pure_opt_complex"])]
print(lp[["N", "B", "g", "window", "Omega", "a", "kap_lt", "kap_gt", "w_min", "floor_i"]].to_string(float_format=lambda v: f"{v:.4g}", index=False))

# ---------------------------------------------------------------- (f) E1 Model-A LP rows: log(2-delta), dual multipliers, certification flags
print("\n(f) E1 Model-A LP rows (N=32, g=0.1)")
lpA = e1[(e1.model == "A") & (e1.window == "lp_farconstrained") & e1.Omega_lp.notna()][["B", "Omega_lp", "Omega_exact_r", "Omega_dual_lb", "Omega_val", "far_share", "lp_pmin", "lp_repair", "lp_settings"]]
lpA["exp(Omega_lp)"] = np.exp(lpA.Omega_lp); lpA["gap_rel"] = (lpA.Omega_exact_r - lpA.Omega_lp).abs() / lpA.Omega_lp
lpA["exp(dual_lb)"] = np.exp(lpA.Omega_dual_lb)
print(lpA.to_string(float_format=lambda v: f"{v:.6g}", index=False))
rep("f_ModelA_Omega_lp=log(2-delta)_for_B<=8", bool((np.abs(lpA[lpA.B <= 8]["exp(Omega_lp)"] - 1.999) < 2e-4).all()), f"exp(Omega_lp) = {lpA[lpA.B<=8]['exp(Omega_lp)'].round(5).tolist()} (2-delta = 1.999)")
rep("f_ModelA_certified_B=1,2,4_gap<=5e-4,B=8_gap~4%", bool((lpA[lpA.B <= 4].gap_rel <= 1e-3).all()) and 0.03 < float(lpA[lpA.B == 8].gap_rel.iloc[0]) < 0.05, f"gaps {lpA.gap_rel.round(5).tolist()}")
rep("f_dual_lb_column=sum(lambda)=2 (i.e. exceeds LP value by delta*sum(xi)=delta)", bool((np.abs(lpA[lpA.B <= 8]['exp(dual_lb)'] - 2.0) < 2e-3).all()), f"exp(Omega_dual_lb) = {lpA[lpA.B<=8]['exp(dual_lb)'].round(5).tolist()}")
lpB = e1[(e1.model == "B") & (e1.window == "lp_farconstrained") & e1.Omega_lp.notna()][["B", "Omega_lp", "Omega_exact_r", "Omega_val", "far_share"]]
print(lpB.to_string(float_format=lambda v: f"{v:.4g}", index=False))
rep("f_no_ModelB_N32_row_certified", bool((lpB.Omega_lp <= 1e-5).all()), f"max Omega_lp = {lpB.Omega_lp.max():.2e}")

# ---------------------------------------------------------------- Model-B local bound (Prop prop:app-modelB (ii)) on stored Model-B windows
print("\nModel-B local bound Omega_B <= Omega_Lambda + sup Lambda_out / inf Lambda (N=32, g=0.1, m=3)")
viol = 0; n = 0
for _, r in e1[(e1.model == "B") & e1.Omega_val.notna() & (e1.B <= 16)].iterrows():
    key = f"N32_B{r.B}_g0.1_B3__{r.window}.npy"; f = None
    for d in ("results/aistats/windows/", "results/windows/"):
        try:
            f = np.load(d + key); break
        except FileNotFoundError:
            pass
    if f is None:
        continue
    S = make_setup(32, float(r.B), 0.1, "B", 3); N = S.N; g = S.g; jlo = S.jlo; eta = S.eta
    k = kappa_of(f, S); Mm = g * N - jlo; Mp = g * N - 1
    xs = np.linspace(g * N, N - g * N, 4 * N + 1)
    Lam = np.zeros_like(xs); Lout = np.zeros_like(xs)
    for i, x in enumerate(xs):
        j = np.arange(jlo, N); off = j - x; w = k(off) * np.exp(-eta * off)
        inn = (off >= -Mm - 1e-12) & (off <= Mp + 1e-12)
        Lam[i] = w[inn].sum(); Lout[i] = w[~inn].sum()
    OmL = np.log(Lam.max() / Lam.min()); bound = OmL + Lout.max() / Lam.min()
    n += 1; viol += int(r.Omega_val > bound * (1 + 1e-9))
    if r.window in ("kaiser_tuned", "cheb_tuned", "taskaware"):
        print(f"   B={r.B:g} {r.window:14s}: Omega_B={r.Omega_val:.3e}  Omega_Lambda={OmL:.3e}  sup Lout/inf Lam={Lout.max()/Lam.min():.3e}  bound={bound:.3e}  ratio bound/Omega={bound/max(r.Omega_val,1e-300):.1f}")
rep("modelB_local_bound_holds", viol == 0, f"{viol} violations of {n} stored Model-B windows (bound loose by 1e1-1e4 as THEORY_NOTES says)")

# ---------------------------------------------------------------- E1 facts quoted in the paper
print("\nE1 facts: Cheb+ramp ramp size (paper: 'Chebyshev with a one-bin ramp'), Model-A ramped tapers vs floor")
cr = e1[(e1.model == "B") & (e1.window == "cheb_ramp")][["B", "Omega_val", "ramp_bins", "param", "far_share"]]
print(cr.to_string(float_format=lambda v: f"{v:.4g}", index=False))
ra = e1[(e1.model == "A") & e1.window.isin(["kaiser_ramp", "dpss_ramp", "cheb_ramp"])][["B", "window", "Omega_val", "far_share"]]
print(ra[ra.Omega_val < 0.6926].to_string(float_format=lambda v: f"{v:.4g}", index=False))
print("   (Model-A ramped tapers ABOVE the floor but with far share > 1e-3:)")
print(ra[(ra.Omega_val >= 0.6926)].to_string(float_format=lambda v: f"{v:.4g}", index=False))

print("\nSUMMARY")
for n_, ok, d in OUT:
    print(f"  [{'PASS' if ok else 'FAIL'}] {n_}")
