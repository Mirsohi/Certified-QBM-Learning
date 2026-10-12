"""AISTATS E1b -- the thermally truncated objective at large eta.

Truncated design problem (Draft v0.2, Sec. "thermally truncated objective"): for n-qubit Hamiltonians the Gibbs weight
above E_min + (n ln 2 + c)/beta is <= e^{-c}.  With S_c = [E_min, E_min + (n ln2 + c)/beta] (n = 8, c = 10 here):
      minimise  R   s.t.  1 <= q_i <= R                        (E_i in S_c)
                          W_i <= Q_cap R e^{-(n ln2 + c)}      (E_i above S_c; W = e^{-beta(E-Emin)} q = accepted weight)
                          qfar_i <= far_delta q_i              (E_i in S_c; far_D = 4, far_delta = 1e-3)
                          p_r(theta_k) >= 0                    (positivity, cutting planes at the exact minima of p)
which is linear in the autocorrelation r (autocorr_lp.q_linear_map / qfar_linear_map / p_linear_map, HiGHS, exactly
as autocorr_lp.solve_lp).
Deviation 0 (cap on the accepted weight, not on q): the brief's cap q_i <= Q_cap R above S_c is replaced by the cap on the
accepted weight W_i = e^{-beta(E_i - Emin)} q_i, i.e. q_i <= Q_cap R e^{beta(E_i - E_cut)}.  It gives the SAME thermal-tail
certificate (the tail bound counts at most 2^n levels above S_c, each with accepted weight <= Q_cap q_min e^{-(n ln2+c)},
so the spurious accepted weight above S_c is <= Q_cap q_min e^{-c}), but it is O(1)-conditioned: a cap on q(E) itself
near E_max involves kernel entries of size ~e^{-B} amplified by e^{B}, which change by O(1) under 1e-6 changes of the
window at B = 32 (measured), so neither the LP nor the f-domain optimiser can handle it -- the same mechanism that
makes the full-interval LP unreliable beyond B ~ 8.  Certificates stored (Q_eff = max_{E > E_cut} q(E) e^{-beta(E - E_cut)} / q_min(S_c), = Q/q_min at E_cut, relaxed above it):
  cert_trunc      = tanh(Omega_S/4) + e^{-c} (1 + Q_eff)                      -- SUM form with the cut at Emin; valid only if the
                                                                                 ground energy E_0 equals Emin (Phase-2 audit P2.6 item 1)
  cert_trunc_max  = tanh(Omega_S/4) + max{1, Q_eff} e^{-c} e^{beta (E_0^+ - Emin)} -- MAX form of Cor. cor:app-recipe, the valid
                                                                                 spectrum-agnostic certificate with E_0^+ = Emin + 0.02 range
                                                                                 (factor e^{0.02 B/1.04} = 1.85 at B = 32, 1.59 at B = 24).
  THE PAPER QUOTES cert_trunc_max.

Deviation 1 (far-leakage constraint on S_c only, not on all E_i as in the brief): above S_c the only requirement is the
cap q <= Q_cap q_min, so a far-leakage constraint there adds nothing to the truncated certificate, and at B >= 24 it is
not satisfiable by any window (tuned Kaiser has far_share = 0.9999 at N = 32, B = 32 because 1e-12 sidelobes are
amplified by e^{32}; even the best full-interval window has 0.12).
Deviation 2 (configurations): S_c has length (n ln2 + c)/B in enclosure units = 15.55/B, so for B <= 8 (where the
double-precision LP is reliable) S_c covers the WHOLE enclosure (194 % at B = 8) and the truncated LP coincides with the
full-interval LP; the truncation is a strict sub-problem only for B > 15.5.  We therefore (i) run the r-domain LP at the
configurations named in the brief, (N, B) = (8, 8) and (16, 8), as a consistency check (it must reproduce the
far-constrained full-interval optimum), (ii) run it at (32, 24) and (32, 32) where truncation bites and test its
reliability against the exact evaluation of its own solution (with default and tightened HiGHS tolerances), and (iii)
solve the same truncated problem in the f domain with taqpe.optimize_pure_truncated in an augmented-Lagrangian-style
schedule (far_mu and cap_mu increased geometrically over 4 stages, window renormalised after each stage) from tuned
Kaiser, Kaiser+ramp, tuned Chebyshev, DPSS+ramp and the full-interval task-aware window.  Whichever of (ii)/(iii)
gives a valid window with the smaller held-out Omega_S is reported as "trunc_opt".

Evaluation: Omega_S on a dense held-out grid of S_c (with endpoint refinement), Omega on the full enclosure, Q/q_min,
far_share, the truncated certificate, and the realised trace distance on 30 random sparse Ising instances with n = 8
(exp4_hamiltonians.ising_instance / metrics; enclosure = exact spectral range + 2 %), for tuned Kaiser, tuned
Chebyshev, Kaiser+ramp, the full-interval task-aware optimum (E1 result) and trunc_opt.  Bonus: additive-floor
sensitivity of Omega_S versus Omega_full (the truncated objective needs kernel precision e^{-(n ln2 + c)} instead of e^{-B}).

Outputs: results/aistats/e1b_truncated_windows.csv, e1b_truncated_instances.csv, e1b_truncated_lp.csv,
         e1b_truncated_floor.csv; figures/aistats/fig_e1b_truncated.{pdf,png}
Usage: python aistats_e1b_truncated.py [--quick]
"""
from __future__ import annotations
import argparse, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import aistats_common as A
import taqpe as T
import autocorr_lp as L

_argv = sys.argv; sys.argv = [sys.argv[0]]
import exp4_hamiltonians as X4  # noqa: E402  (parses sys.argv at import; defaults N=32, B=8 are irrelevant here)
sys.argv = _argv

g = 0.1
N_QUBITS, C_TAIL, Q_CAP = 8, 10.0, 10.0
# Ground-energy margin of the instance enclosure (exp4 convention: Emin = E_0 - 0.02*range, DeltaE = 1.04*range), so that
# beta (E_0^+ - Emin) = B * 0.02/1.04 for the spectrum-agnostic certificate (Cor. cor:app-recipe of the theory appendix).
E0_PLUS_FRAC = 0.02 / 1.04
FAR_D, FAR_DELTA = 4.0, 1e-3
CONFIGS = [(8, 8.0), (16, 8.0), (16, 16.0), (32, 24.0), (32, 32.0)]


def thermal_cut(S):
    """Upper end of S_c in enclosure units."""
    return S.Emin + (N_QUBITS * np.log(2) + C_TAIL) / S.beta


def solve_lp_truncated(S, Etrain, E_cut, Q_cap=Q_CAP, pos_mult=64, max_cuts=8, method="highs-ds", prune=1e-13, pos_tol=1e-10,
                       far_D=FAR_D, far_delta=FAR_DELTA, tol=None, wform=False):
    """Truncated r-domain LP (see module docstring).  Mirrors autocorr_lp.solve_lp.
    wform=True writes the S_c rows as b_i <= W_i <= R b_i (accepted weight, O(1/N) coefficients) instead of 1 <= q_i <= R."""
    N = S.N
    Aq = L.q_linear_map(S, Etrain)
    Af = L.qfar_linear_map(S, Etrain, far_D)
    low = Etrain <= E_cut + 1e-12
    Aqp = Aq.copy(); Aqp[np.abs(Aqp) < prune * np.abs(Aqp).max(axis=1, keepdims=True)] = 0.0
    Afp = Af.copy(); Afp[np.abs(Afp) < prune * np.maximum(np.abs(Afp).max(axis=1, keepdims=True), 1e-300)] = 0.0
    nvar = 2 * N - 1
    c = np.zeros(nvar + 1); c[-1] = 1.0
    bounds = [(0, None)] + [(None, None)] * (nvar - 1) + [(1.0, None)]
    bE = np.exp(-S.beta * (Etrain - S.Emin))                                                          # ideal weight
    AW = Aqp * bE[:, None]                                                                             # W_i = AW x
    if wform:
        G1 = np.hstack([-AW[low], np.zeros((low.sum(), 1))]); h1 = -bE[low]                            # W >= b on S_c
        G2 = np.hstack([AW[low], -bE[low][:, None]]); h2 = np.zeros(low.sum())                         # W <= R b on S_c
    else:
        G1 = np.hstack([-Aqp[low], np.zeros((low.sum(), 1))]); h1 = -np.ones(low.sum())                # q >= 1 on S_c
        G2 = np.hstack([Aqp[low], -np.ones((low.sum(), 1))]); h2 = np.zeros(low.sum())                 # q <= R on S_c
    tail = np.exp(-(N_QUBITS * np.log(2) + C_TAIL))
    G3 = np.hstack([AW[~low], -Q_cap * tail * np.ones(((~low).sum(), 1))]); h3 = np.zeros((~low).sum())  # W <= Q_cap R e^{-(n ln2+c)} above
    G4 = np.hstack([-AW[~low], np.zeros(((~low).sum(), 1))]); h4 = np.zeros((~low).sum())              # W >= 0 above
    G5 = np.hstack([(Afp - far_delta * Aqp)[low], np.zeros((low.sum(), 1))]); h5 = np.zeros(low.sum())  # far share <= delta on S_c
    Gq, hq = np.vstack([G1, G2, G3, G4, G5]), np.concatenate([h1, h2, h3, h4, h5])
    thetas = np.linspace(0, 2 * np.pi, pos_mult * N, endpoint=False)
    options = {} if tol is None else {"primal_feasibility_tolerance": tol, "dual_feasibility_tolerance": tol}
    out = {"success": False}
    n_cuts, pmin, res = 0, None, None
    for it in range(max_cuts + 1):
        Ap = L.p_linear_map(N, thetas)
        Gp = np.hstack([-Ap, np.zeros((Ap.shape[0], 1))]); hp = np.zeros(Ap.shape[0])
        res = linprog(c, A_ub=np.vstack([Gq, Gp]), b_ub=np.concatenate([hq, hp]), bounds=bounds, method=method, options=options)
        out.update({"status": res.status, "message": res.message, "success": res.success})
        if not res.success:
            return out
        r = L.x_to_r(res.x[:nvar], N)
        vals, ths = L.p_negative_minima(r, tol=pos_tol * max(1.0, r[0].real))
        pmin = float(vals.min())
        if pmin >= -pos_tol * max(1.0, r[0].real):
            break
        thetas = np.concatenate([thetas, ths]); n_cuts += len(ths)
    repaired = 0.0
    if pmin < 0:
        repaired = -pmin * (1 + 1e-9) + 1e-16
        r = r.copy(); r[0] += repaired
    r_norm = r / r[0].real
    q_train = Aq @ L.r_to_x(r_norm)
    qS = q_train[low]
    Qeff = float(np.max(q_train[~low] * np.exp(-S.beta * (Etrain[~low] - E_cut))) / max(qS.min(), 1e-300)) if (~low).any() else np.nan
    out.update({"r": r_norm, "R_lp": float(res.x[-1]), "Omega_lp": float(np.log(res.x[-1])),
                "Omega_S_exact_r": T.omega(np.log(np.maximum(qS, 1e-300))),
                "Q_ratio_exact_r": Qeff,
                "p_min_final": pmin, "repair": repaired, "n_cuts": n_cuts, "n_low": int(low.sum()), "n_high": int((~low).sum())})
    return out


def eval_truncated(f, S, E_cut, mult=128):
    """Held-out Omega on S_c (dense grid + refinement of both extrema), full Omega, Q/q_min, far share."""
    f = T.normalize(f)
    lq_fn = lambda E: T.logq_pure(f, E, S)
    Efull = S.val_grid(mult)
    low = Efull <= E_cut + 1e-12
    Elow = Efull[low]
    # refine on S_c with a temporary Setup-like grid: reuse refined_omega machinery on the sub-interval
    lq = lq_fn(Elow)
    imax, imin = int(np.argmax(lq)), int(np.argmin(lq))
    dE = Elow[1] - Elow[0]
    from scipy import optimize
    def refine(i, sign):
        lo, hi = max(S.Emin, Elow[i] - dE), min(E_cut, Elow[i] + dE)
        r = optimize.minimize_scalar(lambda e: sign * float(lq_fn(np.array([e]))[0]), bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
        return sign * r.fun
    hi_v = max(refine(imax, -1.0), lq[imax]); lo_v = min(refine(imin, 1.0), lq[imin])
    om_S = float(hi_v - lo_v)
    lq_all = lq_fn(Efull)
    q_high_max = float(np.exp(lq_all[~low].max())) if (~low).any() else np.nan
    qmin_S = float(np.exp(lo_v))
    Q_plain = q_high_max / qmin_S if (~low).any() else 1.0
    Q_eff = float(np.exp(np.max(lq_all[~low] - S.beta * (Efull[~low] - E_cut)))) / qmin_S if (~low).any() else 1.0
    cert = T.trace_bound(om_S) + np.exp(-C_TAIL) * (1 + Q_eff)
    cert_max = cert_trunc_max(om_S, Q_eff, S.B)
    return {"Omega_S": om_S, "Omega_full": T.omega(lq_all), "qmin_S": qmin_S, "qmax_S": float(np.exp(hi_v)),
            "q_high_max": q_high_max, "Q_plain": Q_plain, "Q_ratio": Q_eff, "far_share": T.far_share(f, Elow, S, FAR_D),
            "far_share_full": T.far_share(f, Efull, S, FAR_D), "cert_trunc": float(cert), "cert_trunc_max": float(cert_max),
            "cert_full": T.trace_bound(T.omega(lq_all)), "frac_Sc": float(low.mean())}


def cert_trunc_max(omega_S, Q_eff, B, c=C_TAIL, e0_frac=E0_PLUS_FRAC):
    """Valid spectrum-agnostic truncated certificate (max form, Cor. cor:app-recipe):
    tanh(Omega_S/4) + max{1, Q_eff} e^{-c} e^{beta(E_0^+ - Emin)} with beta (E_0^+ - Emin) = B * e0_frac."""
    return float(np.tanh(omega_S / 4) + max(1.0, Q_eff) * np.exp(-c) * np.exp(B * e0_frac))


def add_cert_max_to_csv(path):
    """Post-processing: add/overwrite the cert_trunc_max column of a stored *_windows*.csv from its Omega_S, Q_ratio, B columns."""
    d = pd.read_csv(path)
    d["cert_trunc_max"] = [cert_trunc_max(o, q, b) for o, q, b in zip(d.Omega_S, d.Q_ratio, d.B)]
    d.to_csv(path, index=False, float_format="%.6g")
    return d


def fdomain_truncated(S, Etrain, E_cut, f0, quick=False):
    """Augmented-Lagrangian-style schedule for taqpe.optimize_pure_truncated."""
    E_low = Etrain[Etrain <= E_cut + 1e-12]
    shift = np.maximum(0.0, S.beta * (Etrain - E_cut))
    f = T.normalize(np.asarray(f0, dtype=complex))
    stages = [(1e2, 1e0), (1e3, 1e1), (1e4, 1e2), (1e5, 1e3)] if not quick else [(1e3, 1e1), (1e4, 1e2)]
    for far_mu, cap_mu in stages:
        f, _ = T.optimize_pure_truncated_aistats(S, E_low, Etrain, f, taus=(0.1, 0.03, 0.01, 0.003, 0.001), maxiter=300 if not quick else 100,
                                                 far_D=FAR_D, far_delta=FAR_DELTA, far_mu=far_mu, cap_logQ=np.log(Q_CAP), cap_mu=cap_mu,
                                                 far_on="low", cap_shift=shift)
        f = T.normalize(f)
    return f


def score(ev):
    """Feasibility-aware score: Omega_S plus penalties for the cap and the far-leakage constraint."""
    return ev["Omega_S"] + 10 * max(0.0, np.log(max(ev["Q_ratio"], 1e-300)) - np.log(Q_CAP)) ** 2 + 1e4 * max(0.0, ev["far_share"] - FAR_DELTA) ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--Qcap", type=float, default=None, help="override Q_cap (default 10)")
    ap.add_argument("--configs", default=None, help="e.g. 32:24,32:32")
    ap.add_argument("--tag", default="")
    ap.add_argument("--recompute_certs", action="store_true", help="only add cert_trunc_max to the stored windows CSVs and exit")
    a = ap.parse_args()
    if a.recompute_certs:
        for pth in [f"{A.RES}/e1b_truncated_windows.csv", f"{A.RES}/e1b_truncated_windows_Qcap1.5.csv"]:
            if A.os.path.exists(pth):
                d = add_cert_max_to_csv(pth)
                print(pth); print(d[~d.window.str.startswith("fstart")][["N", "B", "window", "Omega_S", "Q_ratio", "cert_trunc", "cert_trunc_max"]].to_string(float_format=lambda x: f"{x:.4g}"))
        return
    global Q_CAP
    if a.Qcap is not None:
        Q_CAP = a.Qcap
    tt = A.Timer()
    configs = [(16, 16.0), (32, 32.0)] if a.quick else CONFIGS
    if a.configs:
        configs = [(int(x.split(":")[0]), float(x.split(":")[1])) for x in a.configs.split(",")]
    tag = ("_quick" if a.quick else "") + a.tag
    rows, lp_rows, inst_rows, floor_rows = [], [], [], []
    for (N, B) in configs:
        S = A.make_setup(N, B, g, "B", 3)
        Etrain = S.train_grid(8)
        E_cut = thermal_cut(S)
        frac = min(1.0, (E_cut - S.Emin) / S.dE)
        cfg = {"N": N, "B": B, "g": g, "eta": S.eta, "model": "B", "m": 3, "E_cut": E_cut, "frac_Sc": frac, "bins_Sc": frac * N * (1 - 2 * g),
               "n_qubits": N_QUBITS, "c": C_TAIL, "Q_cap": Q_CAP}  # Q_CAP may be overridden by --Qcap
        print(f"[N={N} B={B:g} eta={S.eta:.3f}] S_c covers {100 * frac:.0f}% of the enclosure ({cfg['bins_Sc']:.1f} bins)  ({tt})", flush=True)
        # ---- baselines: tuned Kaiser / Chebyshev / Kaiser+ramp / DPSS+ramp and the full-interval task-aware window
        W = {}
        for name in ["kaiser_tuned", "cheb_tuned", "kaiser_ramp", "dpss_ramp"]:
            f = A.load_window(N, B, g, "B", 3, name)
            if f is None:
                f = A.get_or_make_window(N, B, g, "B", 3, name, S, Etrain)
            W[name] = T.normalize(f)
        full_opt = None
        for name in ["taskaware", "pure_opt_complex", "lp_farconstrained"]:
            f = A.load_window(N, B, g, "B", 3, name)
            if f is not None:
                full_opt = T.normalize(f); full_name = name
                break
        if full_opt is None:  # full-interval optimum via the plain f-domain optimiser (not computed before at this (N, B))
            t0 = time.time()
            best = None
            for name in ["cheb_tuned", "kaiser_ramp", "dpss_ramp"]:
                f, om = T.optimize_pure(S, Etrain, W[name], "complex", far_D=FAR_D, far_delta=FAR_DELTA, far_mu=1e4, maxiter=300)
                if best is None or om < best[0]:
                    best = (om, f)
            full_opt, full_name = T.normalize(best[1]), "full_opt_now"
            A.save_window(N, B, g, "B", 3, "full_opt", full_opt)
            print(f"  full-interval optimum computed now: Omega={best[0]:.3g} ({time.time() - t0:.0f}s)", flush=True)
        W["full_opt"] = full_opt
        for name, f in W.items():
            rows.append(dict(cfg, window=name, source=(full_name if name == "full_opt" else "stored/tuned"), **eval_truncated(f, S, E_cut)))
        # ---- (ii) r-domain truncated LP, default and tightened tolerances ------------------------------------
        cands = []
        for tol, wform in [(None, False), (1e-10, False), (1e-10, True)]:
            t0 = time.time()
            try:
                out = solve_lp_truncated(S, Etrain, E_cut, Q_cap=Q_CAP, pos_mult=64, max_cuts=8 if not a.quick else 3, tol=tol, wform=wform)
            except Exception as e:  # noqa
                out = {"success": False, "message": repr(e)[:80]}
            out = out if Q_CAP == 10.0 or not out.get("success") else out
            rec = dict(cfg, tol=("default" if tol is None else str(tol)) + ("_Wform" if wform else ""), success=out.get("success"),
                       message=str(out.get("message"))[:70], time_s=time.time() - t0)
            if out.get("success"):
                f_lp = L.spectral_factor(out["r"])
                ev = eval_truncated(f_lp, S, E_cut)
                rec.update({k: out[k] for k in ["Omega_lp", "Omega_S_exact_r", "Q_ratio_exact_r", "p_min_final", "repair", "n_cuts", "n_low", "n_high"]})
                rec.update({"Omega_S_factor": ev["Omega_S"], "Q_ratio_factor": ev["Q_ratio"], "far_share_factor": ev["far_share"]})
                rel = abs(out["Omega_S_exact_r"] - out["Omega_lp"]) / max(abs(out["Omega_lp"]), 1e-300)
                rec["reliable"] = bool(rel < 0.05 and out["Omega_lp"] > 1e-5)
                cands.append((f"lp_{rec['tol']}", f_lp, ev))
                print(f"  LP (tol={rec['tol']}): Omega_lp={out['Omega_lp']:.3g}  exact(r)={out['Omega_S_exact_r']:.3g}  Q/qmin(r)={out['Q_ratio_exact_r']:.3g}  "
                      f"factor held-out Omega_S={ev['Omega_S']:.3g} Q={ev['Q_ratio']:.3g} far={ev['far_share']:.2g}  reliable={rec['reliable']}  ({rec['time_s']:.0f}s)", flush=True)
            else:
                print(f"  LP (tol={rec['tol']}) failed: {rec['message']}", flush=True)
            lp_rows.append(rec)
        # ---- (iii) f-domain truncated optimisation, AL-style schedule -------------------------------------------
        starts = [("kaiser_tuned", W["kaiser_tuned"]), ("kaiser_ramp", W["kaiser_ramp"]), ("cheb_tuned", W["cheb_tuned"]),
                  ("dpss_ramp", W["dpss_ramp"]), ("full_opt", W["full_opt"])]
        for cname, f_lp, _ in cands:
            starts.append((cname + "_factor", f_lp))
        if a.quick:
            starts = starts[:2]
        for sname, f0 in starts:
            t0 = time.time()
            try:
                f = fdomain_truncated(S, Etrain, E_cut, f0, a.quick)
            except Exception as e:  # noqa
                print("   f-domain start", sname, "failed:", repr(e)[:80]); continue
            ev = eval_truncated(f, S, E_cut)
            rows.append(dict(cfg, window=f"fstart_{sname}", source="fdomain_AL", time_s=time.time() - t0, **ev))
            cands.append((f"f_{sname}", f, ev))
            print(f"   f-domain from {sname:18s}: Omega_S={ev['Omega_S']:.3g} Omega_full={ev['Omega_full']:.3g} Q/qmin={ev['Q_ratio']:.3g} far={ev['far_share']:.2g} ({time.time() - t0:.0f}s)", flush=True)
        best = min(cands, key=lambda c_: score(c_[2]))
        f_best = T.normalize(best[1])
        A.save_window(N, B, g, "B", 3, "trunc_opt" + a.tag, f_best)
        rows.append(dict(cfg, window="trunc_opt", source=best[0], **best[2]))
        W["trunc_opt"] = f_best
        print(f"  trunc_opt = {best[0]}: Omega_S={best[2]['Omega_S']:.3g}, Q/qmin={best[2]['Q_ratio']:.3g}, far={best[2]['far_share']:.2g}, cert={best[2]['cert_trunc']:.3g}", flush=True)
        # ---- realised trace distance on Ising n=8 instances --------------------------------------------------
        X4.rng = np.random.default_rng(4)  # same instance stream as exp4 (seeded identically)
        n_inst = 5 if a.quick else 30
        for inst in range(n_inst):
            E, gd = X4.ising_instance(N_QUBITS)
            margin = 0.02 * (E.max() - E.min())
            Emin, Emax = E.min() - margin, E.max() + margin
            Si = T.Setup(N, B / (Emax - Emin), g, Emin, Emax, jlo=S.jlo, jhi=S.jhi)
            for name in ["kaiser_tuned", "cheb_tuned", "kaiser_ramp", "full_opt", "trunc_opt"]:
                r = X4.metrics(E, gd, W[name], Si, name)
                # spectrum-restricted quantities on S_c of this instance
                cut_i = Emin + (N_QUBITS * np.log(2) + C_TAIL) / Si.beta
                lq = T.logq_pure(W[name], E, Si)
                in_S = E <= cut_i
                r.update({"Omega_spec_S": T.omega(lq[in_S]) if in_S.any() else np.nan, "frac_levels_in_Sc": float(in_S.mean()),
                          "gibbs_weight_outside_Sc": float(np.sum(np.exp(-Si.beta * (E - E.min()))[~in_S]) / np.sum(np.exp(-Si.beta * (E - E.min()))))})
                inst_rows.append(dict(r, N=N, B=B, eta=S.eta, instance=inst, n=N_QUBITS))
        di = pd.DataFrame(inst_rows); di = di[(di.N == N) & (di.B == B)]
        print("  realised trace distance (mean over instances): " + " | ".join(f"{w}: {di[di.window == w].trace_distance.mean():.2e} (max {di[di.window == w].trace_distance.max():.1e})" for w in ["kaiser_tuned", "cheb_tuned", "kaiser_ramp", "full_opt", "trunc_opt"]), flush=True)
        # ---- floor sensitivity: Omega_S vs Omega_full ------------------------------------------------------------
        Ev = S.val_grid(32); low = Ev <= E_cut + 1e-12
        for name in ["kaiser_tuned", "cheb_tuned", "full_opt", "trunc_opt"]:
            K0 = T.kernel_pure(W[name], Ev, S)
            for eps in [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4]:
                K = (1 - eps) * K0 + eps / N
                lq = A.logq_from_kernel(K, Ev, S)
                floor_rows.append(dict(cfg, window=name, eps=eps, Omega_S=T.omega(lq[low]), Omega_full=T.omega(lq)))
        pd.DataFrame(rows).to_csv(f"{A.RES}/e1b_truncated_windows{tag}.csv", index=False, float_format="%.6g")
        pd.DataFrame(lp_rows).to_csv(f"{A.RES}/e1b_truncated_lp{tag}.csv", index=False, float_format="%.6g")
        pd.DataFrame(inst_rows).to_csv(f"{A.RES}/e1b_truncated_instances{tag}.csv", index=False, float_format="%.6g")
        pd.DataFrame(floor_rows).to_csv(f"{A.RES}/e1b_truncated_floor{tag}.csv", index=False, float_format="%.6g")
    make_figure(pd.DataFrame(rows), pd.DataFrame(inst_rows), pd.DataFrame(floor_rows), a.quick, a.tag)
    print(f"done in {tt}")


def make_figure(dw, di, df, quick=False, tag=""):
    plt = A.set_style()
    suffix = ("_quick" if quick else "") + tag
    names = ["kaiser_tuned", "cheb_tuned", "kaiser_ramp", "full_opt", "trunc_opt"]
    short = {"kaiser_tuned": "Kaiser", "cheb_tuned": "Chebyshev", "kaiser_ramp": "Kaiser+ramp", "full_opt": "full-interval opt.", "trunc_opt": "truncated opt."}
    col = dict(A.C); col["full_opt"] = A.C["pure_opt_complex"]; col["trunc_opt"] = A.C["trunc_opt"]
    lbl = dict(A.LBL); lbl["full_opt"] = "full-interval task-aware optimum"; lbl["trunc_opt"] = "truncated-objective optimum"
    dw = dw[dw.window.isin(names)].copy()
    cfgs = sorted(set(zip(dw.N, dw.B)), key=lambda x: (x[1], x[0]))
    xl = [f"N={int(n)}, B={b:g}\n$\\eta$={b / (n * 0.8):.2g}\n$S_c$: {100 * float(dw[(dw.N == n) & (dw.B == b)].frac_Sc.iloc[0]):.0f}%" for n, b in cfgs]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), gridspec_kw={"width_ratios": [1.25, 1.0, 0.9]})
    # (a) Omega_S (filled) and full-interval Omega (open) per configuration
    ax = axes[0]
    for k, w in enumerate(names):
        xs, ys, yf = [], [], []
        for i, (n, b) in enumerate(cfgs):
            r = dw[(dw.N == n) & (dw.B == b) & (dw.window == w)]
            if len(r):
                xs.append(i + (k - 2) * 0.12); ys.append(max(float(r.Omega_S.iloc[0]), 1e-8)); yf.append(max(float(r.Omega_full.iloc[0]), 1e-8))
        ax.plot(xs, ys, "o", color=col[w], ms=5, label=lbl[w] + r" ($\Omega_S$)")
        ax.plot(xs, yf, "o", color=col[w], ms=5, mfc="none", alpha=0.7)
        for x_, y1, y2 in zip(xs, ys, yf):
            ax.plot([x_, x_], [y1, y2], "-", color=col[w], lw=0.6, alpha=0.5)
    ax.set_xticks(range(len(cfgs))); ax.set_xticklabels(xl, fontsize=5.8); ax.set_xlim(-0.6, len(cfgs) - 0.4)
    ax.set_yscale("log"); ax.set_ylabel(r"$\Omega_S$ on $S_c$ (filled), full-interval $\Omega$ (open)")
    ax.set_title("thermal window $S_c$ (n=8, c=10), Model B (m=3)"); ax.legend(fontsize=5.4, loc="lower left")
    # (b) realised trace distance per instance at the largest B, with the truncated certificate
    ax = axes[1]
    if len(di):
        Bmax = di.B.max(); s = di[di.B == Bmax]; Nmax = int(s.N.iloc[0])
        rng = np.random.default_rng(0)
        for k, w in enumerate(names):
            r = s[s.window == w]
            ax.scatter(np.full(len(r), k) + rng.uniform(-0.15, 0.15, len(r)), np.maximum(r.trace_distance, 1e-9), s=9, color=col[w], alpha=0.7)
            cw = dw[(dw.N == Nmax) & (dw.B == Bmax) & (dw.window == w)]
            if len(cw):
                ax.plot([k - 0.3, k + 0.3], [cw.cert_trunc.iloc[0]] * 2, "-", color=col[w], lw=1.8)
                ax.plot([k - 0.3, k + 0.3], [min(cw.cert_full.iloc[0], 5)] * 2, ":", color=col[w], lw=1.2)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([short[w] for w in names], fontsize=6.5, rotation=20)
        ax.set_yscale("log"); ax.set_ylabel("realised trace distance, 30 Ising n=8 instances\n(bars: truncated certificate; dotted: full certificate)", fontsize=7)
        ax.set_title(f"N={Nmax}, B={Bmax:g} ($\\eta$={Bmax / (Nmax * 0.8):.3g})")
    # (c) floor sensitivity at the largest B
    ax = axes[2]
    if len(df):
        Bmax = df.B.max(); s = df[(df.B == Bmax) & (df.eps > 0)]
        for w in ["cheb_tuned", "full_opt", "trunc_opt"]:
            r = s[s.window == w].sort_values("eps")
            ax.plot(r.eps, np.maximum(r.Omega_S, 1e-8), "o-", color=col[w], ms=4, lw=1.3, label=short[w] + r": $\Omega_S$")
            ax.plot(r.eps, np.maximum(r.Omega_full, 1e-8), "x:", color=col[w], ms=4, lw=0.9, label=short[w] + r": $\Omega$")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"additive kernel floor $\epsilon$"); ax.set_ylabel(r"$\Omega_S$ (solid), $\Omega$ (dotted)")
        ax.set_title(f"floor sensitivity, N=32, B={Bmax:g}"); ax.legend(fontsize=5.2, loc="lower right", ncol=1)
    A.savefig(fig, f"fig_e1b_truncated{suffix}")


if __name__ == "__main__":
    main()
