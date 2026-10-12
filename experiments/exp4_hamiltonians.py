"""Experiment 4 -- exact Gibbs states of small Hamiltonians through the windowed-QPE primitive.

Only QPE error is present (exact diagonalisation).  For each instance and window we compute the exact
accepted state  rho~ = sum_a W(E_a) Pi_a / sum_a W(E_a) Tr Pi_a  (valid for noncommuting H because the
input is maximally mixed; verified by statevector simulation in Experiment 0) and compare with rho_beta.
"""
from __future__ import annotations
import os, itertools, time
import numpy as np
import pandas as pd
import taqpe as T
from exp12_windows import make_setup

rng = np.random.default_rng(4)
import sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
B = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
g = 0.1
WINDOWS = ["rect", "kaiser_tuned", "kaiser_ramp", "lp_farconstrained", "pure_opt_complex"]


def load_windows(model, m):
    key = f"N{N}_B{B}_g{g}_{model}{m if model=='B' else ''}"
    return {w: np.load(f"results/windows/{key}__{w}.npy") for w in WINDOWS if os.path.exists(f"results/windows/{key}__{w}.npy")}


def pauli_ops(n):
    I = np.eye(2); Z = np.diag([1.0, -1.0]); X = np.array([[0, 1.0], [1.0, 0]])
    def op(P, i):
        mats = [I] * n; mats[i] = P
        out = mats[0]
        for m_ in mats[1:]:
            out = np.kron(out, m_)
        return out
    return op, Z, X


def ising_instance(n):
    """Random sparse Ising: fields + ring couplings + a few random extra couplings. Returns (energies, generators as diagonal vectors)."""
    conf = np.array(list(itertools.product([1, -1], repeat=n)))  # (2^n, n) spins
    h = rng.uniform(-1, 1, n)
    pairs = [(i, (i + 1) % n) for i in range(n)] + [tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(n // 2)]
    pairs = sorted(set(pairs))
    J = {p: rng.uniform(-1, 1) for p in pairs}
    gens = [conf[:, i].astype(float) for i in range(n)] + [conf[:, i] * conf[:, j] for (i, j) in pairs]
    E = -(conf @ h) - sum(J[(i, j)] * conf[:, i] * conf[:, j] for (i, j) in pairs)
    return E, gens


def tfim_instance(n):
    op, Z, X = pauli_ops(n)
    J = rng.uniform(0.5, 1.5, n); h = rng.uniform(-1, 1, n); G = 1.0
    H = -sum(J[i] * op(Z, i) @ op(Z, (i + 1) % n) for i in range(n)) - sum(h[i] * op(Z, i) for i in range(n)) - G * sum(op(X, i) for i in range(n))
    ev, U = np.linalg.eigh(H)
    gens = [op(Z, i) for i in range(n)] + [op(Z, i) @ op(Z, (i + 1) % n) for i in range(n)] + [op(X, i) for i in range(n)]
    # diagonal elements of generators in the energy basis
    gdiag = [np.real(np.einsum("ia,ij,ja->a", U.conj(), A, U)) for A in gens]
    return ev, gdiag


def metrics(E, gdiag, f, S, name):
    p, pt = T.approx_gibbs_weights(E, lambda EE: T.logq_pure(f, EE, S), S)
    lq = T.logq_pure(f, E, S)
    om_spec = T.omega(lq)
    D = T.trace_distance_diag(p, pt)
    F = float(np.sum(np.sqrt(p * pt)) ** 2)
    rel = float(np.sum(p * (np.log(p) - np.log(pt))))
    rel_rev = float(np.sum(pt * (np.log(pt) - np.log(p))))
    obs_err = max(abs(float(np.dot(p - pt, gd))) for gd in gdiag)
    K = T.kernel_pure(f, E, S)
    guard = float(np.mean(1 - K[S.pbins, :].sum(axis=0)))  # attempt-averaged (maximally mixed input)
    p_id = float(np.mean(np.exp(-S.beta * (E - S.Emin))))
    p_acc = float(np.mean(np.exp(-S.beta * (E - S.Emin) + lq)))
    return {"window": name, "trace_distance": D, "cert_spec": T.trace_bound(om_spec), "Omega_spec": om_spec,
            "fidelity": F, "relent": rel, "relent_rev": rel_rev, "max_obs_err": obs_err, "guard_reject": guard,
            "p_acc": p_acc, "p_ideal": p_id, "attempts_per_sample": 1.0 / p_acc}


if __name__ == "__main__":
    rows = pd.read_csv("results/exp4_hamiltonians.csv").to_dict("records") if os.path.exists("results/exp4_hamiltonians.csv") else []
    rows = [r for r in rows if not (r["N"] == N and r["B"] == B)]
    for model, m in [("B", 3), ("A", 0)]:
        W = load_windows(model, m)
        print(model, "windows:", list(W))
        for fam, n_list, builder in [("ising", [8], ising_instance), ("tfim", [6], tfim_instance)]:
            for n in n_list:
                for inst in range(30):
                    E, gd = builder(n)
                    margin = 0.02 * (E.max() - E.min())
                    Emin, Emax = E.min() - margin, E.max() + margin
                    S = make_setup(N, B, g, model, m)
                    S = T.Setup(N, B / (Emax - Emin), g, Emin, Emax, jlo=None if model == "A" else S.jlo, jhi=None if model == "A" else S.jhi)
                    for name, f in W.items():
                        r = metrics(E, gd, f, S, name)
                        r.update({"model": model, "m": m, "family": fam, "n": n, "instance": inst, "N": N, "B": B, "g": g})
                        rows.append(r)
                pd.DataFrame(rows).to_csv("results/exp4_hamiltonians.csv", index=False)
                d = pd.DataFrame([r for r in rows if r["model"] == model and r["family"] == fam])
                print(f"  {fam} n={n} model {model}: " + " | ".join(
                    f"{w}: D={d[d.window==w].trace_distance.mean():.2e} (cert {d[d.window==w].cert_spec.mean():.2e}) acc={d[d.window==w].p_acc.mean()/d[d.window==w].p_ideal.mean():.2f}"
                    for w in W), flush=True)
    print("done")
