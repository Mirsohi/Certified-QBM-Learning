"""Shared helpers for the AISTATS experiment scripts (aistats_*.py).

Owned by the EXPERIMENTS agent.  Nothing here modifies existing modules; everything is built on taqpe.py,
autocorr_lp.py and exp12_windows.py (make_setup, tune_2param, evaluate).

Conventions (unchanged from Draft v0.2):
  Setup(N, beta, g, Emin, Emax, jlo, jhi); Model A = frozen decoding; Model B = extended decoding with
  jlo = max(1, ceil(gN) - m), jhi = N - 1, reference at the lowest accepted decoded energy.
  q is measured against the Emin-referenced ideal; far_share uses D = 4 bins; certified LP only for B <= 8.
"""
from __future__ import annotations
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.chdir(HERE)  # every script uses paths relative to experiments/

import taqpe as T  # noqa: E402
from exp12_windows import make_setup, tune_2param, evaluate, ramp  # noqa: E402,F401

RES = os.path.join(HERE, "results", "aistats")
FIG = os.path.join(HERE, "figures", "aistats")
WIN_OLD = os.path.join(HERE, "results", "windows")
WIN_NEW = os.path.join(RES, "windows")
for _d in (RES, FIG, WIN_NEW):
    os.makedirs(_d, exist_ok=True)

FAR_D, FAR_DELTA = 4.0, 1e-3

# fixed colour-blind-safe palette (brief)
C = {"kaiser_tuned": "#2a78d6", "kaiser_ramp": "#eb6834", "cheb_tuned": "#8c4a1e", "dpss_tuned": "#eda100",
     "lp_farconstrained": "#1baf7a", "pure_opt_complex": "#008300", "rect": "#7a7a7a", "exact": "#000000",
     # auxiliary series (not in the brief's list; kept distinct and colour-blind safe)
     "lp_unconstrained": "#e87ba4", "dpss_ramp": "#b05bd6", "cheb_ramp": "#c46a2c", "taskaware": "#1baf7a",
     "trunc_opt": "#d64ea6"}
LBL = {"kaiser_tuned": "Kaiser (tuned)", "kaiser_ramp": "Kaiser + ramp (tuned)", "cheb_tuned": "Dolph-Chebyshev (tuned)",
       "dpss_tuned": "DPSS (tuned)", "lp_farconstrained": "certified optimum (LP, far-constrained)",
       "pure_opt_complex": "task-aware window (best found)", "rect": "rectangular", "exact": "exact gradients",
       "lp_unconstrained": "LP optimum w/o leakage constraint", "dpss_ramp": "DPSS + ramp", "cheb_ramp": "Chebyshev + ramp",
       "taskaware": "task-aware optimum", "trunc_opt": "truncated-objective optimum"}


def set_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150,
                         "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 6.5})
    return plt


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    print("saved figure", name, flush=True)


def wkey(N, B, g, model, m):
    return f"N{int(N)}_B{float(B)}_g{g}_{model}{m if model == 'B' else ''}"


def load_window(N, B, g, model, m, name):
    """Stored window: results/windows/ first (Draft v0.2 runs), then results/aistats/windows/ (this round)."""
    key = wkey(N, B, g, model, m)
    for d in (WIN_OLD, WIN_NEW):
        p = os.path.join(d, f"{key}__{name}.npy")
        if os.path.exists(p):
            return np.load(p)
    return None


def save_window(N, B, g, model, m, name, f):
    np.save(os.path.join(WIN_NEW, f"{wkey(N, B, g, model, m)}__{name}.npy"), np.asarray(f, dtype=complex))


def tune_classical(S, Etrain, which=("kaiser_tuned", "cheb_tuned", "dpss_tuned", "kaiser_ramp")):
    """Tuned classical windows on the training grid (same tuners as exp12_windows.run_config)."""
    out = {}
    for name in which:
        if name == "rect":
            out[name] = (T.w_rect(S.N), {})
        elif name.endswith("_tuned"):
            p, om, f = T.tune_family(name[:-6], S, Etrain)
            out[name] = (T.normalize(f), {"param": p})
        elif name == "kaiser_ramp":
            f, ex = tune_2param(T.w_kaiser, ((0.0, 60.0), (-6, 6)), S, Etrain)
            out[name] = (T.normalize(f), ex)
        elif name == "dpss_ramp":
            f, ex = tune_2param(T.w_dpss, ((0.3, S.N / 2 - 0.05), (-6, 6)), S, Etrain)
            out[name] = (T.normalize(f), ex)
        elif name == "cheb_ramp":
            f, ex = tune_2param(T.w_cheb, ((10.0, 300.0), (-6, 6)), S, Etrain)
            out[name] = (T.normalize(f), ex)
        else:
            raise ValueError(name)
    return out


def get_or_make_window(N, B, g, model, m, name, S=None, Etrain=None, verbose=True):
    """Return the stored window, or tune it now (classical families only) and store it under results/aistats/windows."""
    f = load_window(N, B, g, model, m, name)
    if f is not None:
        return f
    S = S or make_setup(N, B, g, model, m)
    Etrain = S.train_grid(8) if Etrain is None else Etrain
    t0 = time.time()
    f, ex = tune_classical(S, Etrain, (name,))[name]
    save_window(N, B, g, model, m, name, f)
    if verbose:
        print(f"  tuned {name} for {wkey(N, B, g, model, m)} in {time.time() - t0:.1f}s: {ex}, "
              f"Omega_train={T.omega(T.logq_pure(f, Etrain, S)):.3g}", flush=True)
    return f


def logq_from_kernel(K, E, S):
    """log q(E) for an arbitrary kernel matrix K (N x M), log-stable, including the Model-B gauge."""
    E = np.atleast_1d(np.asarray(E, dtype=float))
    L = np.log(np.maximum(K[S.pbins, :], 1e-300)) - S.beta * (S.Ej[:, None] - E[None, :])
    mx = L.max(axis=0)
    return mx + np.log(np.exp(L - mx).sum(axis=0)) + S.gauge


def far_share_from_kernel(K, E, S, far_D=FAR_D):
    E = np.atleast_1d(np.asarray(E, dtype=float))
    q = np.sum(T.weight_matrix(S, E) * K, axis=0)
    qf = np.sum(T.weight_matrix(S, E, far_D) * K, axis=0)
    return float(np.max(qf / np.maximum(q, 1e-300)))


def kernel_at_phase(f, x, N):
    """K(j | phase x) for arbitrary phases x in [0,1) (used for phase-error perturbations)."""
    f = T.normalize(f)
    t = np.arange(N)
    A = f[:, None] * np.exp(2j * np.pi * t[:, None] * np.asarray(x, float)[None, :])
    return np.abs(np.fft.fft(A, axis=0) / np.sqrt(N)) ** 2


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return time.time() - self.t0

    def __str__(self):
        return f"{self():.1f}s"
