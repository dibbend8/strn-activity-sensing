"""Shared helpers for the Version 9 evaluation (design_v9 in place of the Version 8 closed-form design).

Seeds: the simulation seeds are those of Version 8 (run_experiments.py, supplementary_experiments.py), so every
Version 9 result is paired with the stored Version 8 frames. The Monte Carlo pass of design_v9 draws prior traffic
from its own seed, DESIGN_SEED_BASE + 100*sid + cid for the main sweep, which never coincides with a test seed.
"""
import json
import os
import sys

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
RESULTS = os.path.join(ROOT, 'results')
# outputs of the runners; set ISAC_OUT to write a fresh run elsewhere without touching the stored results
OUT = os.environ.get('ISAC_OUT', RESULTS)
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, SRC)

import isac_ra_sim as sim  # noqa: E402
from design_v9 import design_v9, halving_counts, info  # noqa: E402
from ceilings import lagrangian_dual, mc_pi_throughput, mc_pi_gain  # noqa: E402

C = 210
DESIGN_FRAMES = 10000
DESIGN_SEED_BASE = 7_000_000
# Version 8 inputs (grid simulations, supplementary runs); set ISAC_IN to read a fresh Version 8 run
IN = os.environ.get('ISAC_IN', RESULTS)
V8_RESULTS = os.path.join(IN, 'results_v8', 'results.json')
V8_SUPP = os.path.join(IN, 'supplementary_v8.json')


def design_seed(sid, cid):
    return DESIGN_SEED_BASE + 100 * sid + cid


def paired(first, second):
    """Mean and 95% half-width of second - first (paired frames)."""
    d = np.asarray(second, float) - np.asarray(first, float)
    return dict(gain=float(d.mean()), ci95=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))))


def run_design(lam, model, r_nb, rho_lin, delta, kappa0, seed, per_relay=False):
    """design_v9 with policy_term=False; returns the design dict plus the simulated plan.
    Common band: K_j = floor(S(Q)/J) and the simulated fraction beta_v9 = J*K/kappa0 (equal_K returns K).
    Per relay: the integer plan K (sum = S(Q))."""
    lam = np.asarray(lam, float)
    J = len(lam)
    d = design_v9(lam, model, r_nb, rho_lin, C, delta, kappa0, per_relay=per_relay, frames=DESIGN_FRAMES,
                  seed=seed, policy_term=False)
    d['seed'] = int(seed)
    d['beta_design'] = float(d['beta'])
    if not d['sense']:
        d['beta_sim'] = 0.0
        d['Q_sim'] = sim.budget(0.0, C, delta)
        return d
    K = np.asarray(d['K'], int)
    if per_relay:
        d['beta_sim'] = float(K.sum() / kappa0)
    else:
        assert np.all(K == K[0])
        b = J * int(K[0]) / kappa0
        assert sim.equal_K(b, J, kappa0) == int(K[0]), (b, K[0])
        d['beta_sim'] = float(b)
    d['Q_sim'] = int(sim.budget(d['beta_sim'], C, delta, kappa0))
    return d


def prior_frames(lam, model, r_nb, seed, frames=DESIGN_FRAMES):
    """The prior traffic frames that design_v9 draws for its Monte Carlo pass (same generator calls)."""
    lam = np.asarray(lam, float)
    rng = np.random.default_rng(seed)
    J = len(lam)
    return (rng.poisson(lam, size=(frames, J)) if model == 'poisson'
            else rng.negative_binomial(r_nb, r_nb / (r_nb + lam), size=(frames, J))).astype(float)


def surrogate_at(lam, model, r_nb, rho_lin, delta, kappa0, K, M, cache=None, beta=None):
    """Version 9 surrogate net gain G~(K) = sum_j Gbar_j K_j/(K_j+H_j) - R(beta) for an arbitrary integer plan K at
    its own data budget Q = Q_beta, beta = sum K / kappa0, with Gbar_j = Gamma(Q) Ghat_j / sum Ghat (design_v9).
    M: prior frames for the Monte Carlo calibration. An explicit beta preserves the
    paid probe fraction of a grid simulation, including unused fractional samples.
    Returns dict(G, I, R, Gamma, Q)."""
    lam = np.asarray(lam, float)
    K = np.asarray(K, int)
    J = len(lam)
    Lam = lam.sum()
    if K.sum() == 0 and (beta is None or beta == 0):
        return dict(G=0.0, I=0.0, R=0.0, Gamma=0.0, Q=sim.budget(0.0, C, delta))
    beta = K.sum() / kappa0 if beta is None else float(beta)
    if sim.probe_fraction(beta, kappa0) * sim._parameter_fraction(kappa0) < int(K.sum()):
        raise ValueError('Probe fraction cannot support the requested samples')
    Q = sim.budget(beta, C, delta, kappa0)
    cache = {} if cache is None else cache
    if Q not in cache:
        VpQ = sim.vp_exact(lam, Q, model, r_nb)
        mus, GLs, mu0 = lagrangian_dual(lam, Q, model, r_nb)
        y = Lam / Q
        psi_y = 0.5 * y * (2 - y) * np.exp(-y)
        v = sim.prior_var(lam, model, r_nb)
        Ghat = np.maximum(GLs - psi_y * v / Lam, 0.0)
        gains = mc_pi_gain(M, Q, lam)
        Gmc = float(gains.mean())
        cache[Q] = (VpQ, Ghat, Gmc, float(gains.std(ddof=1) / np.sqrt(len(gains))))
    VpQ, Ghat, Gmc, se = cache[Q]
    Gbar = Gmc * Ghat / Ghat.sum() if Ghat.sum() > 0 else np.full(J, Gmc / J)
    H = halving_counts(lam, rho_lin, model, r_nb)
    I = info(Gbar, K, H)
    R = sim.vp_exact(lam, C, model, r_nb) - VpQ
    # Monte Carlo 95% half-width of G~ (R is exact): 1.96 SE(Gamma) I~/Gamma
    return dict(G=float(I - R), I=float(I), R=float(R), Gamma=Gmc, Gamma_se=se,
                hw=float(1.96 * se * I / Gmc) if Gmc > 0 else 0.0, Q=int(Q))


def load_json(path, default=None):
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return default


def save_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)
