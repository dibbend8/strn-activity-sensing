"""Version 9 design curves for the figures (run after run_main_v9.py).

Usage: python3 run_curves_v9.py [NPROC]
Writes v9eval/curves_v9.json (checkpointed per task in curves_v9_checkpoint.json).

  snr/<rdb>/<J>  common-band Version 9 design at total load 108, Poisson, delta 0.05, kappa0 21000, SNR rdb, for J in
                 JLIST (lambda = 108/J). For J in the main sweep the main-sweep design is reused (same design seed);
                 the other J use seed 7_800_000 + 1000*ri + J.
  fbeta/<J>      Version 9 surrogate along the equal-split grid of Fig. fbeta: for beta on the plotting grid,
                 K = floor(kappa0 beta/J), Q = Q_beta, I~ = sum_j Gbar_j(Q) K/(K+H_j), G~ = I~ - R(beta), with the
                 Monte Carlo ceiling evaluated on the prior frames of the case's design seed (so the curve passes
                 through the design's own surrogate value at its budget).
"""
import math
import os
import sys
import time
from multiprocessing import Pool
from reproducibility import provenance, require_checkpoint, close

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v9common import (C, OUT, sim, design_seed, run_design, prior_frames, halving_counts, info, lagrangian_dual,  # noqa: E402
                      mc_pi_gain, load_json, save_json)

CKPT = os.path.join(OUT, 'curves_v9_checkpoint.json')
FINAL = os.path.join(OUT, 'curves_v9.json')
MAIN = os.path.join(OUT, 'main_v9.json')
JS = [2, 3, 4, 6, 9, 12, 18, 27, 36, 54, 108]
JLIST = sorted(set(JS + [5, 8, 10, 14, 16, 20, 22, 24, 30, 33, 40, 45, 50, 60, 66, 72, 81, 90, 99]))
RDBS = (-5.0, 0.0, 5.0)
DELTA, KAPPA = 0.05, 21000.0


def main_designs():
    m = load_json(MAIN, dict(cases=[]))
    return {(r['sid'], r['cid']): r['design'] for r in m['cases']}


def sidcid(rdb, J):
    if J not in JS:
        return None
    ji = JS.index(J)
    if rdb == 0.0:
        return (1, ji)            # clusters sweep, Lam = 108
    return (2, (0 if rdb == -5.0 else 1) * 20 + ji)


def snr_task(rdb, J, md):
    sc = sidcid(rdb, J)
    if sc is not None and sc in md:
        d = md[sc]
        src = 'main'
    else:
        ri = RDBS.index(rdb)
        seed = design_seed(*sc) if sc is not None else 7_800_000 + 1000 * ri + J
        d = run_design(np.full(J, 108 / J), 'poisson', 5.0, 10 ** (rdb / 10), DELTA, KAPPA, seed)
        src = 'new'
    return dict(kind='snr', rdb=rdb, J=J, lam=108 / J, sense=d['sense'], beta=d['beta_sim'], beta_design=d['beta_design'],
                K=(d['K'][0] if d['sense'] else 0), G_pred=d['G_pred'], Q=d['Q'], source=src, seed=d['seed'])


def fbeta_task(J, npts):
    lam = np.full(J, 108 / J)
    seed = design_seed(1, JS.index(J))
    M = prior_frames(lam, 'poisson', 5.0, seed)
    H = halving_counts(lam, 1.0, 'poisson', 5.0)
    v = sim.prior_var(lam)
    Lam = lam.sum()
    VpC = sim.vp_exact(lam, C)
    cache = {}
    rows = []
    for b in np.logspace(-3, math.log10(0.5), npts):
        K = sim.equal_K(b, J, KAPPA)
        Q = sim.budget(b, C, DELTA, KAPPA)
        if Q not in cache:
            VpQ = sim.vp_exact(lam, Q)
            mus, GLs, mu0 = lagrangian_dual(lam, Q, 'poisson', 5.0)
            y = Lam / Q
            psi_y = 0.5 * y * (2 - y) * np.exp(-y)
            Ghat = np.maximum(GLs - psi_y * v / Lam, 0.0)
            gains = mc_pi_gain(M, Q, lam)
            Gmc = float(gains.mean())
            cache[Q] = (VpQ, Ghat, Gmc, float(gains.std(ddof=1) / np.sqrt(len(gains))))
        VpQ, Ghat, Gmc, se = cache[Q]
        Gbar = Gmc * Ghat / Ghat.sum() if Ghat.sum() > 0 else np.full(J, Gmc / J)
        I = info(Gbar, np.full(J, K), H)
        R = VpC - VpQ
        # Monte Carlo 95% half-width of I~ (and G~, since R is exact): 1.96 SE(Gamma) I~/Gamma
        rows.append(dict(beta=float(b), K=int(K), Q=int(Q), I=float(I), R=float(R), G=float(I - R), Gamma=Gmc,
                         Gamma_se=se, hw=float(1.96 * se * I / Gmc) if Gmc > 0 else 0.0))
    return dict(kind='fbeta', J=J, seed=seed, npts=npts, rows=rows)


def run_task(args):
    tid, md = args
    t0 = time.time()
    p = tid.split('/')
    r = snr_task(float(p[1]), int(p[2]), md) if p[0] == 'snr' else fbeta_task(int(p[1]), int(p[2]))
    r['task'] = tid
    r['secs'] = time.time() - t0
    print(f"done {tid} in {r['secs']:.1f}s", flush=True)
    return r


def tasks():
    ts = [f'fbeta/{J}/{40 if J == 108 else 28}' for J in (108, 54, 12, 3)]
    ts += [f'snr/{rdb}/{J}' for rdb in RDBS for J in sorted(JLIST, reverse=True)]
    return ts


def main(nproc=2):
    md = main_designs()
    ck = load_json(CKPT, dict(results={}))
    if os.path.exists(CKPT):
        require_checkpoint(ck, __file__)
    done = ck['results']
    pending = [t for t in tasks() if t not in done]
    print(f"{len(done)} done, {len(pending)} pending; {len(md)} main designs available", flush=True)
    if pending:
        with Pool(nproc) as pool:
            for r in pool.imap_unordered(run_task, [(t, md) for t in pending], chunksize=1):
                done[r['task']] = r
                save_json(dict(version=10, provenance=provenance(__file__), results=done), CKPT)
    if all(t in done for t in tasks()):
        save_json(dict(version=10, provenance=provenance(__file__), results=[done[t] for t in tasks()]), FINAL)
        print('all curve tasks complete', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
