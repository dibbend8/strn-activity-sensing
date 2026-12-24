"""Numbers quoted in Section 4 of the manuscript, from the prior only (no probes, no posteriors).

(a) Shadow price varpi_0 = V'(Q) and dual minimizer varpi* of Proposition 3 (per-cluster ceiling), with the expected
    demand of perfectly informed clusters at varpi_0 (smallest maximizer, the right-derivative convention).
(b) Observed majorant gap at the selected majorant allocation (zero certifies that
    sampled allocation), 2x10^4 frames per configuration. This is not the worst-tie
    envelope of the theorem and does not establish equality over the entire prior.
(c) Gap Gamma*(Q) - Gamma(Q) between the exact perfect-information optimum (dynamic programming) and the rule's own
    known-count allocation, for 20 Poisson clusters at total load 300 and 3 NB clusters with shape 1.

Usage: python3 src/section4_numbers.py   -> results/section4_numbers.json   (about 10 minutes on one core)
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
import isac_ra_sim as S  # noqa: E402
import ceilings as Cg  # noqa: E402
from reproducibility import provenance

OUT = os.path.join(os.environ.get('ISAC_OUT', os.path.join(ROOT, 'results')), 'section4_numbers.json')


def demand(lam, Q, mu, model, r_nb):
    """sum_j E[n_j(mu)] with n_j the smallest maximizer of h(M_j, n) - mu n over 0..Q."""
    grid, p = Cg.prior_pmf(lam, model, r_nb)
    L = len(grid) - 1
    Hm = S.h_matrix(L, Q)
    val = Hm - mu * np.arange(Q + 1)[None, :]
    best = val.max(1, keepdims=True)
    tie = np.isclose(val, best, rtol=0, atol=1e-12)
    nstar = np.where(tie, np.arange(Q + 1)[None, :], Q + 1).min(1)
    return float((p @ nstar).sum())


def frames(rng, lam, model, r_nb, n):
    return (rng.poisson(lam, size=(n, len(lam))) if model == 'poisson'
            else rng.negative_binomial(r_nb, r_nb / (r_nb + lam), size=(n, len(lam)))).astype(int)


def envelope_and_gap(lam, Q, model, r_nb, n, seed, dp=False):
    rng = np.random.default_rng(seed)
    M = frames(rng, np.asarray(lam, float), model, r_nb, n)
    L = int(M.max())
    Hm = S.h_matrix(L, Q)
    T = S.hull_increments(Hm)
    Hbar = np.concatenate([np.zeros((L + 1, 1)), np.cumsum(T, 1)], 1)
    env, thr = [], []
    Nstatic = S.lr_alloc(np.asarray(lam, float)[None, :], Q)[0]
    for a in range(0, n, 1000):
        Mi = M[a:a + 1000]
        Nm = S.top_q_counts(T[Mi], Q)                 # majorant selection (rule's tie order)
        Nf = S.oracle_util_alloc(Mi, Q, static_allocation=Nstatic)
        env.append((Hbar[Mi, Nm] - Hm[Mi, Nm]).sum(1))
        thr.append(Hm[Mi, Nf].sum(1))
    env, thr = np.concatenate(env), np.concatenate(thr)
    out = dict(Q=int(Q), frames=int(n), seed=int(seed),
               envelope_definition='observed majorant gap at the selected maximizer',
               mean_env=float(env.mean()), frac_env_positive=float((env > 1e-9).mean()),
               rule_known_count_throughput=float(thr.mean()))
    if dp:
        opt = np.array([S.posterior_optimal_dp(Hm[M[f]], Q)[1] for f in range(n)])
        d = opt - thr
        out.update(dp_optimum=float(opt.mean()), gap=float(d.mean()), gap_hw95=float(1.96 * d.std(ddof=1) / np.sqrt(n)))
    return out


def run_envelope_task(task):
    tag, lam, Q, model, r_nb, n, seed, dp = task
    result = envelope_and_gap(lam, Q, model, r_nb, n, seed, dp=dp)
    result['tag'] = tag
    print(tag, Q, result['mean_env'], result['frac_env_positive'], flush=True)
    return result


def main():
    res = dict(version=10, provenance=provenance(__file__), prices=[], envelope=[], dp_gap=[])
    for J, model, r_nb, lam_j in ((108, 'poisson', 5.0, 1.0), (20, 'nb', 1.0, 108 / 20)):
        lam = np.full(J, lam_j)
        mus, GLs, mu0 = Cg.lagrangian_dual(lam, 199, model, r_nb)
        res['prices'].append(dict(J=J, model=model, r_nb=r_nb, lam=lam_j, Q=199, varpi0=float(mu0), varpi_star=float(mus),
                                  demand_at_varpi0=demand(lam, 199, mu0, model, r_nb)))
        print(res['prices'][-1], flush=True)
    zipf = {}
    for s in (0.0, 0.5, 1.0, 1.5):
        w = 1.0 / np.arange(1, 51) ** s
        zipf[s] = 108 * w / w.sum()
    configs = [(f'J={J} equal', np.full(J, 108.0 / J)) for J in (12, 18, 27, 36, 54, 108)]
    configs += [(f'Zipf s={s}', lam) for s, lam in zipf.items()]
    tasks = []
    for k, (tag, lam) in enumerate(configs):
        for Q in (199, 185, 170):
            tasks.append((tag, lam, Q, 'poisson', 5.0, 20000, 4_000_000 + 10 * k + Q, False))
    n_envelope = len(tasks)
    for tag, lam, model, r_nb, n in (('J=20 Poisson, total load 300', np.full(20, 15.0), 'poisson', 5.0, 1000),
                                     ('J=3 NB nu=1, total load 108', np.full(3, 36.0), 'nb', 1.0, 3000)):
        tasks.append((tag, lam, 199, model, r_nb, n, 4_100_000 + len(lam), True))
    with Pool(int(os.environ.get('ISAC_NPROC', '2'))) as pool:
        rows = pool.map(run_envelope_task, tasks, chunksize=1)
    res['envelope'], res['dp_gap'] = rows[:n_envelope], rows[n_envelope:]
    with open(OUT, 'w') as fh:
        json.dump(res, fh, indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
