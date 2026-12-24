"""Confidence intervals that need per-frame arrays not kept by the main run (same seeds, same frames).

Usage: python3 run_extra_ci_v9.py   -> v9eval/extra_ci_v9.json (checkpointed per task)

  hetero/<s>  Zipf cases: per-frame, per-cluster successes for the rows of Table hetero (Version 9 common band,
              Version 9 per-relay plan, demand-limited at its tuned grid fraction, perfect information), captured
              from sim.evaluate by wrapping sim.h_exact (each captured array is matched to its key through the
              per-cluster means that evaluate returns). 95% intervals: throughput and PLR analytic; Jain's index and
              p_min by a Poisson-weight bootstrap over test frames (B = 1000).
  pair/...    paired differences quoted in the text: nominal J = 108 (grid 0.15 and tuned fixed 0.03 against the
              design, raw minus bayes at the design, share of the perfect-information gain), delta = 0 with J = 108
              (best grid 0.2 against the design), J = 108 at load 216 (raw minus bayes at the design).
"""
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from reproducibility import provenance, require_checkpoint, close

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v9common import C, OUT, V8_RESULTS, sim, paired, load_json, save_json  # noqa: E402

CKPT = os.path.join(OUT, 'extra_ci_v9.json')
R8 = {(c['sid'], c['cid']): c for c in load_json(V8_RESULTS)['cases']}
M9 = {(r['sid'], r['cid']): r for r in load_json(os.path.join(OUT, 'main_v9.json'))['cases']}


def saa_beta(c, s='util'):
    bs = [float(k.split('|')[1]) for k in c['train'] if k.startswith(s + '|')]
    return max(bs, key=lambda b: c['train'][f'{s}|{b}'])


def evaluate_capture(*args, **kw):
    """sim.evaluate with every h_exact result recorded."""
    rec = []
    orig = sim.h_exact

    def wrapped(m, n):
        out = orig(m, n)
        if np.ndim(out) == 2:
            rec.append(out)
        return out
    sim.h_exact = wrapped
    try:
        res = sim.evaluate(*args, **kw)
    finally:
        sim.h_exact = orig
    return res, rec


def match(pc, rec):
    arrays = {}
    for k, mean in pc.items():
        hits = [h for h in rec if h.shape[1] == len(mean) and np.array_equal(h.mean(0), mean)]
        assert hits, k
        arrays[k] = hits[0]
    return arrays


def boot_stats(h, lam, B=1000, seed=12345):
    """h: F x J per-frame successes. Returns point values and bootstrap 95% half-widths of Jain and p_min."""
    rng = np.random.default_rng(seed)
    F = h.shape[0]
    u = h.mean(0) / lam
    jain = float(u.sum() ** 2 / (len(u) * (u ** 2).sum()))
    pmin = float(u.min())
    jb, pb = np.empty(B), np.empty(B)
    for i in range(0, B, 100):
        W = rng.poisson(1.0, size=(min(100, B - i), F)).astype(float)
        ub = (W @ h) / W.sum(1, keepdims=True) / lam[None, :]
        jb[i:i + len(W)] = ub.sum(1) ** 2 / (ub.shape[1] * (ub ** 2).sum(1))
        pb[i:i + len(W)] = ub.min(1)
    hwf = lambda x: float((np.percentile(x, 97.5) - np.percentile(x, 2.5)) / 2)
    tot = h.sum(1)
    return dict(F=float(tot.mean()), F_hw=float(1.96 * tot.std(ddof=1) / math.sqrt(F)), jain=jain, jain_hw=hwf(jb),
                pmin=pmin, pmin_hw=hwf(pb))


def hetero_task(cid):
    c = R8[(5, cid)]
    r = M9[(5, cid)]
    lam = np.asarray(c['lam'])
    bz = saa_beta(c, 'zhao')
    b9 = r['beta_v9']
    plans = {'v9': np.asarray(r['design_rel']['K'], int)} if r['design_rel']['sense'] else {}
    (te, Md, pc), rec = evaluate_capture(lam, r['test_seed'], sim.N_TEST, sorted({0.0, b9, bz}), C=C, delta=c['delta'],
                                         kappa0=c['kappa0'], rho_db=c['rho_db'], model=c['model'],
                                         schemes=('util', 'bayes', 'zhao'), plans=plans, per_cluster=True)
    arr = match(pc, rec)
    out = dict(kind='hetero', s=c['zipf'], cid=cid, rows={})
    keys = {'Common sub-band': ('util', b9), 'Demand-limited': ('zhao', bz), 'Perfect information': ('oracle_util', 0.0)}
    if plans:
        keys['Per-relay plan'] = ('plan_v9', r['design_rel']['beta_sim'])
    for name, k in keys.items():
        st = boot_stats(arr[k], lam)
        st['key'] = f'{k[0]}|{float(k[1])}'
        # reproduction of the per-cluster means used in Table hetero
        ref = (r['per_cluster'] if k[0] in ('util', 'plan_v9') else c['per_cluster']).get(st['key'])
        st['repro'] = bool(ref is not None and np.array_equal(np.asarray(ref), arr[k].mean(0)))
        out['rows'][name] = st
    return out


def pair_tasks():
    out = {}
    # nominal J = 108
    c, r = R8[(1, 10)], M9[(1, 10)]
    lam = np.asarray(c['lam'])
    b9 = r['beta_v9']
    te, _ = sim.evaluate(lam, r['test_seed'], sim.N_TEST, [0.0, 0.03, 0.15, b9], schemes=('util', 'bayes', 'raw'))
    u0, u9 = te[('util', 0.0)], te[('util', b9)]
    out['nominal'] = dict(grid015_minus_v9=paired(u9, te[('util', 0.15)]), v9_minus_fixed003=paired(te[('util', 0.03)], u9),
                          raw_minus_bayes=paired(te[('bayes', b9)], te[('raw', b9)]),
                          repro_util015=close(te[('util', 0.15)].mean(), c['test']['util|0.15']),
                          repro_util003=close(te[('util', 0.03)].mean(), c['test']['util|0.03']))
    # share of the perfect-information gain recovered: ratio of two paired means, delta method
    a, b = u9 - u0, te[('oracle_util', 0.0)] - u0
    ra = a.mean() / b.mean()
    g = (a - ra * b) / b.mean()
    out['nominal']['recovered_share'] = dict(value=float(ra), ci95=float(1.96 * g.std(ddof=1) / math.sqrt(len(g))))
    out['nominal']['F_v9_hw'] = float(1.96 * u9.std(ddof=1) / math.sqrt(len(u9)))
    # delta = 0, J = 108: best grid 0.2 against the design
    c, r = R8[(8, 5)], M9[(8, 5)]
    assert c['J'] == 108 and c['delta'] == 0.0
    te, _ = sim.evaluate(np.asarray(c['lam']), r['test_seed'], sim.N_TEST, [0.0, 0.2, r['beta_v9']], delta=0.0, schemes=('util',))
    out['delta0_J108'] = dict(grid02_minus_v9=paired(te[('util', r['beta_v9'])], te[('util', 0.2)]),
                              repro=close(te[('util', 0.2)].mean(), c['test']['util|0.2']))
    # J = 108 at load 216: raw minus bayes at the design
    c, r = R8[(1, 30)], M9[(1, 30)]
    te, _ = sim.evaluate(np.asarray(c['lam']), r['test_seed'], sim.N_TEST, [r['beta_v9']], schemes=('bayes', 'raw'))
    out['load216_J108'] = dict(raw_minus_bayes=paired(te[('bayes', r['beta_v9'])], te[('raw', r['beta_v9'])]))
    return out


def run_task(key):
    return key, pair_tasks() if key == 'pair' else hetero_task(int(key.split('/')[1]))


def main():
    ck = load_json(CKPT, {})
    if ck:
        require_checkpoint(ck, __file__)
    ck["provenance"] = provenance(__file__)
    pending = [key for key in ['pair'] + [f'hetero/{cid}' for cid in range(4)] if key not in ck]
    with Pool(int(os.environ.get('ISAC_NPROC', '2'))) as pool:
        for key, result in pool.imap_unordered(run_task, pending, chunksize=1):
            ck[key] = result
            save_json(ck, CKPT)
            print('done', key, flush=True)
    print('extra CI complete', flush=True)


if __name__ == '__main__':
    main()
