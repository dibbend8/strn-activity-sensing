"""Version 9 main sweep: the 98 configurations of run_experiments.case_list(), simulated at the Version 9 design.

Usage: python3 run_main_v9.py [NPROC]
Writes v9eval/main_v9_checkpoint.json after every case (resume: rerun the same command) and, when all cases are
done, v9eval/main_v9.json.

Per case: Version 9 common-band design (and per-relay design for the Zipf cases); simulation on the Version 8
test seed 10_000 + 100*sid + cid + 1_000_000 with N_TEST frames at betas [0, beta_v9] (+ the Version 8 design
fraction beta_cf for a paired Version 9 minus Version 8 comparison and an exact reproduction check). Schemes: the
case's schemes restricted to ('util', 'bayes'), plus 'raw' where the case already had it (needed for the ablation
table; scheme evaluation consumes no random numbers, so util and bayes are unaffected). Per-relay plans
{'v9': K_rel, 'v8': K_v8} for the Zipf cases with per_cluster=True. Static references as in run_case.
"""
import os
import sys
import time
from multiprocessing import Pool
from reproducibility import provenance, require_checkpoint, close

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v9common import (C, OUT, V8_RESULTS, sim, design_seed, paired, run_design, prior_frames, surrogate_at,  # noqa: E402
                      load_json, save_json)
from run_experiments import case_list  # noqa: E402

CKPT = os.path.join(OUT, 'main_v9_checkpoint.json')
FINAL = os.path.join(OUT, 'main_v9.json')
V8 = {(c['sid'], c['cid']): c for c in load_json(V8_RESULTS)['cases']}


def key(s, b):
    return f"{s}|{float(b)}"


def run_case(cs):
    t0 = time.time()
    lam = np.asarray(cs['lam'], float)
    J = len(lam)
    sid, cid = cs['sid'], cs['cid']
    kap, dl, model, r_nb = cs['kappa0'], cs['delta'], cs['model'], cs.get('r_nb', 5.0)
    rho = 10 ** (cs['rho_db'] / 10)
    v8 = V8[(sid, cid)]
    hetero = cs['sweep'] == 'hetero'
    dseed = design_seed(sid, cid)
    d_com = run_design(lam, model, r_nb, rho, dl, kap, dseed, per_relay=False)
    d_rel = run_design(lam, model, r_nb, rho, dl, kap, dseed, per_relay=True) if hetero else None
    b9 = d_com['beta_sim']
    b8 = v8['beta_cf']
    # surrogate at the simulated common-band plan when its budget differs from the design budget
    if d_com['sense'] and d_com['Q_sim'] != d_com['Q']:
        M = prior_frames(lam, model, r_nb, dseed)
        Ksim = np.full(J, int(d_com['K'][0]))
        d_com['G_pred_at_sim'] = surrogate_at(lam, model, r_nb, rho, dl, kap, Ksim, M)['G']
    else:
        d_com['G_pred_at_sim'] = d_com['G_pred']
    schemes = tuple(s for s in cs['schemes'] if s in ('util', 'bayes', 'raw'))
    betas = sorted({0.0, b9, b8})
    plans = {}
    if hetero:
        if d_rel['sense']:
            plans['v9'] = np.asarray(d_rel['K'], int)
        if v8['plan']['sense']:
            plans['v8'] = np.asarray(v8['plan']['K'], int)
    static_allocations = {}
    for name, minimum in [('integer_prior', 0), ('min1_prior', 1)]:
        if minimum * J <= C:
            allocation, _ = sim.integer_prior_alloc(lam, C, model, r_nb, minimum)
            static_allocations[name] = allocation
    seed = 10_000 + 100 * sid + cid + 1_000_000
    res = sim.evaluate(lam, seed, sim.N_TEST, betas, C=C, delta=dl, kappa0=kap, rho_db=cs['rho_db'], model=model,
                       r_nb=r_nb, schemes=schemes, plans=plans, per_cluster=hetero,
                       static_allocations=static_allocations)
    te, Md = res[0], res[1]
    pc = res[2] if hetero else {}
    base = te[('bayes', 0.0)]
    rec = dict(sweep=cs['sweep'], sid=sid, cid=cid, J=J, Lam=float(lam.sum()), lam=list(map(float, lam)),
               rho_db=cs['rho_db'], model=model, r_nb=r_nb, kappa0=kap, delta=dl, zipf=cs.get('zipf'),
               schemes=list(schemes), test_seed=seed, design_seed=dseed,
               design=d_com, design_rel=d_rel, beta_v9=b9, beta_v8=b8, sense_v9=bool(d_com['sense']),
               sense_v9_rel=(bool(d_rel['sense']) if d_rel else None))
    rec['test'] = {key(s, b): float(v.mean()) for (s, b), v in te.items()}
    rec['diff_sd'] = {key(s, b): float(np.std(v - base, ddof=1)) for (s, b), v in te.items()}
    rec['test_sd'] = {key(s, b): float(np.std(v, ddof=1)) for (s, b), v in te.items()}
    u0 = te[('util', 0.0)]
    rec['gain_v9'] = paired(u0, te[('util', b9)]) if b9 > 0 else dict(gain=0.0, ci95=0.0)
    rec['gain_v9_bayes'] = paired(u0, te[('bayes', b9)]) if b9 > 0 else dict(gain=0.0, ci95=0.0)
    rec['gain_v8'] = paired(u0, te[('util', b8)]) if b8 > 0 else dict(gain=0.0, ci95=0.0)
    rec['v9_minus_v8'] = paired(te[('util', b8)], te[('util', b9)])
    rec['ablation'] = {}
    if b9 > 0:
        for sc in ('bayes', 'raw'):
            if (sc, b9) in te:
                rec['ablation'][sc] = paired(te[(sc, b9)], te[('util', b9)])
    rec['proposed_comparisons'] = {name: paired(te[(name, 0.0)], te[('util', b9)]) for name in static_allocations}
    rec['static_exact'] = v8['static_exact']
    if hetero:
        if 'v9' in plans:
            bp = d_rel['beta_sim']
            pv9 = te[('plan_v9', bp)]
            rec['plan_v9_beta'] = bp
            rec['plan_v9_gain'] = paired(u0, pv9)
            rec['plan_v9_minus_common'] = paired(te[('util', b9)], pv9)
            if 'v8' in plans:
                rec['plan_v9_minus_plan_v8'] = paired(te[('plan_v8', v8['plan']['beta'])], pv9)
        if 'v8' in plans:
            rec['plan_v8_beta'] = v8['plan']['beta']
            rec['plan_v8_gain'] = paired(u0, te[('plan_v8', v8['plan']['beta'])])
        rec['per_cluster'] = {key(s, b): [float(u) for u in v] for (s, b), v in pc.items()}
        rec['per_cluster_load'] = [float(u) for u in Md.mean(0)]
    # reproduction of the stored Version 8 test values on the same frames
    chk = {}
    for k in ('util|0.0', 'bayes|0.0', 'oracle|0.0', 'oracle_util|0.0', key('util', b8), key('bayes', b8),
              'integer_prior|0.0', 'min1_prior|0.0', key('plan_opt', v8['plan']['beta'])):
        kk = k.replace('plan_opt', 'plan_v8')
        if k in v8['test'] and kk in rec['test']:
            chk[k] = dict(v8=v8['test'][k], v9run=rec['test'][kk], equal=close(v8['test'][k], rec['test'][kk]),
                          absdiff=abs(v8['test'][k] - rec['test'][kk]))
    rec['repro'] = chk
    if key('util', b9) in v8['test']:
        rec['repro']['util_at_beta_v9_on_v8_grid'] = dict(v8=v8['test'][key('util', b9)], v9run=rec['test'][key('util', b9)])
    rec['secs'] = time.time() - t0
    print(f"done {cs['sweep']} sid={sid} cid={cid} J={J} Lam={lam.sum():g}: v9 {'sense' if d_com['sense'] else 'skip'} "
          f"beta={b9:.5f} gain={rec['gain_v9']['gain']:+.3f} (v8 beta={b8:.5f} gain={rec['gain_v8']['gain']:+.3f}) "
          f"repro={all(v['equal'] for v in chk.values() if 'equal' in v)} {rec['secs']:.0f}s", flush=True)
    return rec


def main(nproc=2):
    cases = case_list()
    ck = load_json(CKPT, dict(version=9, cases=[]))
    if os.path.exists(CKPT):
        require_checkpoint(ck, __file__)
    done = {(r['sid'], r['cid']): r for r in ck['cases']}
    order = sorted(range(len(cases)), key=lambda i: -len(cases[i]['lam']))
    pending = [cases[i] for i in order if (cases[i]['sid'], cases[i]['cid']) not in done]
    print(f"{len(done)} done, {len(pending)} pending", flush=True)
    t0 = time.time()
    if pending:
        with Pool(nproc) as pool:
            for rec in pool.imap_unordered(run_case, pending, chunksize=1):
                done[(rec['sid'], rec['cid'])] = rec
                save_json(dict(version=10, provenance=provenance(__file__), cases=list(done.values())), CKPT)
                print(f"  checkpoint {len(done)}/{len(cases)} after {time.time() - t0:.0f}s", flush=True)
    if len(done) == len(cases):
        recs = [done[(c['sid'], c['cid'])] for c in cases]
        save_json(dict(version=10, provenance=provenance(__file__), design='guarded PI-calibrated surrogate with heuristic budget window, policy_term=False',
                       params=dict(C=C, n_test=sim.N_TEST, design_frames=10000), cases=recs), FINAL)
        print('all cases complete', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
