"""Version 9 supplementary experiments on the Version 8 seeds.

Usage: python3 run_supp_v9.py [NPROC]
Checkpoint: v9eval/supp_v9_checkpoint.json (one entry per task id; rerun to resume). Final: v9eval/supp_v9.json.

Tasks
  heterosnr/<i>   50 equal clusters, SNR settings (0,0), (-5,5), (-15,5) dB, seed 4_200_000 + i: Version 9 common-band
                  and per-relay designs (per-relay SNR known), simulated with the Version 8 common and per-relay plans.
  refined/<i>     (J, Lam) = (27,108), (54,108), (108,108), (108,216): test seed 3_000_000 + i + 1_000_000, betas
                  [0, refined best, Version 8 design, Version 9 design] (the refined best is the stored selection).
  env/<i>         uncertainty environments (J, family) = (20, power), (54, power), (20, prior), (54, prior):
                  16 environments x 2000 frames, Version 8 seeds; unknown power uses the nominal Version 9 design,
                  prior mismatch redesigns with design_v9 from the erroneous means (common band).
  robust/<J>/<i>  robustness case i of run_experiments.robustness, design frozen at the nominal Version 9 fraction
                  (Version 8 fraction simulated as well, for reproduction and pairing).
  event/<J>       event-level check at beta in {0, nominal Version 9 fraction}, seed 10_900 + J + int(1000 beta).
Nominal designs (load 108, Poisson, 0 dB, delta 0.05, kappa0 21000): J = 3 and 54 reuse the main-sweep design seeds
of the clusters cases (identical designs); J = 20 uses seed 7_020_020.
"""
import os
import sys
import time
from multiprocessing import Pool
from reproducibility import provenance, require_checkpoint, close

import numpy as np
from scipy.stats import t as tdist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v9common import (C, OUT, V8_RESULTS, V8_SUPP, sim, design_seed, paired, run_design, load_json,  # noqa: E402
                      save_json)

DELTA, KAPPA = 0.05, 21000.0
CKPT = os.path.join(OUT, 'supp_v9_checkpoint.json')
FINAL = os.path.join(OUT, 'supp_v9.json')
R8 = load_json(V8_RESULTS)
SUP8 = load_json(V8_SUPP)['results']
NOMINAL_SEEDS = {3: design_seed(1, 1), 54: design_seed(1, 9), 20: 7_020_020,
                 27: design_seed(1, 7), 108: design_seed(1, 10)}
_cache = {}


def hw(x):
    """Unpaired 95% half-width of a test-frame mean."""
    x = np.asarray(x, float)
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def nominal_design(J, Lam=108):
    k = (J, Lam)
    if k not in _cache:
        seed = NOMINAL_SEEDS[J] if Lam == 108 else design_seed(1, 30)  # (108, 216): clusters sid=1 cid=30
        _cache[k] = run_design(np.full(J, Lam / J), 'poisson', 5.0, 1.0, DELTA, KAPPA, seed)
    return _cache[k]


def heterosnr(i):
    low, high = [(0, 0), (-5, 5), (-15, 5)][i]
    v8 = next(r for r in SUP8 if r['kind'] == 'heterosnr' and r['low_db'] == low and r['high_db'] == high)
    J, total = 50, 108
    lam = np.full(J, total / J)
    snr = np.array([low] * (J // 2) + [high] * (J // 2), float)
    rho = 10 ** (snr / 10)
    dseed = 7_420_000 + i
    dc = run_design(lam, 'poisson', 5.0, rho, DELTA, KAPPA, dseed, per_relay=False)
    dr = run_design(lam, 'poisson', 5.0, rho, DELTA, KAPPA, dseed, per_relay=True)
    seed = 4_200_000 + i
    plans = {'v8': np.asarray(v8['K_general'], int)}
    if dr['sense']:
        plans['v9'] = np.asarray(dr['K'], int)
    betas = sorted({0.0, dc['beta_sim'], v8['beta_common']})
    te, _ = sim.evaluate(lam, seed, sim.N_TEST, betas, rho_db=snr, plans=plans, schemes=('util', 'bayes'))
    none = te[('bayes', 0.0)]
    com9 = te[('util', dc['beta_sim'])]
    com8 = te[('util', v8['beta_common'])]
    gen8 = te[('plan_v8', v8['beta_general'])]
    rel9 = te[('plan_v9', dr['beta_sim'])] if dr['sense'] else none
    return dict(kind='heterosnr', low_db=low, high_db=high, J=J, Lam=total, n_test=sim.N_TEST, test_seed=seed,
                design_common=dc, design_rel=dr, beta_common=dc['beta_sim'], beta_rel=dr['beta_sim'],
                K_rel=dr['K'], throughput_no_sensing=float(none.mean()), throughput_common=float(com9.mean()),
                throughput_rel=float(rel9.mean()),
                hw_no_sensing=hw(none), hw_common=hw(com9), hw_rel=hw(rel9),
                common_minus_none=paired(none, com9), rel_minus_none=paired(none, rel9), rel_minus_common=paired(com9, rel9),
                common_v9_minus_v8=paired(com8, com9), rel_v9_minus_v8=paired(gen8, rel9),
                v8=dict(beta_common=v8['beta_common'], beta_general=v8['beta_general'],
                        throughput_common=float(com8.mean()), throughput_general=float(gen8.mean())),
                repro=dict(no_sensing=[v8['throughput_no_sensing'], float(none.mean())],
                           common=[v8['throughput_common'], float(com8.mean())],
                           general=[v8['throughput_general'], float(gen8.mean())]))


def refined(i):
    J, total = [(27, 108), (54, 108), (108, 108), (108, 216)][i]
    v8 = next(r for r in SUP8 if r['kind'] == 'refined' and r['J'] == J and r['Lam'] == total)
    lam = np.full(J, total / J)
    d = nominal_design(J, total)
    b9, b8, bref = d['beta_sim'], v8['beta_cf'], v8['beta_refined']
    seed = 3_000_000 + i + 1_000_000
    te, _ = sim.evaluate(lam, seed, v8['n_test'], sorted({0.0, bref, b8, b9}), schemes=('util', 'bayes'))
    u9, u8, uref = te[('util', b9)], te[('util', b8)], te[('util', bref)]
    return dict(kind='refined', J=J, Lam=total, test_seed=seed, design=d, beta_v9=b9, K_v9=int(round(b9 * KAPPA / J)),
                beta_v8=b8, K_v8=int(round(b8 * KAPPA / J)), beta_refined=bref, K_refined=v8['K_selected'],
                throughput_v9=float(u9.mean()), throughput_v8=float(u8.mean()), throughput_refined=float(uref.mean()),
                throughput_no_sensing=float(te[('bayes', 0.0)].mean()),
                refined_minus_v9=paired(u9, uref), v9_minus_v8=paired(u8, u9),
                repro=dict(throughput_cf=[v8['throughput_cf'], float(u8.mean())],
                           throughput_refined=[v8['throughput_refined'], float(uref.mean())]))


def environments(i):
    J, family = [(20, 'unknown_power'), (54, 'unknown_power'), (20, 'prior_redesign'), (54, 'prior_redesign')][i]
    v8 = next(r for r in SUP8 if r['kind'] == 'environments' and r['J'] == J and r['family'] == family)
    lam = np.full(J, 108 / J)
    nominal = nominal_design(J)['beta_sim']
    environments_, frames = 16, 2000
    gains, betas, details = [], [], []
    for e in range(environments_):
        rng = np.random.default_rng(6_100 + i * 100 + e)
        params = {}
        if family == 'unknown_power':
            params['power'] = rng.uniform(0.5, 2, J)
            beta, dd = nominal, None
        else:
            params['est_lam'] = lam * rng.uniform(0.5, 1.5, J)
            dd = run_design(params['est_lam'], 'poisson', 5.0, 1.0, DELTA, KAPPA, 7_500_000 + i * 100 + e)
            beta = dd['beta_sim']
        seed = 5_000_000 + i * 100 + e
        te, _ = sim.evaluate(lam, seed, frames, [0, beta], schemes=('util', 'bayes'), **params)
        g = paired(te[('bayes', 0)], te[('util', beta)])
        gains.append(g['gain'])
        betas.append(beta)
        v8d = v8['details'][e]
        details.append(dict(environment=e, seed=seed, beta=beta, v8_beta=v8d['beta'], v8_gain=v8d['gain'],
                            design=(dict(sense=dd['sense'], K=dd['K'], G_pred=dd['G_pred'], Q=dd['Q'])
                                    if dd else None),
                            parameters={k: list(map(float, v)) for k, v in params.items()}, **g))
    g = np.asarray(gains)
    return dict(kind='environments', J=J, family=family, environments=environments_, frames_per_environment=frames,
                gain_mean=float(g.mean()),
                environment_ci95=float(tdist.ppf(.975, environments_ - 1) * g.std(ddof=1) / np.sqrt(environments_)),
                negative_gain_environments=int((g < 0).sum()), sensing_environments=int((np.asarray(betas) > 0).sum()),
                beta_min=float(min(betas)), beta_max=float(max(betas)), nominal_beta=nominal,
                v8=dict(gain_mean=v8['gain_mean'], environment_ci95=v8['environment_ci95'],
                        negative_gain_environments=v8['negative_gain_environments'], beta_min=v8['beta_min'],
                        beta_max=v8['beta_max']), details=details)


ROB_CASES = None


def robust(J, i):
    lam = np.full(J, 108 / J)
    base_seed = 10_600 if J == 20 else 10_650
    nb9 = nominal_design(J)['beta_sim']
    nb8 = R8['robust_nominal_beta'][str(J)]
    power = np.random.default_rng(777).uniform(0.5, 2.0, size=J)
    cases = [("Nominal model", {}),
             ("Received probe power per relay ~ U[0.5, 2] (unknown)", dict(power=list(power))),
             ("Log-normal per-device probe power, 4 dB spread", dict(shadow_db=4.0)),
             ("Probe SNR -3 dB, estimator assumes 0 dB", dict(rho_db=-3.0, rho_assumed_db=0.0)),
             ("20% thinning with Poisson immigration before access", dict(turnover=0.2)),
             ("Probe leakage 5% from each of 2 neighbours", dict(leak=0.05)),
             ("Prior mean overestimated by 25%", dict(est_lam=list(1.25 * lam))),
             ("Prior mean underestimated by 25%", dict(est_lam=list(0.75 * lam)))]
    name, kw = cases[i]
    kk = dict(C=C, delta=DELTA, kappa0=KAPPA, schemes=('util', 'bayes'))
    kk.update(kw)
    te, _ = sim.evaluate(lam, base_seed + i + 1_000_000, sim.N_TEST, sorted({0.0, nb9, nb8}), **kk)
    skip, fro, frb, fro8 = te[('bayes', 0.0)], te[('util', nb9)], te[('bayes', nb9)], te[('util', nb8)]
    d, db = fro - skip, frb - skip
    v8 = R8['robustness'][str(J)][i]
    assert v8['case'] == name
    return dict(kind='robust', J=J, index=i, case=name, skip=float(skip.mean()), skip_hw=hw(skip), frozen_hw=hw(fro),
                frozen=float(fro.mean()),
                frozen_gain=float(d.mean()), frozen_ci=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), beta=float(nb9),
                frozen_bayes_gain=float(db.mean()), frozen_bayes_ci=float(1.96 * db.std(ddof=1) / np.sqrt(len(db))),
                oracle=float(te[('oracle', 0.0)].mean()), oracle_util=float(te[('oracle_util', 0.0)].mean()),
                v9_minus_v8=paired(fro8, fro), v8_frozen_gain_rerun=float((fro8 - skip).mean()),
                repro=dict(skip=[v8['skip'], float(skip.mean())], frozen_v8=[v8['frozen'], float(fro8.mean())]))


def event(J):
    lam = [108 / J] * J
    b9 = nominal_design(J)['beta_sim']
    out = []
    for b in sorted({0.0, b9}):
        e, f = sim.event_level(lam, 10_900 + J + int(1000 * b), 5000, b, C, DELTA, KAPPA)
        d = e - f
        out.append(dict(J=J, Lam=108, beta=b, seed=10_900 + J + int(1000 * b), event=float(e.mean()),
                        formula=float(f.mean()), diff=float(d.mean()), diff_ci=float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))))
    return dict(kind='event', J=J, rows=out)


def run_task(tid):
    t0 = time.time()
    parts = tid.split('/')
    if parts[0] == 'heterosnr':
        r = heterosnr(int(parts[1]))
    elif parts[0] == 'refined':
        r = refined(int(parts[1]))
    elif parts[0] == 'env':
        r = environments(int(parts[1]))
    elif parts[0] == 'robust':
        r = robust(int(parts[1]), int(parts[2]))
    else:
        r = event(int(parts[1]))
    r['task'] = tid
    r['secs'] = time.time() - t0
    print(f"done {tid} in {r['secs']:.0f}s", flush=True)
    return r


def tasks():
    ts = [f'robust/54/{i}' for i in range(8)] + [f'refined/{i}' for i in (2, 3, 1, 0)]
    ts += [f'heterosnr/{i}' for i in range(3)] + [f'env/{i}' for i in range(4)]
    ts += [f'robust/20/{i}' for i in range(8)] + [f'event/{J}' for J in (3, 20, 54)]
    return ts


def main(nproc=2):
    ck = load_json(CKPT, dict(version=9, results={}))
    if os.path.exists(CKPT):
        require_checkpoint(ck, __file__)
    done = ck['results']
    pending = [t for t in tasks() if t not in done]
    print(f"{len(done)} done, {len(pending)} pending", flush=True)
    if pending:
        with Pool(nproc) as pool:
            for r in pool.imap_unordered(run_task, pending, chunksize=1):
                done[r['task']] = r
                save_json(dict(version=10, provenance=provenance(__file__), results=done), CKPT)
    if all(t in done for t in tasks()):
        save_json(dict(version=10, provenance=provenance(__file__), results=[done[t] for t in tasks()]), FINAL)
        print('all supplementary tasks complete', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
