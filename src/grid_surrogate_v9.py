"""Version 9 surrogate G~ at the grid fractions of the equal-cluster cases J = 12, 54, 108 (total load 108), against
the stored simulated gains util|beta - util|0 (for the text on Fig. fbeta). Writes grid_surrogate_v9.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v9common import OUT, V8_RESULTS, sim, design_seed, prior_frames, surrogate_at, load_json, save_json

R = load_json(V8_RESULTS)
out = {}
for J, cid in ((12, 5), (54, 9), (108, 10)):
    c = next(x for x in R['cases'] if x['sid'] == 1 and x['cid'] == cid)
    assert c['J'] == J and abs(c['Lam'] - 108) < 1e-9
    lam = np.asarray(c['lam'])
    M = prior_frames(lam, 'poisson', 5.0, design_seed(1, cid))
    cache, rows = {}, []
    for b in R['params']['beta_grid']:
        K = sim.equal_K(b, J, 21000.0)
        if b == 0 or K < 1:
            continue
        g = surrogate_at(lam, 'poisson', 5.0, 1.0, 0.05, 21000.0, np.full(J, K), M, cache, beta=b)
        assert g['Q'] == sim.budget(b, 210, 0.05, c["kappa0"])
        simg = c['test'][f'util|{b}'] - c['test']['util|0.0']
        sim_hw = 1.96 * c['diff_sd'][f'util|{b}'] / np.sqrt(R['params']['n_test'])
        rows.append(dict(beta=b, K=K, Q=g['Q'], pred=g['G'], pred_hw=g['hw'], sim=simg, sim_hw=sim_hw, err=g['G'] - simg,
                         err_hw=float(np.hypot(g['hw'], sim_hw))))
        print(J, b, K, round(g['G'], 2), round(simg, 2), round(g['G'] - simg, 2), flush=True)
    out[str(J)] = rows
save_json(out, os.path.join(OUT, 'grid_surrogate_v9.json'))
