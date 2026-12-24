"""Expected-success allocation versus the exact posterior-optimal allocation (dynamic programming).

Usage: python3 allocator_validation.py OUT_JSON
For each configuration, frames are drawn from the model; for every frame the script computes the exact
posterior expected successes U_j(n), the majorant allocation N^m with its bound (Proposition 2), the
allocation after improving transfers, and the dynamic-programming optimum. Seeds are fixed.
"""
import json
import sys

import numpy as np
from scipy.special import gammaln

from isac_ra_sim import posterior_optimal_dp, posterior_utilities, util_alloc

CONFIGS = [  # (J, lambda, K, Q)
    (6, 3.0, 20, 27), (6, 3.0, 80, 23), (4, 6.0, 30, 20), (10, 1.0, 15, 16), (8, 2.0, 25, 14), (3, 12.0, 60, 30)]
FRAMES = 2000


def main(out):
    rows = []
    for index, (J, lam, K, Q) in enumerate(CONFIGS):
        rng = np.random.default_rng(9_000 + index)
        lamv = np.full(J, lam)
        M = rng.poisson(lamv, (FRAMES, J))
        A = rng.gamma(K, (1 + M) / K)
        Nr, cert = util_alloc(A, np.full(J, K), 1.0, lamv, "poisson", 5.0, Q,
                              return_certificate=True)
        U = posterior_utilities(A, np.full(J, K), 1.0, lamv, "poisson", 5.0, Q,
                                support_max=cert['support_max'])
        Nm = cert['majorant_allocation']
        idx = (np.arange(FRAMES)[:, None], np.arange(J)[None, :], Nm)
        bound = cert['envelope_gap']
        val_m = U[idx].sum(1)
        val_r = cert['utility_value']
        val_opt = np.array([posterior_optimal_dp(U[f], Q)[1] for f in range(FRAMES)])
        rows.append(dict(J=J, lam=lam, K=K, Q=Q, frames=FRAMES,
                         gap_majorant_mean=float((val_opt - val_m).mean()), gap_majorant_max=float((val_opt - val_m).max()),
                         bound_mean=float(bound.mean()), bound_max=float(bound.max()),
                         bound_holds=bool(np.all(val_opt - val_m <= bound + 1e-9)),
                         final_bound_holds=bool(np.all(val_opt - val_r <= cert["final_gap_bound"] + 1e-9)),
                         max_posterior_tail_bound=float(cert["posterior_tail_bound"].max()),
                         actual_allocator_path=True,
                         gap_final_mean=float((val_opt - val_r).mean()), gap_final_max=float((val_opt - val_r).max()),
                         frames_at_optimum=float(np.mean(val_opt - val_r <= 1e-9)),
                         optimum_mean=float(val_opt.mean())))
        print(rows[-1], flush=True)
    json.dump(dict(configs=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "allocator_validation.json")
