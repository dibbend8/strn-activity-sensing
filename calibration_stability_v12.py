#!/usr/bin/env python3
"""Repeated-calibration diagnostic for the unchanged Version 12 probe rule.

Run from the code directory with the pinned requirements installed:
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
    python calibration_stability_v12.py --output results/calibration_stability_v12.json

The four cases are fixed before repetition: dense J=3, near-transition J=15,
sparse nominal J=108 and sparsest J=432, at total mean 108. Each sample size uses eight
independent design seeds. Unique selected plans are evaluated once per case on
the same independent 20,000-frame test set. Core numerical files are untouched.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import scipy
import numba
import isac_ra_sim as S
from design_v9 import design_v9

SIZES = (1000, 3000, 10000)
REPEATS = 8
CASES = (("dense", 3), ("near_boundary", 15), ("sparse_nominal", 108), ("sparsest", 432))
PARAMS = dict(C=210, delta=0.05, kappa0=21000, rho=1.0,
              model="poisson", r_nb=5.0, beta_max=0.5, per_relay=False)
FILES = ("src/isac_ra_sim.py", "src/design_v9.py", "src/ceilings.py")


def hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in FILES}


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def estimate(values):
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)),
                ci95_halfwidth=float(1.96 * values.std(ddof=1) / np.sqrt(len(values))))


def plan_key(K):
    K = tuple(int(k) for k in K)
    assert min(K) == max(K), "This diagnostic evaluates common-band plans."
    return "skip" if not any(K) else f"common_K{K[0]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/calibration_stability_v12.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}; use a new --output path.")
    t0 = time.perf_counter()
    baseline_hashes = hashes()
    record = dict(
        numerical_revision=12,
        experiment="repeated calibration of unchanged common-band probe rule",
        params=PARAMS,
        calibration_sizes=list(SIZES), repetitions=REPEATS, test_frames=20000,
        seeds=dict(design="12100000 + 100000*case_index + 10000*size_index + repetition",
                   test="22200000 + case_index"),
        source_sha256=baseline_hashes,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__, numba=numba.__version__,
                         platform=platform.platform()),
        interpretation=("Design seeds are independent across all repetitions and sizes. "
                        "Test frames are independent of every calibration sample and "
                        "shared across unique selected plans within each case. Pointwise "
                        "95% normal-approximation intervals condition on a fixed plan. "
                        "Across-calibration ranges and standard deviations describe only "
                        "these eight replications and reuse the same test set; they are "
                        "not confidence intervals for decision reliability or a uniform "
                        "surrogate-error certificate. No grid-optimal plan is used."),
        cases=[], complete=False)
    for case_index, (name, J) in enumerate(CASES):
        lam = np.full(J, 108.0 / J)
        c = dict(name=name, J=J, total_mean=108.0, lam=lam.tolist(),
                 test_seed=22200000 + case_index, calibrations=[])
        record["cases"].append(c)
        case_t0 = time.perf_counter()
        for size_index, T in enumerate(SIZES):
            for repetition in range(REPEATS):
                seed = 12100000 + 100000 * case_index + 10000 * size_index + repetition
                d = design_v9(lam, frames=T, seed=seed, **PARAMS)
                assert len(d["K"]) == J and all(k >= 0 and int(k) == k for k in d["K"])
                assert sum(d["K"]) == d["S"]
                assert S.budget(d["beta"], PARAMS["C"], PARAMS["delta"], PARAMS["kappa0"]) == d["Q"]
                assert (d["G_best_window"] > 0) == d["sense"]
                if d["sense"]:
                    assert d["beta"] == d["S"] / PARAMS["kappa0"]
                    assert 0 < d["beta"] <= PARAMS["beta_max"]
                else:
                    assert not any(d["K"]) and d["beta"] == 0 and d["Q"] == PARAMS["C"]
                c["calibrations"].append(dict(T=T, repetition=repetition, seed=seed,
                                                plan_key=plan_key(d["K"]), design=d))
                save(args.output, record)
            rows = [r for r in c["calibrations"] if r["T"] == T]
            print(f"{name} J={J} T={T}: sense {sum(r['design']['sense'] for r in rows)}/{REPEATS}; "
                  f"plans {sorted(set(r['plan_key'] for r in rows))}; {time.perf_counter()-case_t0:.1f}s", flush=True)

        # Evaluate the exact selected plans without reconstructing beta by rounding.
        plans = {r["plan_key"]: np.asarray(r["design"]["K"], int)
                 for r in c["calibrations"] if r["design"]["sense"]}
        static_n, static_value = S.integer_prior_alloc(lam, PARAMS["C"], "poisson", 5.0)
        values, traffic = S.evaluate(
            lam, c["test_seed"], record["test_frames"], [0.0], C=PARAMS["C"],
            delta=PARAMS["delta"], kappa0=PARAMS["kappa0"], rho_db=0.0,
            model="poisson", r_nb=5.0, schemes=("util",), plans=plans,
            static_allocations={"integer_prior": static_n})
        base = values[("util", 0.0)]
        best_static = values[("integer_prior", 0.0)]
        c["static"] = dict(proportional=estimate(base),
                           proportional_exact=S.vp_exact(lam, PARAMS["C"], "poisson", 5.0),
                           integer_optimal=estimate(best_static),
                           integer_optimal_exact=float(static_value),
                           integer_allocation=static_n.tolist())
        c["plans"] = {"skip": dict(K=[0] * J, Q=PARAMS["C"], beta=0.0,
                                    throughput=estimate(base),
                                    gain_vs_proportional=estimate(base-base),
                                    gain_vs_integer_static=estimate(base-best_static))}
        for key, K in plans.items():
            beta = float(K.sum()) / PARAMS["kappa0"]
            val = values[("plan_" + key, beta)]
            assert len(val) == record["test_frames"] and np.all(np.isfinite(val))
            assert np.all(val >= 0) and np.all(val <= S.budget(beta, PARAMS["C"], PARAMS["delta"], PARAMS["kappa0"]) + 1e-10)
            c["plans"][key] = dict(K=K.tolist(), Q=S.budget(beta, PARAMS["C"], PARAMS["delta"], PARAMS["kappa0"]),
                                    beta=beta, throughput=estimate(val),
                                    gain_vs_proportional=estimate(val-base),
                                    gain_vs_integer_static=estimate(val-best_static))
        c["summary"] = []
        for T in SIZES:
            rows = [r for r in c["calibrations"] if r["T"] == T]
            keys = [r["plan_key"] for r in rows]
            gains = np.array([c["plans"][k]["gain_vs_proportional"]["mean"] for k in keys])
            betas = [r["design"]["beta"] for r in rows]
            scores = [r["design"]["G_best_window"] for r in rows]
            c["summary"].append(dict(T=T, sense_count=sum(r["design"]["sense"] for r in rows),
                repeats=REPEATS, selected_plan_counts={k: keys.count(k) for k in sorted(set(keys))},
                beta_min=min(betas), beta_max=max(betas),
                K_min=min(min(r["design"]["K"]) for r in rows),
                K_max=max(max(r["design"]["K"]) for r in rows),
                Q_min=min(r["design"]["Q"] for r in rows), Q_max=max(r["design"]["Q"] for r in rows),
                best_score_min=min(scores), best_score_max=max(scores),
                heldout_gain_mean=float(gains.mean()), heldout_gain_min=float(gains.min()),
                heldout_gain_max=float(gains.max()),
                across_calibration_sd_of_heldout_gain=float(gains.std(ddof=1))))
        c["runtime_s"] = time.perf_counter() - case_t0
        c["checks"] = dict(all_sample_counts_integer_and_feasible=True,
                            all_selected_scores_follow_strict_positive_rule=True,
                            unique_plan_test_evaluation=True,
                            calibration_seeds_distinct=len({r["seed"] for r in c["calibrations"]}) == len(c["calibrations"]),
                            test_seed_disjoint=c["test_seed"] not in {r["seed"] for r in c["calibrations"]})
        assert all(c["checks"].values())
        print(f"{name} validation complete: {len(plans)} sensed plans, {c['runtime_s']:.1f}s", flush=True)
        save(args.output, record)
    assert hashes() == baseline_hashes, "Core source changed during the diagnostic."
    all_seeds = [r["seed"] for c in record["cases"] for r in c["calibrations"]]
    assert len(set(all_seeds)) == len(all_seeds)
    record["core_sources_unchanged"] = True
    record["runtime_s"] = time.perf_counter() - t0
    record["complete"] = True
    save(args.output, record)
    print(f"Complete: {record['runtime_s']:.1f}s, {args.output}", flush=True)


if __name__ == "__main__":
    main()
