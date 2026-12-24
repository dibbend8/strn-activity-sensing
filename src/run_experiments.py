"""Runs every experiment reported in the paper (Version 8) and writes results.json.

Usage: python3 run_experiments.py OUTDIR
Seeds: training seed = 10_000 + 100*sweep_id + case_id, test seed = training seed + 1_000_000.
Robustness: 10_600 (J=20) or 10_650 (J=54), + case + 1_000_000 for test; event-level: 10_900 + J + 1000*beta.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from reproducibility import provenance, require_checkpoint

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from isac_ra_sim import (BETA_GRID, N_TEST, N_TRAIN, closed_form_homog, evaluate, event_level, opt_plan,
                         rounding_term, theory, theory_beta, integer_prior_alloc, budget)

C, DELTA, KAPPA0 = 210, 0.05, 21000.0
JS = [2, 3, 4, 6, 9, 12, 18, 27, 36, 54, 108]
JS_SHORT = [3, 6, 12, 27, 54, 108]


def case_list():
    cases = []
    add = cases.append
    # 1: number of clusters at fixed total load (nominal: 0 dB, kappa0 = 21000, delta = 0.05)
    for li, Lam in enumerate([108, 216]):
        for ji, J in enumerate(JS):
            add(dict(sweep="clusters", sid=1, cid=li * 20 + ji, lam=[Lam / J] * J, schemes=("util", "bayes", "raw", "zhao")))
    # 2: probe SNR
    for ri, rdb in enumerate([-5.0, 5.0]):
        for ji, J in enumerate(JS):
            add(dict(sweep="snr", sid=2, cid=ri * 20 + ji, lam=[108 / J] * J, rho_db=rdb))
    # 3: total load, J = 20, with and without access control
    for ci, Lam in enumerate([20, 40, 60, 80, 100, 140, 180, 220, 260, 300]):
        add(dict(sweep="load", sid=3, cid=ci, lam=[Lam / 20] * 20, schemes=("util", "bayes", "zhao", "bayes_ac")))
    # 4: over-dispersed (bursty) traffic
    for gi, J in enumerate([3, 20]):
        for ri, r in enumerate([20.0, 5.0, 2.0, 1.0]):
            add(dict(sweep="dispersion", sid=4, cid=gi * 10 + ri, lam=[108 / J] * J, model="nb", r_nb=r))
    # 5: heterogeneous loads, J = 50, Zipf profile
    for si, s in enumerate([0.0, 0.5, 1.0, 1.5]):
        w = np.arange(1, 51, dtype=float) ** (-s)
        add(dict(sweep="hetero", sid=5, cid=si, lam=list(108 * w / w.sum()), schemes=("util", "bayes", "zhao"), zipf=s))
    # 7: full-band probe samples per frame (kappa0 = C b_p / zeta: 33, 100, 300 samples per RU)
    for ki, kap in enumerate([7000.0, 63000.0]):
        for ji, J in enumerate(JS_SHORT):
            add(dict(sweep="kappa", sid=7, cid=ki * 20 + ji, lam=[108 / J] * J, kappa0=kap))
    # 8: control-loop overhead
    for di, dl in enumerate([0.0, 0.10, 0.15]):
        for ji, J in enumerate(JS_SHORT):
            add(dict(sweep="delta", sid=8, cid=di * 20 + ji, lam=[108 / J] * J, delta=dl))
    # 9: sparse clusters at total load 108 (lambda = 0.5 and 0.25)
    for ci_, J in enumerate([216, 432]):
        add(dict(sweep="sparse", sid=9, cid=ci_, lam=[108 / J] * J))
    for c in cases:
        c.setdefault("rho_db", 0.0)
        c.setdefault("schemes", ("util", "bayes"))
        c.setdefault("model", "poisson")
        c.setdefault("kappa0", KAPPA0)
        c.setdefault("delta", DELTA)
    return cases


def run_case(cs):
    t0 = time.time()
    lam = np.asarray(cs["lam"], float)
    seed = 10_000 + 100 * cs["sid"] + cs["cid"]
    kap, dl, model, r_nb = cs["kappa0"], cs["delta"], cs["model"], cs.get("r_nb", 5.0)
    kw = dict(C=C, delta=dl, kappa0=kap, rho_db=cs["rho_db"], model=model, r_nb=r_nb, schemes=cs["schemes"])
    rho = 10 ** (cs["rho_db"] / 10)
    b_cf, g_cf = theory_beta(lam, C, dl, kap, rho, model, r_nb)
    plan = opt_plan(lam, C, dl, kap, rho, model, r_nb)
    homog = len(set(np.round(lam, 9))) == 1
    plans = {} if homog else {"opt": plan["K"]}
    static_allocations, static_exact = {}, {}
    for name, minimum in [("integer_prior", 0), ("min1_prior", 1)]:
        if minimum * len(lam) <= C:
            allocation, expected = integer_prior_alloc(lam, C, model, r_nb, minimum)
            static_allocations[name] = allocation
            service = np.where(allocation > 0, np.exp(-lam / np.maximum(allocation, 1)) if model == "poisson"
                               else (1 + lam / (r_nb * np.maximum(allocation, 1))) ** (-r_nb - 1), 0)
            static_exact[name] = dict(N=allocation.tolist(), throughput=expected,
                                     jain=float(service.sum() ** 2 / (len(lam) * np.sum(service ** 2))),
                                     minimum_service=float(service.min()))
    tr, _ = evaluate(lam, seed, N_TRAIN, BETA_GRID, **kw)
    res_te = evaluate(lam, seed + 1_000_000, N_TEST, sorted(set(BETA_GRID + [b_cf])), plans=plans,
                      per_cluster=(cs["sweep"] == "hetero"), static_allocations=static_allocations, **kw)
    te, Md = res_te[0], res_te[1]
    pc = res_te[2] if len(res_te) == 3 else {}
    rec = dict(cs)
    rec["schemes"] = list(cs["schemes"])
    rec.update(J=len(lam), Lam=float(lam.sum()), beta_cf=b_cf, G_cf=g_cf, offered=float(Md.sum(1).mean()))
    rec["plan"] = dict(K=[int(k) for k in plan["K"]], beta=float(plan["beta"]), G=plan["G"], G_real=plan["G_real"],
                       sense=plan["sense"], x=[float(v) for v in plan["x"]], net=[float(v) for v in plan["net"]],
                       status=plan["status"], capped=plan.get("capped", False))
    rec["static_exact"] = static_exact
    rec["train"] = {f"{s}|{b}": float(v.mean()) for (s, b), v in tr.items()}
    rec["test"] = {f"{s}|{b}": float(v.mean()) for (s, b), v in te.items()}
    base = te[("bayes", 0.0)]
    rec["diff_sd"] = {f"{s}|{b}": float(np.std(v - base, ddof=1)) for (s, b), v in te.items()}
    rec["test_sd"] = {f"{s}|{b}": float(np.std(v, ddof=1)) for (s, b), v in te.items()}
    proposed = te[("util", b_cf)]
    rec["proposed_comparisons"] = {}
    for name in static_allocations:
        diff = proposed - te[(name, 0.0)]
        rec["proposed_comparisons"][name] = dict(gain=float(diff.mean()),
                                               ci95=float(1.96 * diff.std(ddof=1) / np.sqrt(N_TEST)))
    rec["ablation"] = {}
    if b_cf > 0:
        for sc in cs["schemes"]:
            if sc in ("bayes", "raw") and (sc, b_cf) in te:
                diff = proposed - te[(sc, b_cf)]
                rec["ablation"][sc] = dict(gain=float(diff.mean()), ci95=float(1.96 * diff.std(ddof=1) / np.sqrt(N_TEST)))
    if plans:
        diff = te[("plan_opt", plan["beta"])] - proposed
        rec["plan_vs_common"] = dict(gain=float(diff.mean()), ci95=float(1.96 * diff.std(ddof=1) / np.sqrt(N_TEST)))
    rec["theory_G"] = {str(b): float(theory(lam, b, C, dl, kap, rho, model, r_nb)[0]) for b in BETA_GRID if b > 0}
    rec["theory_G_lin"] = {str(b): float(theory(lam, b, C, dl, kap, rho, model, r_nb, exact_cost=False)[0])
                           for b in BETA_GRID if b > 0}
    if homog:
        D = 1.0 if model == "poisson" else 1 + lam[0] / r_nb
        rec["closed_form"] = closed_form_homog(lam[0], len(lam), C, dl, kap, rho, D, model, r_nb)
    if b_cf > 0:
        rec["G_exact"] = float(theory(lam, b_cf, C, dl, kap, rho, model, r_nb)[0])
        rec["G_round"] = rounding_term(lam, b_cf, C, dl, kap, rho, model, r_nb)
    if cs["sweep"] == "hetero":
        rec["per_cluster"] = {f"{s}|{b}": [float(u) for u in v] for (s, b), v in pc.items()}
        rec["per_cluster_load"] = [float(u) for u in Md.mean(0)]
    rec["secs"] = time.time() - t0
    print(f"completed {cs['sweep']} J={len(lam)} load={lam.sum():g} in {rec['secs']:.1f}s", flush=True)
    return rec


def robustness(J=20, base_seed=10_600):
    """Actual integer design frozen at its nominal value, evaluated under mismatch."""
    lam = np.full(J, 108 / J)
    nb, _ = theory_beta(lam, C, DELTA, KAPPA0, 1.0)
    power = np.random.default_rng(777).uniform(0.5, 2.0, size=J)
    cases = [("Nominal model", {}),
             ("Received probe power per relay ~ U[0.5, 2] (unknown)", dict(power=list(power))),
             ("Log-normal per-device probe power, 4 dB spread", dict(shadow_db=4.0)),
             ("Probe SNR -3 dB, estimator assumes 0 dB", dict(rho_db=-3.0, rho_assumed_db=0.0)),
             ("20% thinning with Poisson immigration before access", dict(turnover=0.2)),
             ("Probe leakage 5% from each of 2 neighbours", dict(leak=0.05)),
             ("Prior mean overestimated by 25%", dict(est_lam=list(1.25 * lam))),
             ("Prior mean underestimated by 25%", dict(est_lam=list(0.75 * lam)))]
    out = []
    for i, (name, kw) in enumerate(cases):
        kk = dict(C=C, delta=DELTA, kappa0=KAPPA0, schemes=("util", "bayes"))
        kk.update(kw)
        te, _ = evaluate(lam, base_seed + i + 1_000_000, N_TEST, [0.0, nb], **kk)
        skip, fro, frb = te[("bayes", 0.0)], te[("util", nb)], te[("bayes", nb)]
        d, db = fro - skip, frb - skip
        out.append(dict(case=name, skip=float(skip.mean()), frozen=float(fro.mean()), frozen_gain=float(d.mean()),
                        frozen_ci=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), beta=float(nb),
                        frozen_bayes_gain=float(db.mean()),
                        frozen_bayes_ci=float(1.96 * db.std(ddof=1) / np.sqrt(len(db))),
                        oracle=float(te[("oracle", 0.0)].mean()), oracle_util=float(te[("oracle_util", 0.0)].mean())))
    return nb, out


def main(outdir, only=None, nproc=2):
    """only=None runs everything; only='hetero_robust' recomputes the heterogeneous-load cases and the
    robustness study and merges them into an existing results.json."""
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    cases = case_list()
    if only == "hetero_robust":
        path = os.path.join(outdir, "results.json")
        res = json.load(open(path))
        het = [c for c in cases if c["sweep"] == "hetero"]
        with Pool(nproc) as pool:
            new = pool.map(run_case, het, chunksize=1)
        res["cases"] = [c for c in res["cases"] if c["sweep"] != "hetero"] + new
        nb20, rob20 = robustness(20, 10_600)
        nb54, rob54 = robustness(54, 10_650)
        res["robust_nominal_beta"] = {"20": nb20, "54": nb54}
        res["robustness"] = {"20": rob20, "54": rob54}
        json.dump(res, open(path, "w"), indent=1)
        print("merged in", round(time.time() - t0), "s", flush=True)
        return
    # largest cases first for load balance
    order = sorted(range(len(cases)), key=lambda i: -len(cases[i]["lam"]) * len(cases[i]["schemes"]))
    completed = {}
    checkpoint = os.path.join(outdir, "completed_cases.json")
    if os.path.exists(checkpoint):
        saved = json.load(open(checkpoint))
        require_checkpoint(saved, __file__)
        completed = {(rec["sid"], rec["cid"]): rec for rec in saved["cases"]}
    pending = [cases[i] for i in order if (cases[i]["sid"], cases[i]["cid"]) not in completed]
    with Pool(nproc) as pool:
        for rec in pool.imap_unordered(run_case, pending, chunksize=1):
            completed[(rec["sid"], rec["cid"])] = rec
            with open(checkpoint, "w") as fh:
                json.dump(dict(version=10, algorithm_version=8, provenance=provenance(__file__), cases=list(completed.values())), fh)
    recs = [completed[(case["sid"], case["cid"])] for case in cases]
    res = dict(params=dict(C=C, delta=DELTA, kappa0=KAPPA0, beta_grid=BETA_GRID, n_train=N_TRAIN, n_test=N_TEST),
               cases=recs, version=10, algorithm_version=8, provenance=provenance(__file__),
               design="integer separable surrogate with free-sample completion; expected-success per-frame allocation")
    nb20, rob20 = robustness(20, 10_600)
    nb54, rob54 = robustness(54, 10_650)
    res["robust_nominal_beta"] = {"20": nb20, "54": nb54}
    res["robustness"] = {"20": rob20, "54": rob54}
    ev = []
    for J in [3, 20, 54]:
        lam = [108 / J] * J
        b_cf, _ = theory_beta(np.array(lam), C, DELTA, KAPPA0, 1.0)
        for b in sorted({0.0, b_cf}):
            e, f = event_level(lam, 10_900 + J + int(1000 * b), 5000, b, C, DELTA, KAPPA0)
            d = e - f
            ev.append(dict(J=J, Lam=108, beta=b, event=float(e.mean()), formula=float(f.mean()), diff=float(d.mean()),
                           diff_ci=float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))))
    res["event_level"] = ev
    res["wall_seconds"] = time.time() - t0
    with open(os.path.join(outdir, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("done in", round(res["wall_seconds"]), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".", sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "all" else None,
         int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("ISAC_NPROC", "2")))
