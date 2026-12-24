"""Case-by-case analysis of the 98 configurations, used by summarize_cases.py.

Reads the stored grid and design records only; runs no simulation.
The finite static program is evaluated independently at Q0 and attained Qbeta.
"""
from fractions import Fraction
from pathlib import Path
import math
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import isac_ra_sim as S
from run_experiments import case_list

def independent_static_optimum(lam, q, model, shape):
    """Analytic utility, exhaustive max-plus DP; no Monte Carlo or allocator call.

    Uses allocation-first vector updates, independent of the production DP's
    budget-first recurrence/backtracking. Optimality is finite combinatorial;
    analytic utilities and sums are evaluated in ordinary float64, not intervals.
    """
    ns = np.arange(q + 1, dtype=float)
    positive = np.maximum(ns, 1)
    dp = np.full(q + 1, -np.inf)
    dp[0] = 0
    for mean in lam:
        u = mean * (np.exp(-mean / positive) if model == "poisson"
                    else (1 + mean / (shape * positive)) ** (-shape - 1))
        u[0] = 0
        nxt = np.full(q + 1, -np.inf)
        for n in range(q + 1):
            np.maximum(nxt[n:], dp[:q + 1-n] + u[n], out=nxt[n:])
        dp = nxt
    return float(dp[q])

def analyze_cases(grid, main):
    gmap={(c['sid'],c['cid']):c for c in grid['cases']}
    mmap={(c['sid'],c['cid']):c for c in main['cases']}
    expected={(c['sid'],c['cid']) for c in case_list()}
    assert len(gmap)==len(mmap)==98 and set(gmap)==set(mmap)==expected
    assert grid['params']['n_train']==10000 and grid['params']['n_test']==20000
    assert main['params']['n_test']==20000 and main['params']['design_frames']==10000
    assert all(v['equal'] for c in main['cases'] for v in c['repro'].values() if 'equal' in v)
    rows = []
    budget_checks = 0
    training_seeds = {10000 + 100*sid + cid for sid,cid in gmap}
    test_seeds = {c["test_seed"] for c in main["cases"]}
    design_seeds = {c["design_seed"] for c in main["cases"]}
    assert len(training_seeds) == len(test_seeds) == len(design_seeds) == 98
    assert not (training_seeds & test_seeds or training_seeds & design_seeds or test_seeds & design_seeds)
    for k, c in mmap.items():
        g = gmap[k]
        d = c["design"]
        assert c["test_seed"] == 1010000 + 100*k[0] + k[1]
        assert c["design_seed"] == 7000000 + 100*k[0] + k[1]
        for plan in (d, c.get("design_rel")):
            if plan is None:
                continue
            total = sum(plan["K"])
            assert total == plan["S"] and all(isinstance(v, int) and v >= 0 for v in plan["K"])
            assert bool(total) == plan["sense"] == (plan["G_best_window"] > 0)
            phase = Fraction(210)*(1-Fraction(str(c["delta"]))-Fraction(total)/Fraction(str(c["kappa0"])))
            independently_computed_q = 210 if total == 0 else phase.numerator // phase.denominator
            assert plan["Q_sim"] == independently_computed_q
            budget_checks += 1
        actual = c["gain_v9"]["gain"]
        test_hw = c["gain_v9"]["ci95"]
        pred = d["G_pred_at_sim"] if c["sense_v9"] else 0.0
        static = c["static_exact"]["integer_prior"]
        n = static["N"]
        assert len(n) == c["J"] and sum(n) == 210 and all(isinstance(v, int) and v >= 0 for v in n)
        if c["model"] == "poisson":
            independent_static = sum(lam * math.exp(-lam / nj) for lam, nj in zip(c["lam"], n) if nj)
        else:
            r = c["r_nb"]
            independent_static = sum(lam * (1 + lam / (r * nj)) ** (-r - 1) for lam, nj in zip(c["lam"], n) if nj)
        assert math.isclose(independent_static, static["throughput"], rel_tol=1e-12, abs_tol=1e-12)
        exact_q0 = independent_static_optimum(c["lam"], 210, c["model"], c["r_nb"])
        assert math.isclose(exact_q0, static["throughput"], rel_tol=1e-12, abs_tol=1e-12)
        exact_qbeta = exact_q0 if d["Q_sim"] == 210 else independent_static_optimum(c["lam"], d["Q_sim"], c["model"], c["r_nb"])
        prop_q0 = S.vp_exact(c["lam"], 210, c["model"], c["r_nb"])
        prop_qbeta = S.vp_exact(c["lam"], d["Q_sim"], c["model"], c["r_nb"])
        throughput = c["test"][f"util|{c['beta_v9']}"]
        throughput_hw = 1.96*c["test_sd"][f"util|{c['beta_v9']}"]/math.sqrt(20000)
        chosen = max((float(key.split("|")[1]) for key in g["train"] if key.startswith("util|")),
                     key=lambda b: g["train"][f"util|{b}"])
        grid_gain = g["test"][f"util|{chosen}"] - g["test"]["util|0.0"]
        grid_hw = 1.96 * g["diff_sd"][f"util|{chosen}"] / math.sqrt(20000)
        grid_senses = chosen > 0 and grid_gain > grid_hw
        pred_hw = 0.0
        if c["sense_v9"]:
            assert d["Q"] == d["Q_sim"], "Need recalibration-scale audit at actual budget"
            w = next(w for w in d["window"] if w["Q"] == d["Q"])
            r_cost = S.vp_exact(c["lam"], 210, c["model"], c["r_nb"]) - S.vp_exact(c["lam"], d["Q"], c["model"], c["r_nb"])
            pred_hw = float(1.96 * w["Gamma_mc_se"] * (d["G_pred"] + r_cost) / w["Gamma_mc"])
        exact = c["proposed_comparisons"]["integer_prior"]
        rows.append(dict(sid=k[0], cid=k[1], sweep=c["sweep"], J=c["J"], Lam=c["Lam"],
            rho_db=c["rho_db"], delta=c["delta"], kappa0=c["kappa0"], model=c["model"],
            r_nb=c["r_nb"], sense=c["sense_v9"], beta=c["beta_v9"], K=d["K"][0], Q=d["Q_sim"],
            gain_vs_proportional=actual, gain_vs_proportional_hw=test_hw,
            gain_vs_exact_static=exact["gain"], gain_vs_exact_static_hw=exact["ci95"],
            exact_static_analytic=independent_static,
            throughput_mean=throughput, throughput_hw=throughput_hw,
            exact_static_q0_analytic=exact_q0, exact_static_qbeta_analytic=exact_qbeta,
            proportional_q0_analytic=prop_q0, proportional_qbeta_analytic=prop_qbeta,
            static_policy_offset_q0=exact_q0-prop_q0,
            static_policy_offset_qbeta=exact_qbeta-prop_qbeta,
            same_budget_gain_vs_proportional_analytic=throughput-prop_qbeta,
            same_budget_gain_vs_exact_static_analytic=throughput-exact_qbeta,
            net_gain_vs_exact_static_analytic=throughput-exact_q0,
            predicted_gain=pred, signed_error_prediction_minus_test=pred-actual,
            best_window_score=d["G_best_window"],
            prediction_calibration_mc_hw=pred_hw,
            quadrature_mc_scale=math.hypot(pred_hw, test_hw),
            grid_selected_beta=chosen, grid_gain_vs_proportional=grid_gain,
            grid_gain_vs_proportional_hw=grid_hw,
            grid_gain_vs_exact_static=g["test"][f"util|{chosen}"]-g["test"]["integer_prior|0.0"],
            grid_sign_decision=grid_senses, decision_agrees=c["sense_v9"] == grid_senses,
            grid_minus_design=g["test"][f"util|{chosen}"] - c["test"][f"util|{c['beta_v9']}"]))
    return rows, budget_checks
