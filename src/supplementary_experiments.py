"""Bounded new Version 7 experiments: refined integer scans, SNR heterogeneity, and uncertainty.

Usage: python supplementary_experiments.py RESULTS_JSON OUTDIR [--quick]
The refined scans search every common sample count from 0 to 60, not the entire feasible frame.
"""
import argparse
import json
import os
from multiprocessing import Pool
from reproducibility import provenance

import numpy as np
from scipy.stats import t, nbinom, gamma

from isac_ra_sim import evaluate, theory_beta, opt_plan, traffic, posterior_mean, lr_alloc, h_exact, budget, support_size, util_alloc

C, DELTA, KAPPA = 210, 0.05, 21000


def paired(first, second):
    difference = second - first
    return dict(gain=float(difference.mean()),
                ci95=float(1.96 * difference.std(ddof=1) / np.sqrt(len(difference))))


def refined_scan(task):
    J, total, index, grid_beta, quick = task
    lam = np.full(J, total / J)
    design_beta, _ = theory_beta(lam, C, DELTA, KAPPA, 1)
    n_train, n_test = (100, 200) if quick else (5000, 20000)
    maximum_count = 6 if quick else 60
    candidates = [count * J / KAPPA for count in range(maximum_count + 1)]
    seed = 3_000_000 + index
    training, _ = evaluate(lam, seed, n_train, candidates, schemes=("util",))
    best = max(candidates, key=lambda beta: training[("util", beta)].mean())
    test, _ = evaluate(lam, seed + 1_000_000, n_test, [0, best, design_beta, grid_beta], schemes=("util", "bayes"))
    proposed = test[("util", design_beta)]
    refined = test[("util", best)]
    return dict(kind="refined", J=J, Lam=total, n_train=n_train, n_test=n_test,
                K_max=maximum_count, K_selected=int(round(best * KAPPA / J)),
                boundary_selected=bool(best == candidates[-1]), beta_cf=design_beta,
                beta_refined=best, beta_original_grid=grid_beta,
                throughput_cf=float(proposed.mean()), throughput_refined=float(refined.mean()),
                throughput_original_grid=float(test[("util", grid_beta)].mean()),
                refined_minus_cf=paired(proposed, refined),
                original_grid_minus_cf=paired(proposed, test[("util", grid_beta)]),
                train_seed=seed, test_seed=seed + 1_000_000)


def heterogeneous_snr(task):
    low, high, index, quick = task
    J, total = 50, 108
    n_test = 200 if quick else 20000
    lam = np.full(J, total / J)
    snr = np.array([low] * (J // 2) + [high] * (J // 2), float)
    rho = 10 ** (snr / 10)
    common, _ = theory_beta(lam, C, DELTA, KAPPA, rho)
    plan = opt_plan(lam, C, DELTA, KAPPA, rho)
    seed = 4_200_000 + index
    test, _ = evaluate(lam, seed, n_test, [0, common], rho_db=snr, plans={"opt": plan["K"]}, schemes=("util", "bayes"))
    baseline, equal, general = test[("bayes", 0)], test[("util", common)], test[("plan_opt", plan["beta"])]
    return dict(kind="heterosnr", low_db=low, high_db=high, J=J, Lam=total, n_test=n_test,
                beta_common=common, beta_general=plan["beta"], K_general=plan["K"].tolist(),
                throughput_no_sensing=float(baseline.mean()), throughput_common=float(equal.mean()),
                throughput_general=float(general.mean()), general_minus_common=paired(equal, general),
                general_minus_no_sensing=paired(baseline, general), test_seed=seed)


def uncertainty_environments(task):
    J, family, index, quick = task
    lam = np.full(J, 108 / J)
    nominal, _ = theory_beta(lam, C, DELTA, KAPPA, 1)
    environments, frames = (2, 100) if quick else (16, 2000)
    gains, betas, details = [], [], []
    for environment in range(environments):
        rng = np.random.default_rng(6_100 + index * 100 + environment)
        parameters = {}
        if family == "unknown_power":
            parameters["power"] = rng.uniform(0.5, 2, J)
            beta = nominal
        else:
            parameters["est_lam"] = lam * rng.uniform(0.5, 1.5, J)
            beta, _ = theory_beta(parameters["est_lam"], C, DELTA, KAPPA, 1)
        seed = 5_000_000 + index * 100 + environment
        test, _ = evaluate(lam, seed, frames, [0, beta], schemes=("util", "bayes"), **parameters)
        gain = paired(test[("bayes", 0)], test[("util", beta)])
        gains.append(gain["gain"])
        betas.append(beta)
        details.append(dict(environment=environment, seed=seed, beta=beta,
                            parameters={name: list(values) for name, values in parameters.items()}, **gain))
    return dict(kind="environments", J=J, family=family, environments=environments, frames_per_environment=frames,
                gain_mean=float(np.mean(gains)),
                environment_ci95=float(t.ppf(.975, environments - 1) * np.std(gains, ddof=1) / np.sqrt(environments)),
                negative_gain_environments=int(np.sum(np.asarray(gains) < 0)),
                sensing_environments=int(np.sum(np.asarray(betas) > 0)),
                beta_min=float(min(betas)), beta_max=float(max(betas)), details=details)


def posterior_support_check(task):
    J, index, quick = task
    lam, nu = np.full(J, 108 / J), 1.0
    frames = 200 if quick else 20000
    beta, _ = theory_beta(lam, C, DELTA, KAPPA, 1, "nb", nu)
    K = int(round(beta * KAPPA / J))
    seed = 6_200_000 + index
    rng = np.random.default_rng(seed)
    counts = traffic(rng, lam, frames, "nb", nu)
    energy = gamma.ppf(rng.random(counts.shape), K, scale=(1 + counts) / K)
    standard_L = support_size(lam, "nb", nu)
    expanded_L = 2 * standard_L
    standard = posterior_mean(energy, K, 1, lam, "nb", nu)
    expanded = posterior_mean(energy, K, 1, lam, "nb", nu, support_sd=0,
                              support_extra=expanded_L - float(np.max(lam)))
    slots = budget(beta, C, DELTA, KAPPA)
    first = h_exact(counts, lr_alloc(standard, slots)).sum(1)
    second = h_exact(counts, lr_alloc(expanded, slots)).sum(1)
    first_util = h_exact(counts, util_alloc(energy, K, 1, lam, "nb", nu, slots,
                                          support_max=standard_L)).sum(1)
    second_util = h_exact(counts, util_alloc(energy, K, 1, lam, "nb", nu, slots,
                                           support_max=expanded_L)).sum(1)
    deviation = np.abs(standard - expanded)
    supports = [standard_L, expanded_L]
    tails = [float(np.max(nbinom.sf(support, nu, nu / (nu + lam)))) for support in supports]
    return dict(kind="support", J=J, nu=nu, frames=frames, beta=beta, K=K, supports=supports,
                maximum_prior_tail=tails, maximum_posterior_mean_change=float(deviation.max()),
                mean_posterior_mean_change=float(deviation.mean()), expanded_minus_standard=paired(first, second),
                utility_expanded_minus_standard=paired(first_util, second_util),
                test_seed=seed)


def run_task(task):
    name, arguments = task
    result = {"refined": refined_scan, "heterosnr": heterogeneous_snr,
              "environments": uncertainty_environments, "support": posterior_support_check}[name](arguments)
    print(f"completed supplementary {name} J={result['J']}", flush=True)
    return result


def write_tables(results, destination):
    lines = [r"% Generated Version 8 supplementary results."]
    add = lines.append
    add(r"\begin{table}[t]\centering\footnotesize")
    add(r"\caption{Refined common-band search over every integer sample count $0\le K\le60$, selected on 5000 training frames and evaluated on 20\,000 independent test frames. This is a bounded refinement, not a global-optimum certificate. $\Delta$ is refined minus integer-surrogate throughput, with paired 95\% intervals.}\label{tab:refined}")
    add(r"\begin{tabular}{@{}rrrrrr@{}}\toprule $\Lambda$ & $J$ & $K_{\rm ref}$ & $F_{\rm CF}$ & $F_{\rm ref}$ & $\Delta$\\\midrule")
    for row in sorted((r for r in results if r["kind"] == "refined"), key=lambda r: (r["Lam"], r["J"])):
        d = row["refined_minus_cf"]
        add(f"{row['Lam']} & {row['J']} & {row['K_selected']} & {row['throughput_cf']:.2f} & {row['throughput_refined']:.2f} & ${d['gain']:+.3f}\\pm{d['ci95']:.3f}$\\\\")
    add(r"\bottomrule\end{tabular}\end{table}")
    add(r"\begin{table}[t]\centering\footnotesize")
    add(r"\caption{Posterior support convergence for the heaviest tested negative-binomial tails ($\nu=1$, total mean load 108). Doubling the support rule from $\lambda+10\sigma+15$ to $\lambda+20\sigma+30$ is checked on 20\,000 new frames. Reported prior tails are not conditional-posterior tail guarantees.}\label{tab:support}")
    add(r"\begin{tabular}{@{}rrrr@{}}\toprule $J$ & Supports & Prior tail(default) & Change ($10^{-5}$)\\\midrule")
    for row in sorted((r for r in results if r["kind"] == "support"), key=lambda r: r["J"]):
        d = row["expanded_minus_standard"]
        add(f"{row['J']} & {row['supports'][0]}, {row['supports'][1]} & {row['maximum_prior_tail'][0]:.2g} & ${d['gain'] * 1e5:+.2f}\\pm{d['ci95'] * 1e5:.2f}$\\\\")
    add(r"\bottomrule\end{tabular}\end{table}")
    add(r"\begin{table}[t]\centering\footnotesize")
    add(r"\caption{Known heterogeneous probe SNR: 50 equally loaded clusters, total mean load 108, with half the relays at each listed SNR. The common and general integer designs use the same per-relay SNR knowledge. $\Delta$ is general minus common throughput, from 20\,000 paired test frames.}\label{tab:heterosnr}")
    add(r"\begin{tabular}{@{}rrrrr@{}}\toprule SNRs(dB) & $\beta_{\rm com}$ & $\beta_{\rm gen}$ & $F_{\rm gen}$ & $\Delta$\\\midrule")
    for row in sorted((r for r in results if r["kind"] == "heterosnr"), key=lambda r: -r["low_db"]):
        d = row["general_minus_common"]
        add(f"{row['low_db']:g}, {row['high_db']:g} & {row['beta_common']:.3f} & {row['beta_general']:.3f} & {row['throughput_general']:.2f} & ${d['gain']:+.3f}\\pm{d['ci95']:.3f}$\\\\")
    add(r"\bottomrule\end{tabular}\end{table}")
    add(r"\begin{table}[t]\centering\footnotesize")
    add(r"\caption{Deployment uncertainty over 16 independent environments, each with 2000 test frames. Power factors are independent $\mathcal U[0.5,2]$ with the nominal integer design frozen. Prior factors are independent $\mathcal U[0.5,1.5]$; the probe plan and estimator are recomputed from the erroneous means, and the no-sensing allocation uses those same means. Confidence intervals are Student-$t$ intervals across environment mean gains.}\label{tab:powerprofiles}")
    add(r"\begin{tabular}{@{}rlrr@{}}\toprule $J$ & Uncertainty & Mean gain & Negative environments\\\midrule")
    for row in sorted((r for r in results if r["kind"] == "environments"), key=lambda r: (r["J"], r["family"])):
        label = "Probe power" if row["family"] == "unknown_power" else "Prior and redesign"
        add(f"{row['J']} & {label} & ${row['gain_mean']:+.2f}\\pm{row['environment_ci95']:.2f}$ & {row['negative_gain_environments']}/{row['environments']}\\\\")
    add(r"\bottomrule\end{tabular}\end{table}")
    with open(destination, "w") as output:
        output.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_json")
    parser.add_argument("outdir")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--nproc", type=int, default=int(os.environ.get("ISAC_NPROC", "2")))
    args = parser.parse_args()
    original = json.load(open(args.results_json))
    tasks = []
    for index, (J, total) in enumerate([(27, 108), (54, 108), (108, 108), (108, 216)]):
        case = next(c for c in original["cases"] if c["sweep"] == "clusters" and c["J"] == J and c["Lam"] == total)
        best = max((key for key in case["train"] if key.startswith("util|")), key=lambda key: case["train"][key])
        tasks.append(("refined", (J, total, index, float(best.split("|")[1]), args.quick)))
    for index, (low, high) in enumerate([(0, 0), (-5, 5), (-15, 5)]):
        tasks.append(("heterosnr", (low, high, index, args.quick)))
    for index, (J, family) in enumerate([(20, "unknown_power"), (54, "unknown_power"),
                                       (20, "prior_redesign"), (54, "prior_redesign")]):
        tasks.append(("environments", (J, family, index, args.quick)))
    for index, J in enumerate([3, 20]):
        tasks.append(("support", (J, index, args.quick)))
    os.makedirs(args.outdir, exist_ok=True)
    completed = []
    with Pool(args.nproc) as pool:
        for result in pool.imap_unordered(run_task, tasks):
            completed.append(result)
            with open(os.path.join(args.outdir, "supplementary_v8.json"), "w") as output:
                json.dump(dict(version=10, algorithm_version=8, provenance=provenance(__file__), quick=args.quick,
                               results=sorted(completed, key=lambda r: (r["kind"], r.get("J", 0), r.get("Lam", 0), r.get("family", ""), r.get("low_db", 0)))), output, indent=1)
    write_tables(completed, os.path.join(args.outdir, "supplementary_v8.tex"))


if __name__ == "__main__":
    main()
