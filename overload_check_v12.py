"""Reproduce the two-cluster overload limitation without changing the allocator.

Run from this directory: python overload_check_v12.py
The full integer rectangle is enumerated, without a probability cutoff. A Poisson
Chernoff union bound controls its omitted probability. Exact rational bounds on
the exponential make the stored, upward-rounded tail bound conservative; this
does not certify all floating-point operations in the utility/expectation code.
"""
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import math
import platform
import sys
import time

import numpy as np
import scipy
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import isac_ra_sim as S


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exp_upper_integer(k, degree=512):
    """Exact rational upper bound on exp(k), for integer k, |k| < degree.

    For k>=0, the omitted positive series is bounded by a geometric series:
    sum_{j>N} k^j/j! <= [k^(N+1)/(N+1)!]/[1-k/(N+2)].
    For k<0, exp(k) <= 1/sum_{j=0}^N (-k)^j/j!.
    """
    assert isinstance(k, int) and abs(k) < degree
    r = abs(k)
    term = Fraction(1)
    partial = term
    for j in range(1, degree + 1):
        term *= Fraction(r, j)
        partial += term
    if k < 0:
        return 1 / partial
    first_omitted = term * Fraction(r, degree + 1)
    return partial + first_omitted / (1 - Fraction(r, degree + 2))


def upward_float(value):
    """Smallest locally obtained float known to be >= an exact fraction."""
    f = float(value)
    while Fraction.from_float(f) < value:
        f = math.nextafter(f, math.inf)
    return f


def poisson_chernoff(mu, boundary):
    """Bound P(X<=a) if a<mu, or P(X>=a) if a>mu, for X~Pois(mu).

    The exact expression is exp(a-mu)*(mu/a)^a (with exp(-mu) at a=0).
    Means/boundaries are integers for this reproducible example.
    """
    mu, a = int(mu), int(boundary)
    assert mu > 0 and a >= 0 and a != mu
    if a == 0:
        return exp_upper_integer(-mu)
    return exp_upper_integer(a - mu) * Fraction(mu, a) ** a


def independent_h(m, n):
    """Independent log-domain evaluation of the exact singleton law."""
    m, n = np.broadcast_arrays(np.asarray(m), np.asarray(n))
    out = np.zeros(m.shape, dtype=float)
    one = (m == 1) & (n >= 1)
    out[one] = 1.0
    ok = (m > 1) & (n > 1)
    out[ok] = np.exp(np.log(m[ok]) + (m[ok] - 1) * np.log1p(-1.0 / n[ok]))
    return out


def main():
    start = time.perf_counter()
    means = np.array([136, 153], dtype=int)
    Q = 210
    engine_hash = sha(ROOT / "src/isac_ra_sim.py")
    # Explicit integer endpoints, originally chosen from 1e-16 marginal quantiles.
    # The actual guarantee below depends on these endpoints and the Chernoff
    # bound, not on SciPy quantile or survival-function accuracy.
    ranges = [(52, 242), (63, 264)]
    vectors = [np.arange(lo, hi + 1) for lo, hi in ranges]
    a, b = np.meshgrid(*vectors, indexing="ij")
    M = np.column_stack([a.ravel(), b.ravel()])
    w = np.outer(poisson.pmf(vectors[0], means[0]),
                 poisson.pmf(vectors[1], means[1])).ravel()
    exact_tail_terms = []
    tail_records = []
    for mu, (lo, hi) in zip(means, ranges):
        for side, boundary in [("lower", lo - 1), ("upper", hi + 1)]:
            bound = poisson_chernoff(mu, boundary)
            exact_tail_terms.append(bound)
            tail_records.append(dict(mean=int(mu), side=side,
                                     inclusive_tail_boundary=boundary,
                                     bound_upward_float=upward_float(bound)))
    exact_union = sum(exact_tail_terms, Fraction(0))
    omitted_bound = upward_float(exact_union)
    utility_tail_bound = upward_float(Q * exact_union)
    static = S.lr_alloc(means[None, :], Q)[0]
    N = S.oracle_util_alloc(M, Q, static_allocation=static)
    assert np.all(N >= 0) and np.all(N.sum(axis=1) == Q)
    pi_value = independent_h(M, N).sum(axis=1)
    static_value = independent_h(M, static).sum(axis=1)
    numerical_agreement = float(np.max(np.abs(pi_value - S.h_exact(M, N).sum(axis=1))))
    assert numerical_agreement < 1e-10
    assert np.min(pi_value - static_value) >= -1e-10
    # A lookup grid allows exhaustive n=0,...,Q for every retained joint state.
    n = np.arange(Q + 1)
    H1 = independent_h(vectors[0][:, None], n[None, :])
    H2 = independent_h(vectors[1][:, None], n[None, :])
    exact_values = np.empty(len(M))
    exact_n1 = np.empty(len(M), dtype=int)
    for i in range(len(vectors[0])):
        values = H1[i][None, :] + H2[:, ::-1]
        left = i * len(vectors[1])
        right = left + len(vectors[1])
        exact_n1[left:right] = np.argmax(values, axis=1)
        exact_values[left:right] = np.max(values, axis=1)
    shortfall = exact_values - pi_value
    assert shortfall.min() >= -1e-10
    optimal_corner = (exact_n1 == 0) | (exact_n1 == Q)
    heuristic_corner = (N[:, 0] == 0) | (N[:, 0] == Q)
    prior1 = np.zeros(Q + 1)
    prior2 = np.zeros(Q + 1)
    prior1[1:] = means[0] * np.exp(-means[0] / n[1:])
    prior2[1:] = means[1] * np.exp(-means[1] / n[1:])
    static_values = prior1 + prior2[::-1]
    static_best_n = int(np.argmax(static_values))
    weighted = lambda x: float(np.dot(w, x))
    baseline_analytic = float(sum(mu * math.exp(-mu / nj)
                                  for mu, nj in zip(means, static) if nj > 0))
    result = dict(
        revision=12,
        method="complete rectangle; exact integer split search; unchanged safeguarded known-count rule",
        means=means.tolist(), Q=Q, count_ranges=ranges,
        joint_states=len(M), static_allocation=static.tolist(),
        retained_mass_float=float(w.sum()),
        floating_normalization_deficit=float(1 - w.sum()),
        normalization_note="The floating deficit includes PMF summation roundoff and is NOT the omitted-prior bound.",
        omitted_prior_chernoff_union_upper=omitted_bound,
        tail_terms=tail_records,
        tail_bound_method="exp(a-mu)*(mu/a)^a, using exact Fraction exponential bounds of degree 512 and upward-rounded floats",
        expectation_omission_upper=utility_tail_bound,
        numerical_note="The omission bound is rigorous for the prior rectangle; general utility/PMF roundoff is not interval-enclosed.",
        V_p_analytic=baseline_analytic,
        V_p_retained=weighted(static_value),
        F_PI_retained=weighted(pi_value), F_PI_star_retained=weighted(exact_values),
        Gamma_retained_paired=weighted(pi_value - static_value),
        Gamma_star_retained_paired=weighted(exact_values - static_value),
        mean_heuristic_shortfall_retained=weighted(shortfall),
        prob_optimum_all_to_one_retained=weighted(optimal_corner),
        prob_heuristic_all_to_one_retained=weighted(heuristic_corner),
        fraction_shortfall_on_optimum_corner_frames=weighted(shortfall * optimal_corner) / weighted(shortfall),
        optimized_static_allocation=[static_best_n, Q - static_best_n],
        optimized_static_throughput=float(static_values[static_best_n]),
        independent_utility_max_difference=numerical_agreement,
        provenance=dict(script_sha256=sha(__file__), simulator_sha256=engine_hash,
                        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                        elapsed_seconds=time.perf_counter() - start),
    )
    assert sha(ROOT / "src/isac_ra_sim.py") == engine_hash
    out = ROOT / "results/overload_v12.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
