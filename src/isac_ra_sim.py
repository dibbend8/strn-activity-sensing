"""
Simulation code for:
"Probe Budgeting for Sensing-Aided Random Access in Satellite-Terrestrial Relay Networks" (Version 10)

Model (all quantities per frame):
  * The frame is a time-frequency grid of C = B zeta L / b_p resource units (RUs), one packet per RU.
  * Probe budget: the probe phase occupies the whole band for beta*L. Relay j receives the probe area x_j
    (fraction of the full-band frame), sum_j x_j = beta, and collects K_j = kappa0 x_j independent
    samples, kappa0 = B L = C b_p / zeta. Equal split: x_j = beta / J.
  * Data budget Q = floor(C(1-beta-delta)) with sensing, Q = floor(C) without (semi-static, no control).
  * Active devices M_j: Poisson(lam_j) or negative binomial (mean lam_j, var lam_j + lam_j^2/r).
  * Probe energy A_j | m ~ Gamma(K_j, scale=(1+rho*s)/K_j), s = received probe power sum (= m nominally).
  * Posterior P(M_j = m | A_j) under the traffic prior and the gamma likelihood.
  * Allocation (proposed): expected-success allocation. Each cluster's posterior expected successes
    U_j(n) = E[h(M_j, n) | A_j] are replaced by their least concave majorant, the Q RUs go to the Q largest
    majorant increments (ties may leave several clusters inside majorant segments), and improving transfers of up to
    8 RUs between two clusters, evaluated on the exact U_j, refine the result. Ablations: largest-remainder split proportional to
    the posterior mean ('bayes') or to the clipped unbiased estimate ('raw').
  * Access: each active device picks one of N_j RUs uniformly; an RU succeeds iff chosen by exactly one device.
    Conditional mean successes h(m,n) = m(1-1/n)^(m-1) (n>=1), 0 if n=0.

Experiments: run_experiments.py, supplementary_experiments.py. Figures and tables: make_figures.py.
"""
import numpy as np
from scipy.special import gammaln, xlogy, betainc
from scipy.stats import poisson, nbinom
from fractions import Fraction
import heapq

try:  # optional acceleration of the concave-majorant routine
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

# ----------------------------------------------------------------------------- parameters
BASE = dict(C=210, delta=0.05, kappa0=21000.0, rho_db=0.0)
BETA_GRID = [0.0, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1,
             0.15, 0.2, 0.3, 0.5]
N_TRAIN, N_TEST = 10000, 20000


# ----------------------------------------------------------------------------- primitives
def h_exact(m, n):
    """Expected number of singleton RUs when m devices pick uniformly among n RUs."""
    m = np.asarray(m, float)
    n = np.asarray(n, float)
    out = np.zeros(np.broadcast(m, n).shape)
    ok = (m > 0) & (n > 0)
    base = np.where(n > 0, 1.0 - 1.0 / np.where(n > 0, n, 1.0), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = m * np.power(base, m - 1.0)
    out[ok] = val[ok]
    return out


def h_access(m, n, p):
    """Expected singleton RUs when each of m devices transmits w.p. p in one of n uniform RUs."""
    m = np.asarray(m, float)
    n = np.asarray(n, float)
    p = np.asarray(p, float)
    out = np.zeros(np.broadcast(m, n, p).shape)
    ok = (m > 0) & (n > 0) & (p > 0)
    base = np.where(n > 0, 1.0 - p / np.where(n > 0, n, 1.0), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = m * p * np.power(np.maximum(base, 0.0), m - 1.0)
    out[ok] = val[ok]
    return out


def access_prob(est, N):
    """Load-normalising access probability p = min(1, N / M_hat) (p = 1 when M_hat = 0)."""
    est = np.asarray(est, float)
    return np.where(est > 0, np.minimum(1.0, N / np.where(est > 0, est, 1.0)), 1.0)


def lr_quota(w, Q):
    """Real-valued quotas Q * w / sum(w) (equal quotas if all weights are zero), row-wise."""
    F, J = w.shape
    s = w.sum(1, keepdims=True)
    share = np.where(s > 0, w / np.where(s > 0, s, 1.0), 1.0 / J)
    return Q * share


def lr_alloc(w, Q):
    """Largest-remainder allocation of the integer budget Q proportional to each row of w (F x J)."""
    F, J = w.shape
    if Q <= 0:
        return np.zeros((F, J), int)
    x = lr_quota(w, Q)
    b = np.floor(x)
    r = (Q - b.sum(1)).round().astype(int)
    order = np.argsort(-(x - b), axis=1, kind="stable")
    rank = np.empty_like(order)
    rank[np.arange(F)[:, None], order] = np.arange(J)[None, :]
    return (b + (rank < r[:, None])).astype(int)


def priority_alloc(est, Q):
    """Demand-limited priority allocator (Zhao et al. style): serve clusters in index order,
    give each its estimated demand while budget remains, leave the residual unused."""
    F, J = est.shape
    N = np.zeros((F, J), int)
    resid = np.full(F, float(max(Q, 0)))
    for j in range(J):
        a = np.minimum(np.maximum(est[:, j], 0.0), resid)
        N[:, j] = np.floor(a).astype(int)
        resid = resid - N[:, j]
    return N


def traffic(rng, lam, F, model="poisson", r_nb=5.0):
    lam = np.asarray(lam, float)
    if model == "poisson":
        return rng.poisson(lam, size=(F, len(lam))).astype(float)
    p = r_nb / (r_nb + lam)
    return rng.negative_binomial(r_nb, p, size=(F, len(lam))).astype(float)


def prior_logpmf(grid, lam, model="poisson", r_nb=5.0):
    """log P(M=m) on grid (L+1,) for each cluster -> (J, L+1)."""
    g = grid[None, :].astype(float)
    lam = np.asarray(lam, float)[:, None]
    if model == "poisson":
        return xlogy(g, lam) - lam - gammaln(g + 1)
    p = r_nb / (r_nb + lam)
    combinatorial = gammaln(g + r_nb) - gammaln(r_nb) - gammaln(g + 1)
    ordinary = combinatorial + r_nb * np.log(p) + xlogy(g, 1 - p)
    # When success probability is near one, forming 1-p loses the rare-count
    # probabilities that can become important after conditioning on a report.
    stable = (combinatorial - r_nb * np.log1p(lam / r_nb)
              + xlogy(g, lam) - g * np.log(r_nb + lam))
    return np.where(p > 0.5, stable, ordinary)


def posterior_mean(A, K, rho, lam, model="poisson", r_nb=5.0, chunk=2000, support_sd=10, support_extra=15):
    """E[M_j | A_j] under the gamma probe-energy likelihood and the traffic prior.
    K is a scalar or a per-cluster array of sample counts; K_j = 0 returns the prior mean."""
    F, J = A.shape
    lam = np.asarray(lam, float)
    Kv = np.broadcast_to(np.asarray(K, float), (J,))
    L = support_size(lam, model, r_nb, support_sd, support_extra)
    grid = np.arange(L + 1)
    lp = prior_logpmf(grid, lam, model, r_nb)  # J x (L+1)
    rhov = np.broadcast_to(np.asarray(rho, float), (J,))
    s = 1.0 + rhov[:, None] * grid[None, :]
    out = np.empty((F, J))
    for a in range(0, F, chunk):
        Ab = A[a:a + chunk]  # f x J
        ll = -Kv[None, :, None] * (Ab[:, :, None] / s[None, :, :] + np.log(s)[None, :, :])
        ll = ll + lp[None, :, :]
        ll -= ll.max(2, keepdims=True)
        w = np.exp(ll)
        out[a:a + chunk] = (w * grid[None, None, :]).sum(2) / w.sum(2)
    out[:, Kv == 0] = lam[Kv == 0]
    return out


def h_matrix(L, ncap):
    """h(m, n) for m = 0..L and n = 0..ncap."""
    return h_exact(np.arange(L + 1)[:, None], np.arange(ncap + 1)[None, :])


@njit(cache=True)
def hull_increments(U):
    """Increments of the least concave majorant of each row of U (utilities at n = 0..P-1).
    Returns D with D[g, n] = slope of the majorant on [n, n+1]; rows of D are nonincreasing in n."""
    G, P = U.shape
    out = np.empty((G, P - 1))
    idx = np.empty(P, np.int64)
    for g in range(G):
        top = 0
        for n in range(P):
            while top >= 2:
                i = idx[top - 2]
                k = idx[top - 1]
                if (U[g, k] - U[g, i]) * (n - i) <= (U[g, n] - U[g, i]) * (k - i):
                    top -= 1
                else:
                    break
            idx[top] = n
            top += 1
        for t in range(top - 1):
            i = idx[t]
            k = idx[t + 1]
            slope = (U[g, k] - U[g, i]) / (k - i)
            for n in range(i, k):
                out[g, n] = slope
    return out


def prior_tail(L, lam, model="poisson", r_nb=5.0):
    """Unconditional probability P(M>L), evaluated using the survival function."""
    lam = np.asarray(lam, float)
    if model == "poisson":
        return poisson.sf(L, lam)
    p = r_nb / (r_nb + lam)
    # P(M>L)=I_q(L+1,r), with q=mean/(r+mean) computed directly. This avoids
    # the same cancellation in the survival function for small positive means.
    return np.where(p > 0.5, betainc(L + 1, r_nb, lam / (r_nb + lam)),
                    nbinom.sf(L, r_nb, p))


def prior_logtail_bound(L, lam, model="poisson", r_nb=5.0):
    """Log omitted-prior mass, with a conservative fallback before underflow.

    A prior tail too small to represent can still dominate a conditional
    posterior after an extreme report. Retain its logarithm using the Chernoff
    bound P(M>=k)<=inf_theta E exp(theta(M-k)), k=L+1. Below the mean, 1 is a
    valid fallback. Ordinary representable survival probabilities are unchanged.
    """
    lam = np.asarray(lam, float)
    tail = prior_tail(L, lam, model, r_nb)
    with np.errstate(divide='ignore'):
        out = np.log(tail)
    fallback = (tail < np.finfo(float).tiny) & (lam > 0)
    k = float(L + 1)
    for j in np.flatnonzero(fallback):
        mean = float(lam[j])
        if k <= mean:
            out[j] = 0.0
        elif model == 'poisson':
            out[j] = min(0.0, k * (np.log(mean) - np.log(k)) + k - mean)
        else:
            out[j] = min(0.0, k * (np.log(mean) - np.log(k))
                         + (k + r_nb) * (np.log(k + r_nb) - np.log(mean + r_nb)))
    return out


def support_size(lam, model="poisson", r_nb=5.0, support_sd=10, support_extra=15, tol=1e-12):
    """Common support whose unconditional tail is at most tol for every prior.

    This controls prior truncation, not conditional posterior error for every report.
    The old normal-width support is retained as a lower bound for compatibility.
    """
    lam = np.asarray(lam, float)
    if np.any(lam < 0) or np.any(~np.isfinite(lam)) or not 0 < tol < 1:
        raise ValueError("Finite nonnegative means and 0 < tol < 1 are required")
    if model not in ("poisson", "nb") or (model == "nb" and r_nb <= 0):
        raise ValueError("Use Poisson or negative binomial with positive shape")
    largest = float(np.max(lam, initial=0.0))
    quantile = (poisson.isf(tol, largest) if model == "poisson"
                else nbinom.isf(tol, r_nb, r_nb / (r_nb + largest)))
    sd = np.sqrt(lam + (lam ** 2 / r_nb if model != "poisson" else 0.0))
    L = int(max(quantile, np.ceil(np.max(lam + support_sd * sd + support_extra, initial=0.0))))
    while float(prior_tail(L, [largest], model, r_nb)[0]) > tol:
        L += 1
    return L


def utility_table(K, rho, lam_j, model, r_nb, L, ncap):
    """Majorant increments of U(n) = E[h(M, n) | A] on a log-spaced grid of the normalised energy A,
    for one cluster type (prior mean lam_j, K samples, probe SNR rho).
    Returns (log_a0, step, increments, utilities)."""
    from scipy.stats import gamma as Gd
    grid = np.arange(L + 1)
    lp = prior_logpmf(grid, np.array([lam_j]), model, r_nb)[0]
    H = h_matrix(L, ncap)
    if K == 0:
        w = np.exp(lp - lp.max())
        U = (w / w.sum()) @ H
        return None, None, hull_increments(U[None, :]), U[None, :]
    a_lo = Gd.ppf(1e-12, K, scale=1.0 / K)
    a_hi = Gd.ppf(1 - 1e-12, K, scale=(1.0 + rho * L) / K)
    span = np.log(a_hi / a_lo)
    G = int(np.clip(60.0 * np.sqrt(K) * span, 2000, 20000))
    la = np.linspace(np.log(a_lo), np.log(a_hi), G)
    s = 1.0 + rho * grid
    ll = -K * (np.exp(la)[:, None] / s[None, :] + np.log(s)[None, :]) + lp[None, :]
    ll -= ll.max(1, keepdims=True)
    w = np.exp(ll)
    w /= w.sum(1, keepdims=True)
    U = w @ H
    return la[0], la[1] - la[0], hull_increments(U), U


def top_q_counts(D, Q):
    """D: (f, J, ncap) nonincreasing increments per cluster. Assign the Q largest increments; return counts."""
    f, J, ncap = D.shape
    if Q <= 0:
        return np.zeros((f, J), int)
    flat = D.reshape(f, J * ncap)
    if Q > J * ncap:
        raise ValueError("ncap too small for the data budget")
    if Q == J * ncap:
        return np.full((f, J), ncap, dtype=int)
    # Resolve exact ties by cluster index, without perturbing distinct slopes.
    # Counts therefore describe prefix-compatible choices and are reproducible.
    threshold = -np.partition(-flat, Q - 1, axis=1)[:, Q - 1]
    N = (D > threshold[:, None, None]).sum(2)
    ties = (D == threshold[:, None, None]).sum(2)
    left = Q - N.sum(1)
    for j in range(J):
        take = np.minimum(left, ties[:, j])
        N[:, j] += take
        left -= take
    return N


def refine_transfers(U, N, rounds=4, tmax=8):
    """Improving transfers of t <= tmax RUs between two clusters, evaluated on the exact utilities U
    (f x J x (ncap+1)); each accepted transfer strictly increases the conditional expected successes."""
    f, J, P = U.shape
    if J < 2 or P < 2:
        return N
    rows = np.arange(f)[:, None]
    cols = np.arange(J)[None, :]
    for _ in range(rounds):
        best_val = np.zeros(f)
        best = np.zeros((f, 3), int)  # t, receiver, donor
        for t in range(1, min(tmax, P - 1) + 1):
            up = np.where(N + t <= P - 1, U[rows, cols, np.minimum(N + t, P - 1)] - U[rows, cols, N], -np.inf)
            down = np.where(N - t >= 0, U[rows, cols, N] - U[rows, cols, np.maximum(N - t, 0)], np.inf)
            r = np.argmax(up, 1)
            order = np.argsort(down, axis=1, kind='stable')
            d = np.where(order[:, 0] == r, order[:, 1], order[:, 0])
            val = up[np.arange(f), r] - down[np.arange(f), d]
            better = val > best_val + 1e-12
            best_val = np.where(better, val, best_val)
            best[better] = np.stack([np.full(better.sum(), t), r[better], d[better]], 1)
        move = best_val > 1e-12
        if not move.any():
            break
        idx = np.nonzero(move)[0]
        N[idx, best[idx, 1]] += best[idx, 0]
        N[idx, best[idx, 2]] -= best[idx, 0]
    return N


def posterior_utilities(A, Kv, rho_hat, est_lam, model, r_nb, Q, support_max=None,
                        return_tail=False):
    """Direct posterior E[h(M,n)|A] on every n=0..Q, for a finite count support.

    The posterior is normalized on 0..support_max; there is no energy interpolation
    or per-cluster slot cap. K=0 uses the same truncated prior regardless of A.
    Call in frame chunks when large. return_tail also returns an upper bound on
    the omitted conditional mass; util_alloc adds it to its exact-gap certificate.
    """
    A = np.asarray(A, float)
    F, J = A.shape
    Kv = np.broadcast_to(np.asarray(Kv, int), (J,))
    rho_hat = np.broadcast_to(np.asarray(rho_hat, float), (J,))
    est_lam = np.asarray(est_lam, float)
    L = support_size(est_lam, model, r_nb) if support_max is None else int(support_max)
    m = np.arange(L + 1)
    scale = 1.0 + rho_hat[:, None] * m[None, :]
    lp = prior_logpmf(m, est_lam, model, r_nb)
    # Suppress unused reports before evaluating the likelihood (also permits NaN
    # as the missing-report marker for an unsensed relay).
    observed = np.where(Kv[None, :] > 0, A, 0.0)
    logw = lp[None, :, :] - Kv[None, :, None] * (
        observed[:, :, None] / scale[None, :, :] + np.log(scale)[None, :, :])
    peak = logw.max(axis=2, keepdims=True)
    weights = np.exp(logw - peak)
    total = weights.sum(axis=2, keepdims=True)
    logZ = peak[..., 0] + np.log(total[..., 0])
    weights /= total
    H = h_matrix(L, Q)
    U = (weights.reshape(F * J, L + 1) @ H).reshape(F, J, Q + 1)
    if not return_tail:
        return U
    # For m>L, the likelihood s^-K exp(-KA/s) is maximized over
    # s>=1+rho(L+1) at s=max(A,1+rho(L+1)). Normalization constants cancel.
    s_tail = np.maximum(observed, 1.0 + rho_hat[None, :] * (L + 1))
    logR = prior_logtail_bound(L, est_lam, model, r_nb)[None, :] - Kv[None, :] * (
        observed / s_tail + np.log(s_tail))
    with np.errstate(invalid='ignore', under='ignore'):
        log_tail_bound = logR - np.logaddexp(logZ, logR)
        tail_bound = np.exp(log_tail_bound)
    # A finite logarithmic bound must never disappear on conversion to double.
    # If evidence arithmetic is unusable, 1 is the conservative probability bound.
    smallest_positive = np.nextafter(0.0, 1.0)
    tail_bound = np.where(np.isfinite(log_tail_bound),
                          np.maximum(tail_bound, smallest_positive), tail_bound)
    tail_bound = np.where(np.isnan(tail_bound), 1.0, np.clip(tail_bound, 0.0, 1.0))
    return U, tail_bound


def util_alloc(A, Kv, rho_hat, est_lam, model, r_nb, Q, chunk=1000,
               return_certificate=False, support_max=None):
    """Full-domain majorant allocation with direct finite-support posterior utilities.

    With return_certificate=True, return (allocation, diagnostics). envelope_gap
    is the tie-safe sum in Proposition 1; final_gap_bound subtracts the achieved
    refined utility from the majorant upper bound. These concern the normalized
    finite-support posterior. exact_gap_bound adds a conservative posterior-tail
    correction for the unbounded-count posterior, up to floating-point rounding.
    """
    A = np.asarray(A, float)
    F, J = A.shape
    N = np.zeros((F, J), dtype=int)
    L = support_size(est_lam, model, r_nb) if support_max is None else int(support_max)
    diagnostics = dict(envelope_gap=np.zeros(F), final_gap_bound=np.zeros(F),
                       majorant_value=np.zeros(F), utility_value=np.zeros(F),
                       majorant_allocation=N.copy(), support_max=L,
                       posterior_tail_bound=np.zeros((F, J)), exact_gap_bound=np.zeros(F),
                       safeguard_used=np.zeros(F, dtype=bool), numerical_fallback=np.zeros(F, dtype=bool))
    if Q <= 0 or F == 0:
        return (N, diagnostics) if return_certificate else N
    # Bound temporary utility storage while keeping the matrix product efficient.
    chunk = max(1, min(int(chunk), 2_000_000 // max(1, J * (Q + L + 2))))
    Nstatic = lr_alloc(np.asarray(est_lam, float)[None, :], Q)[0]
    for a in range(0, F, chunk):
        U, tail = posterior_utilities(A[a:a + chunk], Kv, rho_hat, est_lam,
                                      model, r_nb, Q, support_max=L, return_tail=True)
        f = U.shape[0]
        unusable = ~np.isfinite(U).all(axis=(1, 2)) | ~np.isfinite(tail).all(axis=1)
        if unusable.any():
            # Zero tables plus unit tail bounds are conservative placeholders:
            # their exact-utility error is at most Q per cluster. The safeguard
            # necessarily returns the static allocation for these frames.
            U[unusable] = 0.0
            tail[unusable] = 1.0
        D = hull_increments(U.reshape(f * J, Q + 1)).reshape(f, J, Q)
        Nm = top_q_counts(D, Q)
        refined = refine_transfers(U, Nm.copy())
        rows, cols = np.arange(f)[:, None], np.arange(J)[None, :]
        refined_value = U[rows, cols, refined].sum(1)
        static_value = U[rows, cols, Nstatic].sum(1)
        truncation_error = 2 * Q * tail.sum(1)
        # The error margin makes this safeguard valid for the unbounded-count
        # posterior too, up to floating-point rounding of the tail calculation.
        fallback = refined_value - static_value <= truncation_error
        refined[fallback] = Nstatic
        N[a:a + chunk] = refined
        if return_certificate:
            major = np.concatenate([np.zeros((f, J, 1)), np.cumsum(D, axis=2)], axis=2)
            upper = major[rows, cols, Nm].sum(axis=1)
            initial = U[rows, cols, Nm].sum(axis=1)
            achieved = U[rows, cols, refined].sum(axis=1)
            diagnostics['envelope_gap'][a:a + chunk] = np.maximum(upper - initial, 0.0)
            diagnostics['final_gap_bound'][a:a + chunk] = np.maximum(upper - achieved, 0.0)
            diagnostics['majorant_value'][a:a + chunk] = upper
            diagnostics['utility_value'][a:a + chunk] = achieved
            diagnostics['majorant_allocation'][a:a + chunk] = Nm
            diagnostics['posterior_tail_bound'][a:a + chunk] = tail
            diagnostics['exact_gap_bound'][a:a + chunk] = np.maximum(upper - achieved, 0.0) + truncation_error
            diagnostics['safeguard_used'][a:a + chunk] = fallback
            diagnostics['numerical_fallback'][a:a + chunk] = unusable
    return (N, diagnostics) if return_certificate else N


def oracle_util_alloc(M, Q, chunk=1000, static_allocation=None):
    """Full-domain known-count rule, safeguarded against the supplied static split.

    Without a supplied reference, retain the historical unguarded API. Production
    simulations and paired calibration pass the proportional static allocation.
    """
    M = np.asarray(M)
    F, J = M.shape
    N = np.zeros((F, J), dtype=int)
    if Q <= 0 or F == 0:
        return N
    H = h_matrix(int(M.max()), Q)
    D = hull_increments(H)
    chunk = max(1, min(int(chunk), 2_000_000 // max(1, J * (Q + 1))))
    for a in range(0, F, chunk):
        counts = M[a:a + chunk].astype(int)
        chosen = refine_transfers(H[counts], top_q_counts(D[counts], Q))
        if static_allocation is not None:
            ref = np.asarray(static_allocation, int)
            if ref.shape != (J,) or ref.sum() != Q or np.any(ref < 0):
                raise ValueError("Static allocation must be a nonnegative J-vector summing to Q")
            fallback = h_exact(counts, chosen).sum(1) <= h_exact(counts, ref[None, :]).sum(1)
            chosen[fallback] = ref
        N[a:a + chunk] = chosen
    return N


def posterior_optimal_dp(U, Q):
    """Exact maximiser of sum_j U[j, n_j] subject to sum_j n_j = Q (U: J x (Q+1)). Validation only."""
    J = U.shape[0]
    best = np.full(Q + 1, -np.inf)
    best[0] = 0.0
    choice = np.zeros((J, Q + 1), int)
    for j in range(J):
        new = np.full(Q + 1, -np.inf)
        for q in range(Q + 1):
            vals = best[q - np.arange(q + 1)] + U[j, :q + 1]
            n = int(np.argmax(vals))
            new[q], choice[j, q] = vals[n], n
        best = new
    alloc, left = np.zeros(J, int), Q
    for j in range(J - 1, -1, -1):
        alloc[j] = choice[j, left]
        left -= alloc[j]
    return alloc, float(best[Q])


@njit(cache=True)
def _tie_envelope_dp(gaps, lower, upper, remaining):
    """Diagnostic DP over only increments tied at the selection threshold."""
    best = np.full(remaining + 1, -np.inf)
    best[0] = 0.0
    for j in range(len(lower)):
        new = np.full(remaining + 1, -np.inf)
        width = upper[j] - lower[j]
        for used in range(remaining + 1):
            if np.isfinite(best[used]):
                for extra in range(min(width, remaining - used) + 1):
                    new[used + extra] = max(new[used + extra], best[used] + gaps[j, lower[j] + extra])
        best = new
    return best[remaining]


def worst_tie_envelope(U, Q):
    """Largest summed envelope gap over every majorant-optimal allocation.

    This diagnostic resolves the theorem's worst-tie quantity. It is not part of
    the online allocation rule. U is one frame, J by Q+1; exact numerical ties
    use the same equality convention as top_q_counts.
    """
    U = np.asarray(U, float)
    if Q <= 0:
        return 0.0
    D = hull_increments(U)
    threshold = -np.partition(-D.ravel(), Q - 1)[Q - 1]
    lower = (D > threshold).sum(1)
    upper = (D >= threshold).sum(1)
    major = np.concatenate([np.zeros((len(U), 1)), np.cumsum(D, axis=1)], axis=1)
    gaps = np.maximum(major - U, 0.0)
    return float(_tie_envelope_dp(gaps, lower, upper, int(Q - lower.sum())))


def prior_var(lam, model="poisson", r_nb=5.0):
    lam = np.asarray(lam, float)
    return lam if model == "poisson" else lam + lam ** 2 / r_nb


def _parameter_fraction(value):
    """Exact rational represented by a decimal model parameter, without floor epsilons."""
    return value if isinstance(value, Fraction) else Fraction(str(value))


def probe_fraction(beta, kappa0=None):
    """Paid probe fraction, preserving exact integer-sample ratios when known.

    Public decimal grid fractions retain their decimal value. With kappa0, a
    floating value that is exactly the round-trip of an integer sample total is
    interpreted as that exact total/kappa0; no proximity tolerance is used.
    """
    fraction = _parameter_fraction(beta)
    if kappa0 is not None and fraction > 0 and isinstance(beta, (float, np.floating)):
        kap = _parameter_fraction(kappa0)
        total = round(fraction * kap)
        candidate = Fraction(total) / kap
        if total > 0 and float(candidate) == float(beta):
            return candidate
    return fraction


def budget(beta, C, delta, kappa0=None):
    """Exact integer floor for decimal parameters and optional integer-sample context."""
    capacity = _parameter_fraction(C)
    if beta == 0:
        return capacity.numerator // capacity.denominator
    value = capacity * (1 - probe_fraction(beta, kappa0) - _parameter_fraction(delta))
    return value.numerator // value.denominator


def equal_K(beta, J, kappa0):
    """Per-cluster sample count with equal probe split."""
    value = probe_fraction(beta, kappa0) * _parameter_fraction(kappa0) / int(J)
    return value.numerator // value.denominator


# ----------------------------------------------------------------------------- closed-form design rule
def constants(lam, C, kappa0, rho, model="poisson", r_nb=5.0):
    """psi(eta), c, information weights a_j = D_j (1 - lam_j/Lam), halving areas b_j = tau_j^2/(kappa0 v_j)."""
    lam = np.asarray(lam, float)
    if lam.ndim != 1 or not len(lam) or not np.all(np.isfinite(lam)) or np.any(lam <= 0):
        raise ValueError("Remove zero-load clusters before design; all remaining means must be positive")
    if not np.isfinite(C) or C <= 0 or not np.isfinite(kappa0) or kappa0 <= 0:
        raise ValueError("C and kappa0 must be finite and positive")
    rho = np.broadcast_to(np.asarray(rho, float), lam.shape)
    if np.any(~np.isfinite(rho)) or np.any(rho <= 0):
        raise ValueError("Probe SNR must be finite and positive")
    if model not in ("poisson", "nb") or (model == "nb" and (not np.isfinite(r_nb) or r_nb <= 0)):
        raise ValueError("Use Poisson or negative binomial with a positive common shape")
    Lam = lam.sum()
    eta = Lam / C
    psi = 0.5 * eta * (2 - eta) * np.exp(-eta)
    marginal = np.exp(-eta) if model == "poisson" else (1 + 1 / r_nb) * (1 + eta / r_nb) ** (-r_nb - 2)
    c = C * eta ** 2 * marginal
    v = prior_var(lam, model, r_nb)
    D = v / lam
    tau2 = v + (lam + 1.0 / rho) ** 2
    return dict(eta=eta, psi=psi, c=c, a=D * (1 - lam / Lam), b=tau2 / (kappa0 * v), D=D, v=v,
                tau2=tau2, valid_curvature=bool(0 < eta < 2))


def sample_cap(C, delta, kappa0, beta_max=None):
    """Largest integer sample budget satisfying beta < 1-delta and an optional closed cap."""
    if not 0 <= delta < 1:
        raise ValueError("Control fraction must be in [0,1)")
    limit = _parameter_fraction(kappa0) * (1 - _parameter_fraction(delta))
    cap = max(0, -((-limit.numerator) // limit.denominator) - 1)
    if beta_max is not None:
        if beta_max < 0:
            raise ValueError("beta_max must be nonnegative")
        capped = _parameter_fraction(kappa0) * _parameter_fraction(beta_max)
        cap = min(cap, capped.numerator // capped.denominator)
    return cap


def integer_prior_alloc(lam, Q, model="poisson", r_nb=5.0, minimum=0):
    """Exact finite-budget DP for a static allocation, optionally with a one-slot service floor."""
    lam = np.asarray(lam, float)
    if minimum * len(lam) > Q:
        raise ValueError("Minimum service allocation is infeasible")
    previous = np.full(Q + 1, -np.inf)
    previous[0] = 0.0
    parents = np.zeros((len(lam), Q + 1), int)
    ns = np.arange(Q + 1, dtype=float)
    positive = np.maximum(ns, 1)
    for j, mean in enumerate(lam):
        benefits = mean * (np.exp(-mean / positive) if model == "poisson"
                           else (1 + mean / (r_nb * positive)) ** (-r_nb - 1))
        benefits[0] = 0.0
        current = np.full(Q + 1, -np.inf)
        for q in range(minimum, Q + 1):
            scores = previous[q - np.arange(minimum, q + 1)] + benefits[minimum:q + 1]
            n = int(np.argmax(scores)) + minimum
            current[q] = scores[n - minimum]
            parents[j, q] = n
        previous = current
    allocation, left = np.zeros(len(lam), int), Q
    for j in range(len(lam) - 1, -1, -1):
        allocation[j] = parents[j, left]
        left -= allocation[j]
    assert left == 0 and allocation.sum() == Q and np.all(allocation >= minimum)
    return allocation, float(previous[Q])


def vp_exact(lam, Q, model="poisson", r_nb=5.0):
    """Exact semi-static throughput: largest-remainder split of the integer budget Q by the prior means,
    expected successes from Lemma 3 (Poisson: lam e^{-lam/N}; negative binomial: lam (1+lam/(r N))^{-(r+1)})."""
    lam = np.asarray(lam, float)
    if Q <= 0:
        return 0.0
    N = lr_alloc(lam[None, :], int(Q))[0].astype(float)
    ok = N > 0
    Nn = np.where(ok, N, 1.0)
    f = lam * np.exp(-lam / Nn) if model == "poisson" else lam * (1 + lam / (r_nb * Nn)) ** (-(r_nb + 1))
    return float(np.sum(np.where(ok, f, 0.0)))


def overhead_exact(lam, beta, C, delta, model="poisson", r_nb=5.0, kappa0=None):
    """R(beta) = V_p(Q_0) - V_p(Q_beta), exact for the integer budgets and allocations (Proposition 3)."""
    return vp_exact(lam, budget(0.0, C, delta), model, r_nb) - vp_exact(lam, budget(beta, C, delta, kappa0), model, r_nb)


def theory_plan(lam, x, C, delta, kappa0, rho, model="poisson", r_nb=5.0, beta=None, exact_cost=True):
    """Proposition 3 for a probe plan x (per-cluster probe areas):
    I(x) = psi sum_j a_j x_j/(x_j + b_j); R(beta) exact (default) or linear c (beta + delta).
    beta defaults to sum x (pass it when the sample counts are floored but the probe phase lasts beta L).
    Returns (G, I, R)."""
    k = constants(lam, C, kappa0, rho, model, r_nb)
    if not k["valid_curvature"]:
        raise ValueError("The information surrogate requires 0 < total mean/C < 2")
    x = np.asarray(x, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(x > 0, x / (x + k["b"]), 0.0)
    info = float(k["psi"] * np.sum(k["a"] * frac))
    b = float(np.sum(x)) if beta is None else float(beta)
    if b == 0:
        return 0.0, 0.0, 0.0
    cost = overhead_exact(lam, b, C, delta, model, r_nb, kappa0) if exact_cost else k["c"] * (b + delta)
    return info - cost, info, cost


def theory(lam, beta, C, delta, kappa0, rho, model="poisson", r_nb=5.0, exact_cost=True, floor_K=True):
    """Equal plan: K_j = floor(kappa0 beta / J) samples per relay (floor_K) and a probe phase of beta L.
    Accepts a scalar or an array of beta; returns arrays (G, I, R)."""
    lam = np.asarray(lam, float)
    J = len(lam)
    bs = np.atleast_1d(np.asarray(beta, float))
    out = []
    for b in bs:
        xk = (equal_K(b, J, kappa0) / kappa0) if floor_K else b / J
        out.append(theory_plan(lam, np.full(J, xk), C, delta, kappa0, rho, model, r_nb, beta=b, exact_cost=exact_cost))
    out = np.array(out)
    if np.ndim(beta) == 0:
        return out[0, 0], out[0, 1], out[0, 2]
    return out[:, 0], out[:, 1], out[:, 2]


def complete_total(total, C, delta, kappa0, cap, step=1):
    """Largest sample total reachable in increments of step without lowering the data budget Q_beta.
    Q_beta is a step function of beta, so these extra samples cost no data RU."""
    if total <= 0:
        return total
    Q = budget(total / kappa0, C, delta, kappa0)
    t = total
    while t + step <= cap and budget((t + step) / kappa0, C, delta, kappa0) == Q:
        t += step
    return t


def theory_beta(lam, C, delta, kappa0, rho, model="poisson", r_nb=5.0, bmax=None):
    """Exact common-band integer surrogate optimum; ties choose fewer samples, with skip included."""
    J = len(lam)
    k = constants(lam, C, kappa0, rho, model, r_nb)
    cap = sample_cap(C, delta, kappa0, bmax) // J
    if not k["valid_curvature"] or not cap:
        return 0.0, 0.0
    A, B, d = k["psi"] * k["a"], kappa0 * k["b"], k["c"] / kappa0
    lo, hi = 0, cap
    while lo < hi:
        mid = (lo + hi) // 2
        marginal = np.sum(A * B / ((mid + B) * (mid + B + 1))) - J * d
        if marginal > 0:
            lo = mid + 1
        else:
            hi = mid
    gain = float(np.sum(A * lo / (lo + B)) - d * J * lo - k["c"] * delta) if lo else 0.0
    if gain <= 0:
        return 0.0, 0.0
    total = complete_total(lo * J, C, delta, kappa0, sample_cap(C, delta, kappa0, bmax), step=J)
    k_final = total // J
    gain_final = float(np.sum(A * k_final / (k_final + B)) - d * J * k_final - k["c"] * delta)
    return total / kappa0, gain_final


def opt_plan(lam, C, delta, kappa0, rho, model="poisson", r_nb=5.0, beta_max=None):
    """Exact integer separable-surrogate plan, with shared cap and the fixed control charge."""
    k = constants(lam, C, kappa0, rho, model, r_nb)
    cap = sample_cap(C, delta, kappa0, beta_max)
    if not k["valid_curvature"] or cap == 0:
        return dict(K=np.zeros(len(lam), int), beta=0.0, G=0.0, G_real=0.0,
                    x=np.zeros(len(lam)), net=np.zeros(len(lam)), sense=False,
                    status="outside_positive_curvature" if not k["valid_curvature"] else "empty_cap")
    psi, c, a, b = k["psi"], k["c"], k["a"], k["b"]
    x = np.maximum(np.sqrt(psi * a * b / c) - b, 0.0)
    net = np.maximum(np.sqrt(psi * a) - np.sqrt(c * b), 0.0) ** 2
    G_real = float(net.sum() - c * delta)
    A, B, d = psi * a, kappa0 * b, c / kappa0
    lower = np.floor(kappa0 * x).astype(int)
    upper = lower + 1
    value = lambda count: A * count / (count + B) - d * count
    K = np.where(value(upper) > value(lower), upper, lower)
    capped = bool(K.sum() > cap)
    if capped:
        K = np.zeros(len(lam), int)
        heap = [(-float(A[j] / (B[j] + 1) - d), j) for j in range(len(lam))]
        heapq.heapify(heap)
        for _ in range(cap):
            negative_gain, j = heapq.heappop(heap)
            if negative_gain >= 0:
                break
            K[j] += 1
            marginal = A[j] * B[j] / ((K[j] + B[j]) * (K[j] + B[j] + 1)) - d
            heapq.heappush(heap, (-float(marginal), j))
    G_int = float(theory_plan(lam, K / kappa0, C, delta, kappa0, rho, model, r_nb, exact_cost=False)[0]) if K.sum() > 0 else 0.0
    if K.sum() == 0 or G_int <= 0:
        return dict(K=np.zeros(len(lam), int), beta=0.0, G=0.0, G_real=G_real, x=x, net=net, sense=False,
                    status="skip", capped=capped)
    target = complete_total(int(K.sum()), C, delta, kappa0, cap, step=1)
    heap = [(-float(A[j] * B[j] / ((K[j] + B[j]) * (K[j] + B[j] + 1))), j) for j in range(len(lam))]
    heapq.heapify(heap)
    for _ in range(target - int(K.sum())):
        _, j = heapq.heappop(heap)
        K[j] += 1
        heapq.heappush(heap, (-float(A[j] * B[j] / ((K[j] + B[j]) * (K[j] + B[j] + 1))), j))
    return dict(K=K, beta=K.sum() / kappa0, G=G_int, G_real=G_real, x=x, net=net, sense=True,
                status="sense", capped=capped)


def beta_bound(lam, C, model="poisson", r_nb=5.0):
    """Continuous-surrogate bound psi*sum(a)/(4c), using the actual traffic cost."""
    k = constants(lam, C, 1.0, 1.0, model, r_nb)
    return float(k["psi"] * np.sum(k["a"]) / (4 * k["c"])) if k["valid_curvature"] else 0.0


def closed_form_homog(lam, J, C, delta, kappa0, rho, D=1.0, model="poisson", r_nb=5.0):
    """Homogeneous clusters (Corollary 1, linear cost): G(beta) = Phi beta/(beta+beta0) - c (beta + delta),
    beta0 = J tau^2/(kappa0 v)."""
    Lam = J * lam
    eta = Lam / C
    psi = 0.5 * eta * (2 - eta) * np.exp(-eta)
    v = D * lam
    tau2 = v + (lam + 1 / rho) ** 2
    beta0 = J * tau2 / (kappa0 * v)
    Phi = psi * (J - 1) * D
    marginal = np.exp(-eta) if model == "poisson" else (1 + 1 / r_nb) * (1 + eta / r_nb) ** (-r_nb - 2)
    c = C * eta ** 2 * marginal
    if not 0 < eta < 2:
        return dict(eta=eta, psi=psi, beta0=beta0, Phi=Phi, c=c, beta_star=0.0, G_star=0.0, sense=False)
    bstar = max(np.sqrt(Phi * beta0 / c) - beta0, 0.0)
    Gstar = max(np.sqrt(Phi) - np.sqrt(c * beta0), 0.0) ** 2 - c * delta
    return dict(eta=eta, psi=psi, beta0=beta0, Phi=Phi, c=c, beta_star=bstar, G_star=Gstar,
                gain_sensing_branch=Gstar, gain_with_skip=max(0.0, Gstar),
                sense=bool(np.sqrt(Phi) > np.sqrt(c * beta0) + np.sqrt(c * delta)))


def rounding_term(lam, beta, C, delta, kappa0, rho, model="poisson", r_nb=5.0):
    """Legacy diagnostic only: unvalidated uniform-fraction heuristic, not added to predictions.
    The prior rounding error is evaluated at Q_beta to match the information comparison.
    """
    lam = np.asarray(lam, float)
    k = constants(lam, C, kappa0, rho, model, r_nb)
    Qb = budget(beta, C, delta, kappa0)
    e0 = (lr_alloc(lam[None, :], Qb) - lr_quota(lam[None, :], Qb))[0]
    return float(k["eta"] ** 2 * k["psi"] * np.sum((e0 ** 2 - 1.0 / 12) / lam))


# ----------------------------------------------------------------------------- one scenario
def evaluate(lam, seed, F, betas, C=210, delta=0.05, kappa0=21000.0, rho_db=0.0, model="poisson", r_nb=5.0,
             schemes=("bayes",), plans=None, est_lam=None, power=None, shadow_db=0.0, turnover=0.0, leak=0.0,
             rho_assumed_db=None, per_cluster=False, static_allocations=None):
    """Per-frame throughput arrays for each (scheme, beta).
    betas: sensing fractions with equal probe split, K_j = floor(kappa0 beta / J).
    plans: optional {name: integer K array} of per-cluster probe plans, reported as ('plan_'+name, beta).
    schemes: 'util'  = expected-success allocation from the posterior (proposed; proportional prior split at beta=0)
             'bayes' = posterior mean + largest-remainder allocation (ablation / no-sensing reference at beta=0)
             'raw'   = clipped unbiased energy estimate + largest-remainder allocation
             'zhao'  = posterior mean + demand-limited priority allocation (leaves residual RUs idle)
             'bayes_ac' = 'bayes' with access control
    The perfect-information, zero-cost reference ('oracle') is always added.
    Mismatch options: est_lam (prior used by estimator/allocator), power (per-cluster received-power
    multipliers unknown to the receiver), shadow_db (log-normal per-device probe-power spread, mean one),
    turnover (independent active-device thinning plus Poisson immigration before access), leak (probe-energy leakage
    from the two ring neighbours), rho_assumed_db (probe SNR assumed by the estimator).
    per_cluster=True also returns the mean successes per cluster for every key."""
    from scipy.stats import gamma as Gd
    rng = np.random.default_rng(seed)
    lam = np.asarray(lam, float)
    J = len(lam)
    est_lam = lam if est_lam is None else np.asarray(est_lam, float)
    rho = np.broadcast_to(10 ** (np.asarray(rho_db, float) / 10), (J,))
    rho_hat = rho if rho_assumed_db is None else np.broadcast_to(10 ** (np.asarray(rho_assumed_db, float) / 10), (J,))
    Ms = traffic(rng, lam, F, model, r_nb)
    if turnover > 0:
        Md = (rng.binomial(Ms.astype(int), 1 - turnover)
              + rng.poisson(turnover * lam, size=Ms.shape)).astype(float)
    else:
        Md = Ms
    S = Ms.copy()
    if shadow_db > 0:
        sig = shadow_db * np.log(10) / 10
        a = rng.lognormal(-sig ** 2 / 2, sig, size=int(Ms.sum()))
        idx = np.repeat(np.arange(Ms.size), Ms.astype(int).ravel())
        S = np.bincount(idx, weights=a, minlength=Ms.size).reshape(Ms.shape)
    if power is not None:
        S = S * np.asarray(power, float)[None, :]
    if leak > 0:
        S = S + leak * (np.roll(Ms, 1, axis=1) + np.roll(Ms, -1, axis=1))
    U = rng.random((F, J))
    out, pc = {}, {}

    def run(key, Kv, Q, scs):
        Kv = np.asarray(Kv, int)
        if Kv.sum() == 0:
            post = np.tile(est_lam, (F, 1))
            A = None
        else:
            Kc = np.maximum(Kv, 1).astype(float)
            A = Gd.ppf(U, Kc[None, :], scale=(1 + rho[None, :] * S) / Kc[None, :])
            post = None
        for sc in scs:
            if sc == "util":
                N = (lr_alloc(np.tile(est_lam, (F, 1)), Q) if A is None
                     else util_alloc(A, Kv, rho_hat, est_lam, model, r_nb, Q))
                h = h_exact(Md, N)
                k = (sc, key[1]) if key[0] is None else (key[0], key[1])
                out[k] = h.sum(1)
                if per_cluster:
                    pc[k] = h.mean(0)
                continue
            if sc in ("bayes", "zhao", "bayes_ac"):
                if post is None:
                    post = posterior_mean(A, Kv, rho_hat, est_lam, model, r_nb)
                e = post
            elif sc == "raw":
                e = post if A is None else np.where(Kv[None, :] > 0, np.maximum(0.0, (A - 1) / rho_hat),
                                                    est_lam[None, :])
            N = priority_alloc(e, Q) if sc == "zhao" else lr_alloc(e, Q)
            h = h_access(Md, N, access_prob(e, N)) if sc == "bayes_ac" else h_exact(Md, N)
            k = (sc, key[1]) if key[0] is None else (key[0], key[1])
            out[k] = h.sum(1)
            if per_cluster:
                pc[k] = h.mean(0)

    for b in sorted(set(betas)):
        K = equal_K(b, J, kappa0)
        Q = budget(b, C, delta, kappa0)
        if (b > 0 and K < 1) or Q < 0:
            continue
        run((None, b), np.full(J, K if b > 0 else 0), Q, schemes)
    for name, Kv in (plans or {}).items():
        Kv = np.asarray(Kv, int)
        bp = Kv.sum() / kappa0
        run(("plan_" + name, bp), Kv, budget(bp, C, delta, kappa0), ("util",))
    for name, allocation in (static_allocations or {}).items():
        h = h_exact(Md, np.asarray(allocation)[None, :])
        out[(name, 0.0)] = h.sum(1)
        if per_cluster:
            pc[(name, 0.0)] = h.mean(0)
    No = lr_alloc(Md, budget(0.0, C, delta))  # perfect information at no cost, proportional split
    out[("oracle", 0.0)] = h_exact(Md, No).sum(1)
    Nu = oracle_util_alloc(Md, budget(0.0, C, delta),
                           static_allocation=lr_alloc(lam[None, :], budget(0.0, C, delta))[0])  # perfect information, expected-success split
    out[("oracle_util", 0.0)] = h_exact(Md, Nu).sum(1)
    if per_cluster:
        pc[("oracle", 0.0)] = h_exact(Md, No).mean(0)
        pc[("oracle_util", 0.0)] = h_exact(Md, Nu).mean(0)
    if "bayes_ac" in schemes:
        out[("oracle_ac", 0.0)] = h_access(Md, No, access_prob(Md, No)).sum(1)
    return (out, Md, pc) if per_cluster else (out, Md)


def event_level(lam, seed, F, beta, C=210, delta=0.05, kappa0=21000.0, rho_db=0.0):
    """Independent check: draw every device's slot choice and count singleton RUs."""
    from scipy.stats import gamma as Gd
    rng = np.random.default_rng(seed)
    lam = np.asarray(lam, float)
    J = len(lam)
    rho = 10 ** (rho_db / 10)
    M = traffic(rng, lam, F)
    K = equal_K(beta, J, kappa0)
    Q = budget(beta, C, delta, kappa0)
    if beta == 0:
        est = np.tile(lam, (F, 1))
    else:
        A = Gd.ppf(rng.random((F, J)), K, scale=(1 + rho * M) / K)
    N = lr_alloc(est, Q) if beta == 0 else util_alloc(A, np.full(J, K), rho, lam, "poisson", 5.0, Q)
    formula = h_exact(M, N).sum(1)
    ev = np.zeros(F)
    for f in range(F):
        for j in range(J):
            m, n = int(M[f, j]), int(N[f, j])
            if m == 0 or n == 0:
                continue
            c = np.bincount(rng.integers(0, n, size=m), minlength=n)
            ev[f] += np.count_nonzero(c == 1)
    return ev, formula
