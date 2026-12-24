"""
Numerical perfect-information diagnostics and calibrated surrogate (Version 10).

The mathematical dual ceiling is an infinite-prior expectation. Its implementation
retains the original mass on a survival-controlled count support and adds the
conservative remainder Q*P(M>L); it does not silently renormalize that prior.

mc_pi_gain returns paired per-realization improvements of the guarded full-domain
known-count rule over the same static allocation. The sample mean calibrates the
surrogate shares and its paired sample deviation quantifies Monte Carlo error.
This sample mean is an estimate of the rule's population gain, not a certified
upper bound on the optimal policy. The LMMSE residual interpolation is a surrogate.

Auxiliary solo and continuous-water diagnostics are retained for compatibility;
the production design uses the integer marginal-gain heap in greedy_split.
"""
import sys
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isac_ra_sim as S  # noqa: E402


# ----------------------------------------------------------------------------- traffic helpers
def prior_pmf(lam, model, r_nb, tol=1e-12):
    """Unnormalized prior mass on 0..L, with every omitted tail <= tol.

    The missing probability is deliberately not redistributed over retained counts.
    Use S.prior_tail(L,...) to bound omitted expectations.
    """
    lam = np.asarray(lam, float)
    L = S.support_size(lam, model, r_nb, tol=tol)
    grid = np.arange(L + 1)
    p = np.exp(S.prior_logpmf(grid, lam, model, r_nb))
    return grid, p


def g_static(lam, n, model, r_nb):
    """E h(M, n) for n >= 1 (Lemma 3)."""
    lam = np.asarray(lam, float)
    n = np.asarray(n, float)
    ok = n > 0
    nn = np.where(ok, n, 1.0)
    f = lam * np.exp(-lam / nn) if model == 'poisson' else lam * (1 + lam / (r_nb * nn)) ** (-(r_nb + 1))
    return np.where(ok, f, 0.0)


def shadow_price(Lam, Q, model, r_nb):
    """mu_0 = V'(Q) of the continuous prior problem (Proposition 2)."""
    y = Lam / Q
    if model == 'poisson':
        return y * y * np.exp(-y)
    return y * y * (1 + 1 / r_nb) * (1 + y / r_nb) ** (-(r_nb + 2))


def halving_count(lam, rho, model, r_nb):
    """H_j = tau_j^2 / v_j."""
    lam = np.asarray(lam, float)
    v = S.prior_var(lam, model, r_nb)
    return (v + (lam + 1.0 / rho) ** 2) / v


# ----------------------------------------------------------------------------- tail-controlled Lagrangian ceiling
def phi_table(L, Q, mu):
    """phi_mu(m) = max_{0<=n<=Q} h(m,n) - mu n, for m = 0..L; also the maximizing n."""
    Hm = S.h_matrix(L, Q)                       # (L+1) x (Q+1)
    val = Hm - mu * np.arange(Q + 1)[None, :]
    nstar = val.argmax(1)
    return val.max(1), nstar


def lagrangian_ceiling(lam, Q, mu, model='poisson', r_nb=5.0):
    """Conservative numerical dual ceilings; tail remainder is bounded by Q P(M>L)."""
    if mu < 0:
        raise ValueError("The dual price must be nonnegative")
    lam = np.asarray(lam, float)
    grid, p = prior_pmf(lam, model, r_nb)
    phi, _ = phi_table(len(grid) - 1, Q, mu)
    Ephi = p @ phi + Q * S.prior_tail(len(grid) - 1, lam, model, r_nb)
    Np = S.lr_alloc(lam[None, :], int(Q))[0].astype(float)
    static = g_static(lam, Np, model, r_nb) - mu * Np
    return Ephi - static, Ephi, static, Np


def lagrangian_dual(lam, Q, model='poisson', r_nb=5.0, mu_grid=None, Nstatic=None):
    """Minimize sum_j Gamma_j^L(mu) over mu >= 0 (convex in mu); returns mu*, the per-cluster ceilings at mu*, mu0.
    The static reference is the largest-remainder split of Q (default) or the allocation Nstatic (e.g. the integer
    static optimum), in which case sum_j Gamma_j >= E[PI optimum] - sum_j E h(M_j, Nstatic_j)."""
    lam = np.asarray(lam, float)
    Lam = lam.sum()
    mu0 = shadow_price(Lam, Q, model, r_nb)
    grid, p = prior_pmf(lam, model, r_nb)
    L = len(grid) - 1
    Hm = S.h_matrix(L, Q)
    remainder = Q * S.prior_tail(L, lam, model, r_nb)
    Np = S.lr_alloc(lam[None, :], int(Q))[0].astype(float) if Nstatic is None else np.asarray(Nstatic, float)
    stat_h = g_static(lam, Np, model, r_nb)
    ns = np.arange(Q + 1)

    def total(mu):
        phi = (Hm - mu * ns[None, :]).max(1)
        return float((p @ phi + remainder).sum() - stat_h.sum() + mu * Np.sum())

    # h(m,n)<=n, so phi_mu(m)=0 for mu>=1: an optimum lies in [0,1].
    lo, hi = 0.0, 1.0
    gr = (np.sqrt(5) - 1) / 2
    a, b = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fa, fb = total(a), total(b)
    for _ in range(80):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - gr * (hi - lo)
            fa = total(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + gr * (hi - lo)
            fb = total(b)
    candidates = [0.0, 0.5 * (lo + hi), 1.0]
    mu = min(candidates, key=total)
    phi = (Hm - mu * ns[None, :]).max(1)
    G = p @ phi + remainder - (stat_h - mu * Np)
    return mu, G, mu0


# ----------------------------------------------------------------------------- paired Monte Carlo calibration
def mc_pi_throughput(M, Q, lam=None, Nstatic=None):
    """Known-count rule throughput, guarded against the supplied static reference."""
    if Nstatic is None and lam is not None:
        Nstatic = S.lr_alloc(np.asarray(lam, float)[None, :], int(Q))[0]
    N = S.oracle_util_alloc(M, Q, static_allocation=Nstatic)
    return S.h_exact(M, N).sum(1)


def mc_pi_gain(M, Q, lam, Nstatic=None):
    """Paired nonnegative improvements over the same realized static allocation.

    Their mean estimates the population PI-rule gain; their sample deviation
    gives its paired Monte Carlo error. This is an estimate, not an upper bound.
    """
    if Nstatic is None:
        Nstatic = S.lr_alloc(np.asarray(lam, float)[None, :], int(Q))[0]
    value = mc_pi_throughput(M, Q, Nstatic=Nstatic)
    base = S.h_exact(M, np.asarray(Nstatic)[None, :]).sum(1)
    return np.maximum(value - base, 0.0)


def mc_dual_value(M, Q, mu):
    """Per-realization Lagrangian dual value sum_j phi_mu(M_j) + mu Q (upper bound on the PI optimum)."""
    L = int(M.max())
    phi, _ = phi_table(L, Q, mu)
    return phi[M.astype(int)].sum(1) + mu * Q


# ----------------------------------------------------------------------------- solo ceilings (one cluster known)
def prior_utils(lam, Q, model, r_nb):
    """Ubar_i(n) = E h(M_i, n) for n = 0..Q (exact, Lemma 3)."""
    lam = np.asarray(lam, float)
    n = np.arange(Q + 1, dtype=float)
    return g_static(lam[:, None], n[None, :], model, r_nb)


def heuristic_value(U, Q):
    """Expected-success heuristic (majorant + transfers) applied to utility tables U (f x J x (Q+1)).
    Exact ties between majorant increments (identical clusters) are broken in a prefix-compatible order."""
    f, J, P = U.shape
    D = S.hull_increments(U.reshape(f * J, P)).reshape(f, J, P - 1)
    N = S.refine_transfers(U.copy(), S.top_q_counts(D, Q))
    rows = np.arange(f)[:, None]
    cols = np.arange(J)[None, :]
    return U[rows, cols, N].sum(1), N


def solo_ceilings(lam, Q, model='poisson', r_nb=5.0, tol=1e-10):
    """Gamma_j^solo: expected gain of knowing M_j exactly (others from the prior), expected-success heuristic,
    relative to the same heuristic applied to the prior tables (approximately the integer static optimum)."""
    lam = np.asarray(lam, float)
    J = len(lam)
    grid, p = prior_pmf(lam, model, r_nb)
    L = len(grid) - 1
    Ub = prior_utils(lam, Q, model, r_nb)                 # J x (Q+1)
    Hm = S.h_matrix(L, Q)                                 # (L+1) x (Q+1)
    base, Nbase = heuristic_value(Ub[None, :, :].copy(), Q)
    base = float(base[0])
    out = np.zeros(J)
    for j in range(J):
        ms = np.nonzero(p[j] > tol)[0]
        U = np.repeat(Ub[None, :, :], len(ms), axis=0)
        U[:, j, :] = Hm[ms]
        val, _ = heuristic_value(U, Q)
        out[j] = float(np.sum(p[j, ms] * val) / p[j, ms].sum()) - base
    return out, base


# ----------------------------------------------------------------------------- surrogate and design
def info_surrogate(Gam, K, H):
    K = np.asarray(K, float)
    return float(np.sum(Gam * K / np.where(K > 0, K + H, 1.0) * (K > 0)))


def greedy_split(Gam, H, S_total):
    """Split S_total samples across clusters to maximize sum_j Gam_j K_j/(K_j+H_j) (concave marginals)."""
    import heapq
    J = len(Gam)
    K = np.zeros(J, int)
    marg = lambda j, k: Gam[j] * H[j] / ((k + H[j]) * (k + H[j] + 1))
    heap = [(-marg(j, 0), j) for j in range(J)]
    heapq.heapify(heap)
    for _ in range(int(S_total)):
        _, j = heapq.heappop(heap)
        K[j] += 1
        heapq.heappush(heap, (-marg(j, K[j]), j))
    return K


def water_split(Gam, H, S_total):
    """Continuous KKT split: K_j = (sqrt(Gam_j H_j / nu) - H_j)_+ with sum = S_total; rounded by greedy on the remainder."""
    Gam = np.asarray(Gam, float); H = np.asarray(H, float)
    lo, hi = 1e-12, max(Gam / H) + 1.0
    for _ in range(200):
        nu = 0.5 * (lo + hi)
        tot = np.sum(np.maximum(np.sqrt(Gam * H / nu) - H, 0.0))
        if tot > S_total:
            lo = nu
        else:
            hi = nu
    K = np.floor(np.maximum(np.sqrt(Gam * H / nu) - H, 0.0)).astype(int)
    return K + greedy_split(Gam, H, S_total - K.sum()) if S_total > K.sum() else K
