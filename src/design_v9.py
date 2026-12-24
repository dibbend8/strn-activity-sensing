"""
Corrected integer probe-plan design (Version 10; legacy function name retained).

design_v9(lam, model, r_nb, rho, C, delta, kappa0, per_relay=False, frames=10000, seed=0, ...)

  1. First pass (no Monte Carlo): for every admissible data budget Q, the gap-corrected Lagrangian ceilings
     Gamma_hat_j(Q) = (Gamma_j(varpi*) - psi(y) v_j/Lambda)_+ give the closed-form surrogate
     G_cf(Q) = sum_j Gamma_hat_j K_j/(K_j+H_j) - R(Q) with K = K^(Q) (common band or greedy split); its maximizer
     locates the window.
  2. Monte Carlo pass: the population known-count gain is estimated by paired,
     nonnegative realized improvements over the static split. The same sample of
     counts calibrates all evaluated budgets. Its nonnegative sample mean scales
     the positive first-pass shares. The window extends at an edge, up to the
     declared extension limit; this search does not certify a global optimum.
  3. Decision: sense with the plan of the best window budget if its surrogate net gain is positive, skip otherwise.

rho is the linear probe SNR, a scalar or a per-relay vector; it enters only through H_j = tau_j^2/v_j.
Optional: policy_term=True splits the ceiling into the exact policy term V_int(Q) - V_p(Q) (integer static optimum
minus proportional split), added to every sensing plan, and the information ceiling E[PI] - V_int(Q), whose shares
come from the Lagrangian bound taken relative to the integer static allocation. It matters only at high load
(see report.md, Section 1.7).
"""
import sys, time, heapq
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isac_ra_sim as S  # noqa: E402
from ceilings import lagrangian_dual, mc_pi_gain, greedy_split  # noqa: E402


def halving_counts(lam, rho, model, r_nb):
    lam = np.asarray(lam, float)
    rho = np.broadcast_to(np.asarray(rho, float), lam.shape)
    v = S.prior_var(lam, model, r_nb)
    return (v + (lam + 1.0 / rho) ** 2) / v


def sample_total(Q, C, delta, kappa0, beta_max=None):
    """Largest admissible integer total retaining at least Q data RUs.

    Callers check whether that total actually attains Q, including after the
    common-band divisibility constraint. The explicit beta cap is always applied.
    """
    cap = S.sample_cap(C, delta, kappa0, beta_max)
    limit = S._parameter_fraction(kappa0) * (1 - S._parameter_fraction(delta)
                                            - S._parameter_fraction(Q) / S._parameter_fraction(C))
    return max(0, min(cap, limit.numerator // limit.denominator))


def plan_for(Gam, H, Stot, J, per_relay):
    if per_relay:
        return greedy_split(np.asarray(Gam, float), np.asarray(H, float), Stot)
    return np.full(J, Stot // J, int)


def admissible_totals(C, delta, kappa0, J, per_relay=False, beta_max=0.5):
    """Largest feasible total for each actually attainable positive data budget."""
    cap = S.sample_cap(C, delta, kappa0, beta_max)
    step = 1 if per_relay else J
    if cap < step:
        return {}
    Qmax = S.budget(step / kappa0, C, delta, kappa0)
    Qmin = max(1, S.budget(cap / kappa0, C, delta, kappa0))
    totals = {}
    for Q in range(Qmax, Qmin - 1, -1):
        total = sample_total(Q, C, delta, kappa0, beta_max) // step * step
        if total >= step and S.budget(total / kappa0, C, delta, kappa0) == Q:
            totals[Q] = total
    return totals


def info(Gam, K, H):
    K = np.asarray(K, float)
    return float(np.sum(np.where(K > 0, Gam * K / (K + H), 0.0)))


def design_v9(lam, model='poisson', r_nb=5.0, rho=1.0, C=210, delta=0.05, kappa0=21000.0, per_relay=False,
              frames=10000, seed=0, beta_max=0.5, window=2, max_extensions=6, policy_term=False, verbose=False):
    t0 = time.time()
    lam = np.asarray(lam, float); J = len(lam); Lam = lam.sum()
    if frames < 2 or window < 1 or np.any(lam <= 0):
        raise ValueError('Use positive cluster means, at least two MC frames and a positive window')
    H = halving_counts(lam, rho, model, r_nb)
    v = S.prior_var(lam, model, r_nb)
    VpC = S.vp_exact(lam, S.budget(0.0, C, delta), model, r_nb)
    # ---- first pass: closed-form ceilings on every admissible budget
    cf = {}
    for Q, Stot in admissible_totals(C, delta, kappa0, J, per_relay, beta_max).items():
        VpQ = S.vp_exact(lam, Q, model, r_nb)
        if policy_term:   # information ceiling relative to the integer static optimum, policy term added separately
            Nint, Vint = S.integer_prior_alloc(lam, Q, model, r_nb)
            pol, Vref = Vint - VpQ, Vint
        else:
            Nint, pol, Vref = None, 0.0, VpQ
        mus, GLs, mu0 = lagrangian_dual(lam, Q, model, r_nb, Nstatic=Nint)
        y = Lam / Q
        psi_y = 0.5 * y * (2 - y) * np.exp(-y)
        Ghat = np.maximum(GLs - psi_y * v / Lam, 0.0)
        K = plan_for(Ghat, H, Stot, J, per_relay)
        cf[Q] = dict(Q=Q, S=Stot, beta=Stot / kappa0, Ghat=Ghat, VpQ=VpQ, Vref=Vref, R=VpC - VpQ, policy=pol, mu_star=mus,
                     G_cf=info(Ghat, K, H) + pol - (VpC - VpQ), K_cf=K,
                     Nstatic=(S.lr_alloc(lam[None, :], Q)[0] if Nint is None else Nint))
    if not cf:
        return dict(sense=False, beta=0.0, K=np.zeros(J, int).tolist(), Q=S.budget(0.0, C, delta), S=0,
                    G_pred=0.0, G_skip=0.0, G_best_window=0.0, window=[], note='no admissible budget',
                    runtime_s=time.time()-t0, frames=frames, per_relay=per_relay, policy_term=policy_term)
    Q_cf = max(cf, key=lambda q: cf[q]['G_cf'])
    # ---- Monte Carlo pass on a window around Q_cf
    rng = np.random.default_rng(seed)
    M = (rng.poisson(lam, size=(frames, J)) if model == 'poisson'
         else rng.negative_binomial(r_nb, r_nb / (r_nb + lam), size=(frames, J))).astype(float)
    budgets = sorted(cf)
    center = budgets.index(Q_cf)
    lo, hi = max(center - window, 0), min(center + window, len(budgets) - 1)
    mc = {}

    def eval_mc(Q):
        c = cf[Q]
        gain = mc_pi_gain(M, Q, lam, Nstatic=c['Nstatic'])
        Gmc = float(gain.mean())
        Ghat = c['Ghat']
        Gbar = Gmc * Ghat / Ghat.sum() if Ghat.sum() > 0 else np.full(J, Gmc / J)
        K = plan_for(Gbar, H, c['S'], J, per_relay)
        assert int(K.sum()) == c['S'] and S.budget(K.sum() / kappa0, C, delta, kappa0) == Q
        mc[Q] = dict(Q=Q, S=c['S'], beta=c['beta'], Gamma_mc=Gmc, Gamma_mc_se=float(gain.std(ddof=1) / np.sqrt(frames)),
                     sum_Ghat=float(Ghat.sum()), G_mc=info(Gbar, K, H) + c['policy'] - c['R'], G_cf=c['G_cf'], K=K, R=c['R'], policy=c['policy'])

    for _ in range(max_extensions + 1):
        for Q in budgets[lo:hi + 1]:
            if Q not in mc:
                eval_mc(Q)
        Qb = max(mc, key=lambda q: mc[q]['G_mc'])
        if Qb == budgets[lo] and lo > 0:
            lo = max(lo - window, 0)
        elif Qb == budgets[hi] and hi < len(budgets) - 1:
            hi = min(hi + window, len(budgets) - 1)
        else:
            break
    best = mc[Qb]
    sense = best['G_mc'] > 0
    out = dict(sense=bool(sense), beta=float(best['beta']) if sense else 0.0, K=best['K'].tolist() if sense else np.zeros(J, int).tolist(),
               Q=int(best['Q']) if sense else S.budget(0.0, C, delta), S=int(best['S']) if sense else 0,
               G_pred=float(best['G_mc']) if sense else 0.0, G_best_window=float(best['G_mc']), G_skip=0.0,
               Q_cf=int(Q_cf), G_cf_at_Q_cf=float(cf[Q_cf]['G_cf']), per_relay=per_relay, policy_term=policy_term,
               window=[dict(Q=int(q), S=int(mc[q]['S']), beta=float(mc[q]['beta']), G_mc=float(mc[q]['G_mc']), G_cf=float(mc[q]['G_cf']),
                            Gamma_mc=float(mc[q]['Gamma_mc']), Gamma_mc_se=float(mc[q]['Gamma_mc_se']), sum_Ghat=float(mc[q]['sum_Ghat']),
                            policy=float(mc[q]['policy']), K_min=int(mc[q]['K'].min()), K_max=int(mc[q]['K'].max())) for q in sorted(mc)],
               runtime_s=time.time() - t0, frames=frames)
    if verbose:
        print(f"design_v9: J={J} Lam={Lam:.1f} {model} per_relay={per_relay} policy_term={policy_term}: first pass Q_cf={Q_cf} (G_cf={cf[Q_cf]['G_cf']:.2f}); "
              f"window {[w['Q'] for w in out['window']]}; best Q={Qb} G_mc={best['G_mc']:.2f} -> {'SENSE' if sense else 'SKIP'} beta={out['beta']:.5f} "
              f"K[min,max]=({min(out['K'])},{max(out['K'])}); {out['runtime_s']:.1f}s")
        for w in out['window']:
            print(f"   Q={w['Q']} S={w['S']} beta={w['beta']:.4f}: G_mc={w['G_mc']:.3f} G_cf={w['G_cf']:.3f} Gamma_mc={w['Gamma_mc']:.2f}±{2*w['Gamma_mc_se']:.2f} sumGhat={w['sum_Ghat']:.2f} policy={w['policy']:.2f} K=[{w['K_min']},{w['K_max']}]")
    return out


if __name__ == '__main__':
    import json
    R = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'results_v8', 'results.json')))
    tests = {}
    print('=== nominal J=108, lam=1, Poisson, common band ===')
    tests['J108'] = design_v9(np.full(108, 1.0), 'poisson', 5.0, 1.0, 210, 0.05, 21000.0, per_relay=False, frames=10000, seed=1, verbose=True)
    print('=== NB J=3, nu=1, lam=36, common band ===')
    tests['NB_J3_nu1'] = design_v9(np.full(3, 36.0), 'nb', 1.0, 1.0, 210, 0.05, 21000.0, per_relay=False, frames=10000, seed=2, verbose=True)
    lam15 = np.array([c['lam'] for c in R['cases'] if c['sweep'] == 'hetero' and c['zipf'] == 1.5][0])
    print('=== Zipf s=1.5, J=50, per-relay ===')
    tests['zipf1.5_rel'] = design_v9(lam15, 'poisson', 5.0, 1.0, 210, 0.05, 21000.0, per_relay=True, frames=10000, seed=3, verbose=True)
    print('   K =', tests['zipf1.5_rel']['K'])
    print('=== J=20, total load 300, common band ===')
    tests['J20_L300'] = design_v9(np.full(20, 15.0), 'poisson', 5.0, 1.0, 210, 0.05, 21000.0, per_relay=False, frames=10000, seed=4, verbose=True)
    print('=== J=20, total load 300, common band, with the policy term ===')
    tests['J20_L300_policy'] = design_v9(np.full(20, 15.0), 'poisson', 5.0, 1.0, 210, 0.05, 21000.0, per_relay=False, frames=10000, seed=4, policy_term=True, verbose=True)
    print('=== unequal SNR: 50 equal clusters, half at -15 dB, half at 5 dB, per-relay ===')
    rho = np.where(np.arange(50) < 25, 10 ** (-1.5), 10 ** 0.5)
    tests['snr_m15_5_rel'] = design_v9(np.full(50, 108 / 50), 'poisson', 5.0, rho, 210, 0.05, 21000.0, per_relay=True, frames=10000, seed=5, verbose=True)
    print('   K =', tests['snr_m15_5_rel']['K'])
    json.dump(tests, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'design_v9_tests.json'), 'w'), indent=1, default=float)
