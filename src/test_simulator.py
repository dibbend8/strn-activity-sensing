"""Focused numerical and exhaustive validation of the Version 8 design rule and allocation."""
import itertools
import unittest

import numpy as np

import isac_ra_sim as sim


class DesignTests(unittest.TestCase):
    def surrogate(self, lam, counts, C, delta, kap, rho, model="poisson", nu=5):
        if sum(counts) == 0:
            return 0.0
        k = sim.constants(lam, C, kap, rho, model, nu)
        counts = np.asarray(counts)
        return float(np.sum(k["psi"] * k["a"] * counts / (counts + kap * k["b"]))
                     - k["c"] * (counts.sum() / kap + delta))

    def test_integer_global_optimum_exhaustive(self):
        rng = np.random.default_rng(8051)
        for model in ["poisson", "nb"]:
            for _ in range(20):
                lam = rng.uniform(0.1, 1.2, 3)
                rho = rng.uniform(0.2, 5, 3)
                C, delta, kap = 5, 0.15, 9
                cap = sim.sample_cap(C, delta, kap)
                plan = sim.opt_plan(lam, C, delta, kap, rho, model, 2)
                brute = max(self.surrogate(lam, x, C, delta, kap, rho, model, 2)
                            for x in itertools.product(range(cap + 1), repeat=3) if sum(x) <= cap)
                self.assertAlmostEqual(plan["G"], brute, places=11)
                self.assertLess(plan["beta"], 1 - delta)

    def test_binding_cap_and_common_band(self):
        lam, rho, C, delta, kap = np.array([0.1, 0.2, 0.3]), np.array([1, 2, 3]), 5, 0.01, 200
        for cap in [0, 1, 2, 5, 17]:
            plan = sim.opt_plan(lam, C, delta, kap, rho, beta_max=cap / kap)
            brute = max(self.surrogate(lam, x, C, delta, kap, rho)
                        for x in itertools.product(range(cap + 1), repeat=3) if sum(x) <= cap)
            self.assertAlmostEqual(plan["G"], brute, places=11)
            beta, gain = sim.theory_beta(lam, C, delta, kap, rho, bmax=cap / kap)
            common = max(self.surrogate(lam, [k] * 3, C, delta, kap, rho)
                         for k in range(cap // 3 + 1))
            self.assertAlmostEqual(gain, common, places=11)
            self.assertLessEqual(beta, cap / kap + 1e-12)

    def test_negative_binomial_cost(self):
        lam, C, nu = np.array([3., 5.]), 20, 2.5
        const = sim.constants(lam, C, 100, 1, "nb", nu)
        expected = lambda q: lam.sum() * (1 + lam.sum() / (nu * q)) ** (-nu - 1)
        derivative = (expected(C + 1e-4) - expected(C - 1e-4)) / 2e-4
        self.assertAlmostEqual(const["c"], C * derivative, places=8)

    def test_domain_and_zero_information(self):
        self.assertFalse(sim.opt_plan([10, 10], 10, .05, 100, 1)["sense"])
        self.assertEqual(sim.theory_beta([10, 10], 10, .05, 100, 1), (0, 0))
        self.assertFalse(sim.opt_plan([5], 10, .05, 100, 1)["sense"])
        with self.assertRaises(ValueError):
            sim.opt_plan([0, 1], 10, .05, 100, 1)
        self.assertEqual(sim.theory([1, 1], 0, 10, .05, 100, 1), (0, 0, 0))
        self.assertLess(sim.sample_cap(1, .44, 25) / 25, 1 - .44)

    def test_unsensed_posterior_is_exact_prior(self):
        lam = np.array([36., 5.4])
        answer = sim.posterior_mean(np.array([[1., 10.]]), [0, 1], 1, lam, "nb", 1)
        self.assertEqual(answer[0, 0], 36.)

    def test_static_dp_and_priority(self):
        lam, Q = np.array([.2, 1., 2.]), 6
        for minimum in [0, 1]:
            allocation, value = sim.integer_prior_alloc(lam, Q, minimum=minimum)
            candidates = [x for x in itertools.product(range(minimum, Q + 1), repeat=3) if sum(x) == Q]
            best = max(sum(m * np.exp(-m / n) if n else 0 for m, n in zip(lam, x)) for x in candidates)
            self.assertAlmostEqual(value, best)
            self.assertEqual(sum(allocation), Q)
        np.testing.assert_array_equal(sim.priority_alloc(np.array([[1.9, 3.]]), 3), [[1, 2]])

    def test_scalar_vector_snr_and_budgets(self):
        lam = np.array([2., 2., 2.])
        a, _ = sim.evaluate(lam, 300, 50, [0, .1], C=10, kappa0=1000)
        b, _ = sim.evaluate(lam, 300, 50, [0, .1], C=10, kappa0=1000, rho_db=[0., 0., 0.])
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
            self.assertTrue(np.all(a[key] <= 10))


    def test_expected_success_allocation_bound(self):
        rng = np.random.default_rng(31)
        for _ in range(40):
            J, Q = int(rng.integers(2, 6)), int(rng.integers(1, 15))
            m = rng.integers(0, 8, size=(J, 6))
            w = rng.dirichlet(np.ones(6), size=J)
            H = sim.h_matrix(int(m.max()), Q)
            U = np.einsum("jk,jkn->jn", w, H[m])
            D = sim.hull_increments(U)
            N = sim.top_q_counts(D[None], Q)[0]
            self.assertEqual(N.sum(), Q)
            major = np.concatenate([np.zeros((J, 1)), np.cumsum(D, 1)], 1)
            bound = np.sum(major[np.arange(J), N] - U[np.arange(J), N])
            _, best = sim.posterior_optimal_dp(U, Q)
            value = U[np.arange(J), N].sum()
            self.assertLessEqual(best - value, bound + 1e-9)
            refined = sim.refine_transfers(U[None].copy(), N[None].copy())[0]
            self.assertEqual(refined.sum(), Q)
            self.assertGreaterEqual(U[np.arange(J), refined].sum(), value - 1e-12)

    def test_free_samples_keep_data_budget(self):
        lam = np.full(54, 2.0)
        beta, gain = sim.theory_beta(lam, 210, 0.05, 21000.0, 1.0)
        self.assertGreater(gain, 0)
        self.assertNotEqual(sim.budget(beta + 54 / 21000, 210, 0.05, 21000), sim.budget(beta, 210, 0.05, 21000))


class CorrectedNumericsTests(unittest.TestCase):
    def test_ties_need_summed_gap_and_worst_tie_matches_exhaustive(self):
        U = sim.h_matrix(2, 4)[[2, 2, 2]]
        D = sim.hull_increments(U)
        major = np.concatenate([np.zeros((3, 1)), np.cumsum(D, axis=1)], axis=1)
        N = np.array([1, 1, 2])
        gaps = major[np.arange(3), N] - U[np.arange(3), N]
        _, optimum = sim.posterior_optimal_dp(U, 4)
        loss = optimum - U[np.arange(3), N].sum()
        self.assertGreater(loss, gaps.max())
        self.assertAlmostEqual(loss, gaps.sum())
        candidates = [x for x in itertools.product(range(5), repeat=3) if sum(x) == 4]
        upper = max(major[np.arange(3), x].sum() for x in candidates)
        worst = max((major[np.arange(3), x] - U[np.arange(3), x]).sum()
                    for x in candidates if abs(major[np.arange(3), x].sum() - upper) < 1e-12)
        self.assertAlmostEqual(sim.worst_tie_envelope(U, 4), worst)

    def test_full_domain_and_one_cluster(self):
        m = np.array([[2] + [0] * 9])
        n = sim.oracle_util_alloc(m, 210)
        self.assertEqual(n[0, 0], 210)
        np.testing.assert_array_equal(sim.oracle_util_alloc(np.array([[2]]), 210), [[210]])
        np.testing.assert_array_equal(sim.util_alloc(np.array([[2.]]), [10], 1., [1.], 'poisson', 5., 210), [[210]])
        np.testing.assert_array_equal(sim.top_q_counts(np.array([[[1., .5]]]), 2), [[2]])

    def test_actual_posterior_allocator_certificate_and_static_safeguard(self):
        rng = np.random.default_rng(217)
        lam = np.array([.3, 1., 3.])
        K, Q = np.array([0, 10, 30]), 8
        m = rng.poisson(lam, (40, 3))
        a = rng.gamma(np.maximum(K, 1), (1 + m) / np.maximum(K, 1))
        a[:, 0] = np.nan
        n, cert = sim.util_alloc(a, K, 1., lam, 'poisson', 5., Q, return_certificate=True)
        u = sim.posterior_utilities(a, K, 1., lam, 'poisson', 5., Q)
        opt = np.array([sim.posterior_optimal_dp(row, Q)[1] for row in u])
        actual = u[np.arange(40)[:, None], np.arange(3)[None, :], n].sum(1)
        np.testing.assert_allclose(actual, cert['utility_value'])
        self.assertTrue(np.all(opt - actual <= cert['final_gap_bound'] + 1e-10))
        base = sim.lr_alloc(lam[None, :], Q)[0]
        base_val = u[np.arange(40)[:, None], np.arange(3)[None, :], base].sum(1)
        self.assertTrue(np.all(actual >= base_val - 1e-10))
        np.testing.assert_array_equal(n.sum(1), Q)

    def test_prior_and_posterior_tail_bounds(self):
        import ceilings
        lam = np.array([36.])
        grid, p = ceilings.prior_pmf(lam, 'nb', 1., tol=1e-12)
        self.assertLessEqual(float(sim.prior_tail(grid[-1], lam, 'nb', 1.)[0]), 1e-12)
        self.assertGreater(len(grid), 417)
        np.testing.assert_allclose(p.sum(1) + sim.prior_tail(grid[-1], lam, 'nb', 1.), 1., atol=1e-12)
        # Deliberately tiny retained support: compare its bound with a much
        # larger direct posterior, including a report far above the prior mean.
        A = np.array([[1.], [10.], [100.]])
        small, tail = sim.posterior_utilities(A, [5], 1., [3.], 'nb', 1., 7,
                                               support_max=3, return_tail=True)
        full = sim.posterior_utilities(A, [5], 1., [3.], 'nb', 1., 7, support_max=300)
        self.assertTrue(np.all(np.max(abs(small - full), axis=2) <= 7 * tail + 1e-11))
        n, cert = sim.util_alloc(np.column_stack([A[:, 0], np.ones(3)]), [5, 5], 1., [3., 3.],
                                 'nb', 1., 7, support_max=3, return_certificate=True)
        exact_u = sim.posterior_utilities(np.column_stack([A[:, 0], np.ones(3)]), [5, 5], 1., [3., 3.],
                                          'nb', 1., 7, support_max=300)
        for i in range(3):
            _, opt = sim.posterior_optimal_dp(exact_u[i], 7)
            val = exact_u[i, np.arange(2), n[i]].sum()
            self.assertLessEqual(opt - val, cert['exact_gap_bound'][i] + 1e-10)

    def test_paired_calibration_is_nonnegative(self):
        from ceilings import mc_pi_gain, mc_pi_throughput
        m = np.array([[0., 0., 0.], [2., 2., 2.], [10., 0., 1.]])
        lam = np.array([1., 2., 3.])
        gain = mc_pi_gain(m, 4, lam)
        static = sim.lr_alloc(lam[None, :], 4)[0]
        np.testing.assert_allclose(gain, mc_pi_throughput(m, 4, lam) - sim.h_exact(m, static).sum(1))
        self.assertTrue(np.all(gain >= 0))

    def test_attainable_budgets_match_exhaustive_integer_plans(self):
        from design_v9 import admissible_totals, sample_total
        self.assertEqual(sample_total(94, 210, .05, 21000, .5), 10500)
        for C, delta, kap, J, bmax in [(10, .05, 100, 3, .5), (7, .17, 19, 5, .43),
                                       (210, .05, 21000, 432, .5), (10, .1, 10, 3, .2)]:
            for relay in [False, True]:
                step = 1 if relay else J
                cap = sim.sample_cap(C, delta, kap, bmax)
                brute = {}
                for total in range(step, cap + 1, step):
                    q = sim.budget(total / kap, C, delta, kap)
                    if q > 0:
                        brute[q] = total
                self.assertEqual(admissible_totals(C, delta, kap, J, relay, bmax), brute)

    def test_extreme_report_cannot_erase_underflowed_prior_tail(self):
        from scipy.special import logsumexp
        from scipy.stats import poisson, gamma
        lam = np.array([1e-20, 3.])
        A = np.array([[1e6, 4.]])
        Q = 30
        cutoff = sim.support_size(lam)
        self.assertEqual(sim.prior_tail(cutoff, lam)[0], 0.)
        self.assertTrue(np.isfinite(sim.prior_logtail_bound(cutoff, lam)[0]))
        n, cert = sim.util_alloc(A, [1, 1], 1., lam, 'poisson', 5., Q, return_certificate=True)
        # Independent posterior calculation with 3001 states: its modes are
        # far below the upper edge, even though the first is above cutoff.
        m = np.arange(3001)
        true_u = []
        for j in range(2):
            logw = poisson.logpmf(m, lam[j]) + gamma.logpdf(A[0, j], 1, scale=1 + m)
            w = np.exp(logw - logsumexp(logw))
            self.assertLess(float(w[-100:].sum()), 1e-100)
            true_u.append(w @ sim.h_matrix(3000, Q))
        true_u = np.asarray(true_u)
        static = sim.lr_alloc(lam[None, :], Q)[0]
        actual = true_u[np.arange(2), n[0]].sum()
        base = true_u[np.arange(2), static].sum()
        optimum = max(true_u[0, k] + true_u[1, Q - k] for k in range(Q + 1))
        self.assertGreater(cert['posterior_tail_bound'][0, 0], .99)
        self.assertGreaterEqual(actual, base - 1e-10)
        self.assertLessEqual(optimum - actual, cert['exact_gap_bound'][0] + 1e-10)

    def test_meaningful_budget_boundaries_and_exact_sample_ratios(self):
        from fractions import Fraction
        from design_v9 import sample_total, admissible_totals
        self.assertEqual(sim.budget(.3, 10, .10000000001, 100), 5)
        self.assertEqual(sim.budget(.3, 10, .1, 100), 6)
        self.assertEqual(sim.budget(0., 9.9999999995, .1), 9)
        self.assertEqual(sample_total(6, 10, .10000000001, 100, .5), 29)
        self.assertEqual(sim.budget(2950 / 21000, 210, .05, 21000), 170)
        self.assertEqual(sim.equal_K(3 / 7, 3, 7), 1)
        self.assertEqual(sim.budget(Fraction(3, 10) + Fraction(1, 10**20), 10, .1, 100), 5)
        # Independent rational enumeration checks genuine near-boundary deltas.
        for delta in [.1, .10000000001, .09999999999]:
            for relay in [False, True]:
                expected = {}
                for total in range(1 if relay else 3, 51, 1 if relay else 3):
                    q = int(10 * (1 - Fraction(str(delta)) - Fraction(total, 100)))
                    if q > 0:
                        expected[q] = total
                self.assertEqual(admissible_totals(10, delta, 100, 3, relay, .5), expected)

    def test_tiny_tail_stays_positive_and_unusable_evidence_returns_static(self):
        # The omitted mass remains positive under a positive unbounded prior,
        # although its representable upper bound may be the smallest subnormal.
        _, tail = sim.posterior_utilities(np.array([[1.]]), [10000], 1., [1.], 'poisson', 5., 10,
                                          return_tail=True)
        self.assertGreater(tail[0, 0], 0.)
        with np.errstate(over='ignore', invalid='ignore'):
            n, cert = sim.util_alloc(np.array([[1e308, 1e308]]), [10000, 10000], 1., [1., 2.],
                                     'poisson', 5., 10, return_certificate=True)
        np.testing.assert_array_equal(n[0], sim.lr_alloc(np.array([[1., 2.]]), 10)[0])
        self.assertTrue(cert['numerical_fallback'][0])
        self.assertTrue(np.isfinite(cert['exact_gap_bound'][0]))
        self.assertGreaterEqual(cert['exact_gap_bound'][0], 10.)

    def test_nb_rare_counts_survive_parameter_cancellation(self):
        from scipy.special import logsumexp
        lam, A, Q = np.array([1e-20, 3.]), np.array([[150., 4.]]), 10
        self.assertTrue(np.isfinite(sim.prior_logpmf(np.array([0, 1]), lam, 'nb', 1.)[0, 1]))
        # For shape one the NB prior is geometric, giving an independent
        # closed form without subtracting its success probability from one.
        m = np.arange(500)
        exact_u = []
        for j in range(2):
            logp = -np.log1p(lam[j]) + m * (np.log(lam[j]) - np.log1p(lam[j]))
            logw = logp - A[0, j] / (1 + m) - np.log1p(m)
            weights = np.exp(logw - logsumexp(logw))
            self.assertLess(weights[-50:].sum(), 1e-50)
            exact_u.append(weights @ sim.h_matrix(499, Q))
        exact_u = np.asarray(exact_u)
        n, cert = sim.util_alloc(A, [1, 1], 1., lam, 'nb', 1., Q, return_certificate=True)
        actual = exact_u[np.arange(2), n[0]].sum()
        optimum = max(exact_u[0, k] + exact_u[1, Q-k] for k in range(Q+1))
        self.assertLessEqual(optimum-actual, cert['exact_gap_bound'][0]+1e-10)
        mean = 2.4e-16
        np.testing.assert_allclose(sim.prior_tail(3, [mean], 'nb', 1.),
                                   [(mean / (1+mean))**4], rtol=1e-13, atol=0)


if __name__ == "__main__":
    unittest.main()
