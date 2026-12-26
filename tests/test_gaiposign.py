import itertools
import math
import unittest
from fractions import Fraction as F

from gaiposign.core import (
    TYPES, advantages, census, census_by_passrate, centred, combined_signs,
    direct_threshold, expected_abs_verifier_advantage,
    expected_advantage_by_type, homogeneous_probability, indep_sign,
    indep_threshold_sq, inversion_probability_direct, noise_amplification,
    normalised_verifier, sign, train_dynamics, variance,
    verifier_advantages, worst_norm_pref_sq,
)

GRID5 = [F(i, 4) for i in range(5)]
GRID3 = [F(0), F(1, 2), F(1)]


class TestAdvantages(unittest.TestCase):
    def test_centred_sums_to_zero(self):
        for method in ("verifier", "direct", "gaipo", "gaipo_naive", "soft"):
            adv = advantages([1, 1, 0, 1], [F(0), F(1, 2), F(1), F(1, 4)],
                             method, F(1))
            if method in ("verifier", "direct"):
                self.assertEqual(sum(adv), 0)
        # Sign-preserving corrections break the zero-sum property:
        # clipping/scaling is not a centred reward any more.
        soft = advantages([1, 1, 0, 1], [F(0), F(1, 2), F(1), F(1, 4)],
                          "soft", F(1))
        self.assertNotEqual(sum(soft), 0)

    def test_direct_inversion_example(self):
        # 3 of 4 pass; the ugly pass has verifier advantage +1/4 but
        # preference deficit 3/4, so lambda=1 flips it negative.
        adv = advantages([1, 1, 1, 0], [F(0), F(1), F(1), F(1)],
                         "direct", F(1))
        self.assertEqual(adv[0], F(-1, 2))

    def test_direct_safe_lambda(self):
        # lambda <= 1/(G-1) can never invert: min |A_v| = 1/G,
        # max |A_p| = (G-1)/G for p in [0, 1].
        c = census(4, GRID5, "direct", F(1, 4))
        self.assertEqual(c["inversions"], 0)
        c = census(8, [F(0), F(1)], "direct", F(1, 8))
        self.assertEqual(c["inversions"], 0)

    def test_indep_safe_lambda_same_threshold(self):
        c = census(4, GRID5, "indep", F(1, 4))
        self.assertEqual(c["inversions"], 0)
        c = census(8, [F(0), F(1)], "indep", F(1, 8))
        self.assertEqual(c["inversions"], 0)

    def test_gaipo_never_inverts_or_creates(self):
        for method in ("gaipo", "gaipo_naive", "soft"):
            for lam in (F(1, 4), F(1), F(4)):
                c = census(4, GRID5, method, lam)
                self.assertEqual(c["inversions"], 0, (method, lam))
                self.assertEqual(c["zeroed"], 0, (method, lam))
                self.assertEqual(c["created_signs"], 0, (method, lam))

    def test_homogeneous_groups_preference_creates_signs(self):
        c = census(4, GRID5, "direct", F(1))
        self.assertEqual(c["homogeneous_groups"], 1250)
        self.assertGreater(c["created_signs"], 0)
        # exactly the rollouts whose preference differs from the mean
        self.assertEqual(c["created_signs"], 4672)

    def test_census_counts_g4(self):
        c = census(4, GRID5, "direct", F(1))
        self.assertEqual((c["groups"], c["rollouts"], c["nonzero_v"]),
                         (10000, 40000, 35000))
        self.assertEqual(c["inversions"], 3600)
        c = census(4, GRID5, "indep", F(1))
        self.assertEqual(c["inversions"], 7104)

    def test_inversion_asymmetry_by_passrate(self):
        by = census_by_passrate(4, GRID5, "direct", F(1))
        self.assertEqual(by[1]["pass_inversions"], 0)
        self.assertEqual(by[3]["fail_inversions"], 0)
        self.assertEqual(by[3]["pass_inversions"], by[1]["fail_inversions"])
        self.assertGreater(by[3]["pass_inversions"], by[2]["pass_inversions"])

    def test_indep_inversions_only_extreme_k_at_half(self):
        by = census_by_passrate(4, GRID5, "indep", F(1, 2))
        self.assertEqual(by[2]["pass_inversions"], 0)
        self.assertEqual(by[2]["fail_inversions"], 0)
        self.assertGreater(by[3]["pass_inversions"], 0)

    def test_indep_sign_exact_vs_float(self):
        for v in itertools.product((0, 1), repeat=4):
            av = centred([F(x) for x in v])
            vv = variance([F(x) for x in v])
            for p in itertools.product(GRID3, repeat=4):
                ap = centred(list(p))
                vp = variance(list(p))
                exact = [indep_sign(a, vv, b, vp, F(1, 2))
                         for a, b in zip(av, ap)]
                approx = advantages(v, p, "indep", F(1, 2))
                for e, a in zip(exact, approx):
                    if abs(a) > 1e-9:
                        self.assertEqual(e, sign(a))

    def test_fast_census_matches_slow_signs(self):
        # census uses an integer fast path for direct/indep; recount a
        # smaller space through combined_signs and compare.
        for method in ("direct", "indep"):
            slow_inv = slow_zero = 0
            for v in itertools.product((0, 1), repeat=4):
                av = centred([F(x) for x in v])
                for p in itertools.product(GRID3, repeat=4):
                    cs = combined_signs(v, p, method, F(1, 2))
                    for i in range(4):
                        if av[i] != 0:
                            if cs[i] == 0:
                                slow_zero += 1
                            elif cs[i] != sign(av[i]):
                                slow_inv += 1
            c = census(4, GRID3, method, F(1, 2))
            self.assertEqual(c["inversions"], slow_inv)
            self.assertEqual(c["zeroed"], slow_zero)


class TestClosedForms(unittest.TestCase):
    def test_verifier_advantages(self):
        self.assertEqual(verifier_advantages(8, 7), (F(1, 8), F(-7, 8)))
        self.assertEqual(verifier_advantages(8, 1), (F(7, 8), F(-1, 8)))

    def test_normalised_verifier_shrinks_for_passes(self):
        p1, f1 = normalised_verifier(8, 1)
        p7, f7 = normalised_verifier(8, 7)
        self.assertAlmostEqual(p1, math.sqrt(7))
        self.assertAlmostEqual(p7, 1 / math.sqrt(7))
        self.assertAlmostEqual(f1, -1 / math.sqrt(7))
        self.assertAlmostEqual(f7, -math.sqrt(7))

    def test_direct_threshold(self):
        # k=7 of 8, preference deficit 7/8: lambda > 1/7 inverts the pass.
        t_pass, t_fail = direct_threshold(8, 7, F(7, 8))
        self.assertEqual(t_pass, F(1, 7))
        self.assertEqual(t_fail, F(1))

    def test_indep_threshold_matches_direct_at_worst_case(self):
        # Worst normalised preference is sqrt(G-1); both methods share
        # the safety threshold lambda <= 1/(G-1).
        self.assertEqual(worst_norm_pref_sq(8), 7)
        t2_pass, _ = indep_threshold_sq(8, 7, worst_norm_pref_sq(8))
        self.assertEqual(t2_pass, F(1, 49))

    def test_homogeneous_probability(self):
        self.assertEqual(homogeneous_probability(8, F(1, 2)), F(1, 128))
        self.assertGreater(homogeneous_probability(8, F(9, 10)), F(2, 5))

    def test_expected_abs_advantage(self):
        self.assertEqual(expected_abs_verifier_advantage(8, F(1, 2)), F(1, 2))
        self.assertEqual(expected_abs_verifier_advantage(8, F(9, 10)),
                         F(9, 50))

    def test_inversion_probability_direct_exact(self):
        # p uniform on {0, 1}: at k=3 of 4, lambda=1, a pass is inverted
        # iff its own p=0 and at least two others have p=1 (deficit > 1/4)
        # -- enumerated exactly by the function; check symmetry k <-> G-k.
        dist = [(F(0), F(1, 2)), (F(1), F(1, 2))]
        pp, pf = inversion_probability_direct(4, 3, F(1), dist)
        qp, qf = inversion_probability_direct(4, 1, F(1), dist)
        self.assertEqual(pp, qf)
        self.assertEqual(pf, qp)
        self.assertEqual(pf, 0)
        self.assertGreater(pp, 0)

    def test_noise_amplification(self):
        direct_max, indep_sq = noise_amplification(8, F(1, 100))
        self.assertEqual(direct_max, F(7, 400))
        self.assertEqual(indep_sq, 7)  # independent of eps


class TestDynamics(unittest.TestCase):
    def test_expected_advantage_uniform(self):
        ea = expected_advantage_by_type([0.25] * 4, 8, "direct", F(1))
        self.assertAlmostEqual(ea[0], 0.875)
        self.assertAlmostEqual(ea[1], 0.0)   # correct+ugly: exact tie
        self.assertAlmostEqual(ea[2], 0.0)   # wrong+pretty: exact tie
        self.assertAlmostEqual(ea[3], -0.875)

    def test_expected_advantage_high_pass_rate(self):
        probs = [0.45, 0.45, 0.05, 0.05]
        direct = expected_advantage_by_type(probs, 8, "direct", F(1))
        gaipo = expected_advantage_by_type(probs, 8, "gaipo", F(1))
        self.assertLess(direct[1], 0)     # correct+ugly punished on average
        self.assertGreater(gaipo[1], 0)   # sign preserved in expectation
        self.assertLess(gaipo[2], 0)

    def test_naive_scaling_punishes_preferred_failure_more(self):
        probs = [0.1, 0.7, 0.1, 0.1]
        naive = expected_advantage_by_type(probs, 8, "gaipo_naive", F(1))
        gaipo = expected_advantage_by_type(probs, 8, "gaipo", F(1))
        self.assertLess(naive[2], naive[3])   # wrong+pretty < wrong+ugly
        self.assertGreater(gaipo[2], gaipo[3])

    def test_dynamics_gaipo_learns_preference_slowly_from_ugly(self):
        init = [0, 2, 0, 0]  # correct+ugly dominant
        direct = train_dynamics("direct", F(1), G=8, steps=80, lr=0.5,
                                init=init)
        gaipo = train_dynamics("gaipo", F(1), G=8, steps=80, lr=0.5,
                               init=init)
        self.assertGreater(direct[-1][1], 0.9)
        self.assertLess(gaipo[-1][1], gaipo[0][1])
        self.assertGreater(gaipo[-1][0], 0.9)  # pass rate still learned

    def test_types_well_formed(self):
        self.assertEqual(len(TYPES), 4)
        self.assertEqual([t[1] for t in TYPES], [1, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
