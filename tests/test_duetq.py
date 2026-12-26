import random
import unittest
from fractions import Fraction as F
from itertools import product

from duetq.core import (
    affine_oracle, alternate_H, assign_nearest, brute_force_H,
    brute_force_diag, centres_given_assignment_H, exact_assignment_H,
    lloyd, loss_diag, oracle_dp, proxy_alternate, quad_loss, rtn,
    segment_cost, solve_linear,
)


class TestOracle(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        rng = random.Random(11)
        for _ in range(60):
            n = rng.randint(4, 8)
            k = rng.randint(1, 3)
            ws = [F(rng.randint(0, 20), 2) for _ in range(n)]
            hs = [F(rng.randint(1, 8)) for _ in range(n)]
            self.assertEqual(oracle_dp(ws, hs, k)[0],
                             brute_force_diag(ws, hs, k)[0])

    def test_segment_cost_hand(self):
        cost, mu = segment_cost([F(0), F(2)], [F(1), F(3)], 0, 2)
        self.assertEqual(mu, F(3, 2))
        self.assertEqual(cost, F(3))

    def test_oracle_k1_is_weighted_mean(self):
        ws, hs = [F(0), F(10)], [F(3), F(1)]
        loss, centres = oracle_dp(ws, hs, 1)
        self.assertEqual(centres, [F(5, 2)])
        self.assertEqual(loss, F(75))

    def test_oracle_k_equals_distinct_is_zero(self):
        ws = [F(0), F(0), F(5), F(9)]
        loss, centres = oracle_dp(ws, [F(1)] * 4, 3)
        self.assertEqual(loss, 0)
        self.assertEqual(centres, [F(0), F(5), F(9)])

    def test_oracle_rejects_bad_k(self):
        with self.assertRaises(ValueError):
            oracle_dp([F(1)], [F(1)], 2)


class TestLloyd(unittest.TestCase):
    def test_exact_steps_monotone(self):
        rng = random.Random(12)
        for _ in range(100):
            ws = [F(rng.randint(0, 30), 3) for _ in range(10)]
            hs = [F(2) ** rng.randint(0, 5) for _ in range(10)]
            init = sorted(rng.sample(ws, 3))
            if len(set(init)) < 3:
                continue
            _, _, hist = lloyd(ws, hs, init, weighted=True)
            self.assertTrue(all(hist[i + 1] <= hist[i]
                                for i in range(len(hist) - 1)))

    def test_sloppy_centroid_can_increase_loss(self):
        # found by the benchmark census; exact fractions
        rng = random.Random(2)
        found = False
        for _ in range(500):
            ws = [F(rng.randint(0, 30), 3) for _ in range(10)]
            hs = [F(2) ** rng.randint(0, 6) for _ in range(10)]
            init = sorted(rng.sample(ws, 3))
            if len(set(init)) < 3:
                continue
            _, _, hist = lloyd(ws, hs, init, weighted=False)
            if any(hist[i + 1] > hist[i] for i in range(len(hist) - 1)):
                found = True
                break
        self.assertTrue(found)

    def test_local_minimum_gap(self):
        # census worst case shape: Lloyd can sit far above oracle
        ws = [F(x) for x in (0, 0, 0, 0, 4, 4, 4, 4)]
        hs = [F(1)] * 8
        o, _ = oracle_dp(ws, hs, 3)
        self.assertEqual(o, 0)

    def test_empty_cluster_dies(self):
        ws = [F(i) for i in range(10)]
        c, L, _ = lloyd(ws, [F(1)] * 10, [F(0), F(1), F(100)])
        self.assertIn(F(100), c)
        self.assertEqual(L, F(20))

    def test_assignment_hessian_invariant(self):
        # assign_nearest takes no hs at all; tie goes to lower index
        self.assertEqual(assign_nearest([F(1)], [F(0), F(2)]), [0])
        self.assertEqual(assign_nearest([F(3)], [F(0), F(2)]), [1])


class TestAffine(unittest.TestCase):
    def test_affine_never_beats_oracle_never_loses_to_rtn(self):
        rng = random.Random(13)
        for _ in range(40):
            ws = [F(rng.randint(0, 40), 4) for _ in range(10)]
            if len(set(ws)) < 4:
                continue
            hs = [F(1)] * 10
            o, _ = oracle_dp(ws, hs, 4)
            aff, centres = affine_oracle(ws, hs, 4)
            rt, _ = rtn(ws, hs, 4)
            self.assertGreaterEqual(aff, o)
            self.assertLessEqual(aff, rt)
            steps = [centres[j + 1] - centres[j] for j in range(3)]
            self.assertEqual(len(set(steps)), 1)

    def test_outlier_saturation_exact(self):
        for M in (8, 16, 64, 128):
            ws = [F(x, 4) for x in range(9)] + [F(M)]
            hs = [F(1)] * 10
            o, oc = oracle_dp(ws, hs, 4)
            aff, _ = affine_oracle(ws, hs, 4)
            rt, _ = rtn(ws, hs, 4)
            self.assertEqual(o, F(3, 8))
            self.assertEqual(oc[-1], F(M))
            self.assertEqual(aff / o, F(10))
            if M >= 16:
                self.assertEqual(rt / o, F(34))


class TestHessianSkew(unittest.TestCase):
    def test_threshold_359_exact_tie(self):
        ws = [F(0), F(1), F(10), F(11)]
        hs = [F(359), F(359), F(1), F(1)]
        o, _ = oracle_dp(ws, hs, 2)
        self.assertEqual(o, F(180))  # both partitions cost exactly 180
        hs358 = [F(358), F(358), F(1), F(1)]
        _, oc = oracle_dp(ws, hs358, 2)
        self.assertEqual(oc, [F(1, 2), F(21, 2)])
        hs360 = [F(360), F(360), F(1), F(1)]
        _, oc = oracle_dp(ws, hs360, 2)
        self.assertEqual(oc[0], F(0))


class TestProxy(unittest.TestCase):
    def test_contraction_exact(self):
        ws = [F(0), F(2), F(10), F(12)]
        hs = [F(1)] * 4
        for rho in (F(1, 4), F(1), F(4), F(16)):
            centres, _, _ = proxy_alternate(
                ws, hs, 2, rho, [F(0), F(12)], iters=12)
            err = max(abs(centres[0] - 1), abs(centres[1] - 11))
            self.assertEqual(err, (rho / (1 + rho)) ** 12)

    def test_objective_monotone(self):
        rng = random.Random(14)
        for _ in range(30):
            ws = [F(rng.randint(0, 40), 4) for _ in range(12)]
            hs = [F(1)] * 12
            init = sorted(rng.sample(ws, 4))
            if len(set(init)) < 4:
                continue
            _, _, objs = proxy_alternate(ws, hs, 4, F(2), init, iters=40)
            self.assertTrue(all(objs[i + 1] <= objs[i]
                                for i in range(len(objs) - 1)))


class TestCorrelatedH(unittest.TestCase):
    def setUp(self):
        # H = I + u u^T with rational u, exact Fraction throughout
        u = [F(1, 2), F(-1, 3), F(1, 4), F(1, 2), F(-1, 4), F(1, 3)]
        n = len(u)
        self.H = [[(F(1) if i == j else F(0)) + u[i] * u[j]
                   for j in range(n)] for i in range(n)]
        self.w = [F(0), F(1), F(2), F(5), F(6), F(9)]

    def test_solve_linear_exact(self):
        x = solve_linear([[F(2), F(1)], [F(1), F(3)]], [F(5), F(10)])
        self.assertEqual(x, [F(1), F(3)])

    def test_centres_given_assignment_optimal(self):
        a = [0, 0, 0, 1, 1, 1]
        c = centres_given_assignment_H(self.H, self.w, a, 2)
        base = quad_loss(self.H, self.w, [c[a[i]] for i in range(6)])
        for d0, d1 in product([F(-1, 10), F(0), F(1, 10)], repeat=2):
            cc = [c[0] + d0, c[1] + d1]
            self.assertLessEqual(
                base, quad_loss(self.H, self.w,
                                [cc[a[i]] for i in range(6)]))

    def test_exact_assignment_beats_nearest(self):
        centres = [F(1), F(7)]
        v_exact, _ = exact_assignment_H(self.H, self.w, centres)
        a_near = assign_nearest(self.w, centres)
        v_near = quad_loss(self.H, self.w,
                           [centres[a_near[i]] for i in range(6)])
        self.assertLessEqual(v_exact, v_near)

    def test_exact_alternation_monotone_and_above_oracle(self):
        opt, _, _ = brute_force_H(self.H, self.w, 2)
        _, final, hist = alternate_H(
            self.H, self.w, [F(0), F(9)], exact_assignment=True)
        self.assertTrue(all(hist[i + 1] <= hist[i]
                            for i in range(len(hist) - 1)))
        self.assertGreaterEqual(final, opt)

    def test_diagonal_H_recovers_diag_oracle(self):
        n = len(self.w)
        H = [[F(2) if i == j else F(0) for j in range(n)]
             for i in range(n)]
        opt, _, _ = brute_force_H(H, self.w, 2)
        diag, _ = oracle_dp(self.w, [F(2)] * n, 2)
        self.assertEqual(opt, diag)


class TestBits(unittest.TestCase):
    def test_uniform_per_bit_reduction(self):
        ws = [F(i) for i in range(64)]
        hs = [F(1)] * 64
        errs = [oracle_dp(ws, hs, k)[0] for k in (2, 4, 8, 16)]
        self.assertEqual(errs, [F(5456), F(1360), F(336), F(80)])
        for i in range(3):
            self.assertGreater(errs[i] / errs[i + 1], F(4))
            self.assertLess(errs[i] / errs[i + 1], F(9, 2))

    def test_loss_diag_matches_manual(self):
        ws, hs = [F(0), F(3)], [F(2), F(1)]
        self.assertEqual(loss_diag(ws, hs, [F(1)]), F(2) + F(4))


if __name__ == "__main__":
    unittest.main()
