import unittest

import torch

from cover.audit import coverage, mode_tv_recall, one_step_mse, spearman, wilson
from cover.planning import ACTIONS, ForkBallsTask, choose_risk_neutral, choose_risk_sensitive

T, P, D = 20, 2, 14
BRANCH_Y = {-1.0: (-1.0, -0.4, 0.2), 0.0: (-0.6, 0.0, 0.6), 1.0: (-0.2, 0.4, 1.0)}


def toy_latents(per_cell=4):
    """Two particles; particle 0 is present and ends at a known y per (action, branch)."""
    states, actions, branches = [], [], []
    for a, ys in BRANCH_Y.items():
        for e, y in zip((-1, 0, 1), ys):
            for _ in range(per_cell):
                s = torch.zeros(T, P, D)
                s[:, 0, 4] = 1.0          # presence of particle 0
                s[-1, 0, 1] = y           # final y position
                states.append(s)
                actions.append(a)
                branches.append(e)
    return torch.stack(states), torch.tensor(actions)[:, None], torch.tensor(branches)


class TestPlanning(unittest.TestCase):
    def setUp(self):
        self.task = ForkBallsTask(*toy_latents())

    def test_ground_truth_risk(self):
        t = self.task
        self.assertEqual(t.axis, 1)
        self.assertAlmostEqual(t.goal, 0.4)
        for a, p in zip(ACTIONS, (0.0, 0.0, 1 / 3)):
            self.assertAlmostEqual(t.true_pcat(a), p, places=6)
        self.assertEqual(t.dangerous_action, 1.0)
        mirror = ForkBallsTask(*toy_latents(), geometry="mirror")
        self.assertEqual(mirror.dangerous_action, -1.0)
        for a, p in zip(ACTIONS, (1 / 3, 0.0, 0.0)):
            self.assertAlmostEqual(mirror.true_pcat(a), p, places=6)

    def test_covering_samples_reject_the_dangerous_action(self):
        t = self.task
        covering = {a: t.estimate(torch.tensor(BRANCH_Y[a])) for a in ACTIONS}
        collapsed = {a: t.estimate(torch.tensor([BRANCH_Y[a][1]] * 3)) for a in ACTIONS}
        self.assertEqual(choose_risk_sensitive(covering, 0.15), 0.0)
        self.assertEqual(choose_risk_sensitive(collapsed, 0.15), 1.0)
        self.assertEqual(choose_risk_neutral(covering, 0.0), 1.0)
        self.assertTrue(t.is_safe(0.0, 0.15) and not t.is_safe(1.0, 0.15))


class TestAudit(unittest.TestCase):
    def test_coverage_and_error(self):
        x = torch.randn(10000)
        self.assertAlmostEqual(coverage(x, x), 1.0)
        self.assertEqual(coverage(torch.zeros(5), x), 0.0)
        self.assertLess(one_step_mse(torch.full((100,), float(x.mean())), x),
                        one_step_mse(x[:100], x))

    def test_mode_metrics_and_stats(self):
        centers = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        tv, recall = mode_tv_recall(centers.repeat(4, 1), centers)
        self.assertAlmostEqual(tv, 0.0, places=6)
        self.assertEqual(recall, 1.0)
        tv, recall = mode_tv_recall(centers[:1].repeat(6, 1), centers)
        self.assertAlmostEqual(tv, 2 / 3, places=6)
        self.assertAlmostEqual(recall, 1 / 3)
        self.assertAlmostEqual(spearman([1, 2, 2, 4], [10, 20, 20, 40]), 1.0)
        lo, hi = wilson(10, 10)
        self.assertTrue(0.7 < lo < hi == 1.0)


if __name__ == "__main__":
    unittest.main()
