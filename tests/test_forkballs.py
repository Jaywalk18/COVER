import unittest

import numpy as np
import torch

from cover.forkballs import (ACTIONS, BRANCHES, C, IMG, T, ActionForkBalls, ForkBalls,
                             ForkBallsImage, analytic_centers)


class TestForkBalls(unittest.TestCase):
    def test_action_scene_items(self):
        imgs, pos, a, e = ActionForkBalls(n=8, seed=1)[3]
        self.assertEqual(tuple(imgs.shape), (T, 3, IMG, IMG))
        self.assertEqual(tuple(pos.shape), (T, 1, 2))
        self.assertIn(float(a), ACTIONS)
        self.assertIn(e, BRANCHES)
        self.assertGreaterEqual(float(imgs.min()), 0.0)
        self.assertLessEqual(float(imgs.max()), 1.0)

    def test_deterministic_by_seed(self):
        x, y = ActionForkBalls(n=4, seed=0)[2], ActionForkBalls(n=4, seed=0)[2]
        self.assertTrue(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]))

    def test_shared_past_and_divergent_future(self):
        ds = ActionForkBalls(n=200, seed=0, jitter_deg=0.0, jitter_speed=0.0)
        items = [ds[i] for i in range(len(ds))]
        pasts = torch.stack([p[:C] for _, p, _, _ in items])
        self.assertTrue(torch.allclose(pasts, pasts[:1].expand_as(pasts)))
        ends = {(float(a), e): p[-1, 0] for _, p, a, e in items}
        self.assertEqual(len(ends), len(ACTIONS) * len(BRANCHES))
        for a in ACTIONS:
            pts = torch.stack([ends[(a, e)] for e in BRANCHES])
            self.assertGreater(float(torch.pdist(pts).min()), 10.0)

    def test_action_free_scene(self):
        centers = analytic_centers(K=2)
        self.assertAlmostEqual(centers[0, 1], centers[1, 1], places=4)
        self.assertAlmostEqual(centers[0, 0] - 32.0, 32.0 - centers[1, 0], places=4)
        imgs, pos, b = ForkBalls(n=4, K=3)[0]
        self.assertEqual(tuple(imgs.shape), (T, 3, IMG, IMG))
        self.assertIn(b, range(3))
        self.assertEqual(tuple(ForkBallsImage(n=4)[1][0].shape), (3, IMG, IMG))


if __name__ == "__main__":
    unittest.main()
