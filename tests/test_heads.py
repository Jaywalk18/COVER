import json
import os
import tempfile
import unittest

import torch

from cover.heads import HEADS, build, load_head, save_checkpoint
from cover.training import train

CONFIGS = os.path.join(os.path.dirname(__file__), "..", "configs", "forkballs")
D, P, T, C = 14, 12, 20, 6

# Parameters of each head under its released config (decoder + all encoders).
PARAMS_M = {"cover": 11.115, "vae": 11.423, "deterministic": 10.819, "mixture": 11.500, "per_particle": 11.305}
TINY = {"dim": 32, "layers": 1, "heads": 2, "ctx": 4, "K": 3, "Tdiff": 8, "epochs": 2, "bs": 16,
        "M": 8, "eval_every": 1, "tf32": False, "seed": 0}


def config(head, **override):
    with open(os.path.join(CONFIGS, f"{head}.json")) as f:
        cfg = json.load(f)
    return {**cfg, **override}


def fake_split(n, seed):
    g = torch.Generator().manual_seed(seed)
    return {"z": torch.randn(n, T, P, 2, generator=g), "z_scale": torch.randn(n, T, P, 2, generator=g),
            "z_obj_on": torch.rand(n, T, P, 1, generator=g), "z_depth": torch.randn(n, T, P, 1, generator=g),
            "z_features": torch.randn(n, T, P, 8, generator=g),
            "action": torch.tensor([-1.0, 0.0, 1.0]).repeat(n)[:n, None],
            "e": torch.tensor([-1, 0, 1]).repeat_interleave(3).repeat(n)[:n]}


class TestHeads(unittest.TestCase):
    def test_released_capacity(self):
        for head in HEADS:
            n = sum(p.numel() for m in build(head, D, P, T, config(head)).values() for p in m.parameters())
            self.assertAlmostEqual(n / 1e6, PARAMS_M[head], places=3, msg=head)

    def test_checkpoint_round_trip_and_sampling(self):
        past = torch.randn(1, C, P, D)
        with tempfile.TemporaryDirectory() as tmp:
            for head in HEADS:
                cfg = config(head, **TINY)
                path = os.path.join(tmp, f"{head}.pth")
                save_checkpoint(path, head, build(head, D, P, T, cfg), cfg)
                model = load_head(path)
                self.assertEqual(model.kind, head)
                x = model.sample(past, 1.0, 5)
                self.assertEqual(tuple(x.shape), (5, T, P, D))
                self.assertTrue(torch.equal(x[:, :C], past.expand(5, -1, -1, -1)), head)

    def test_deterministic_head_has_no_spread(self):
        cfg = config("deterministic", **TINY)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "det.pth")
            save_checkpoint(path, "deterministic", build("deterministic", D, P, T, cfg), cfg)
            x = load_head(path).sample(torch.randn(1, C, P, D), 0.0, 4)
        self.assertEqual(float(x.std(0).max()), 0.0)

    def test_smoke_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data")
            os.makedirs(data)
            torch.save(fake_split(48, 0), os.path.join(data, "train.pt"))
            torch.save(fake_split(24, 1), os.path.join(data, "val.pt"))
            for head in HEADS:
                out = os.path.join(tmp, head)
                train(head, data, out, config(head, **TINY), device="cpu")
                self.assertEqual(load_head(os.path.join(out, "checkpoint.pth")).kind, head)


if __name__ == "__main__":
    unittest.main()
