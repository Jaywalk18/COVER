"""ForkBalls: synthetic scenes whose future distribution is known in closed form.

A single ball moves in a straight line. At a known fork frame it is deflected
into one of several directions. Because the past frames are identical across
branches, the future given the past is a discrete mixture whose mode centres
are analytic, so coverage of the true futures can be measured exactly.

``ActionForkBalls`` is the controlled planning scene of the paper: a discrete
action ``a`` in {-1, 0, +1} shifts the deflection by ``a * theta_a`` and a hidden
environment branch ``e`` in {-1, 0, +1} adds ``e * theta_e``. Every action
therefore induces three equiprobable futures from the same past.

Coordinates: images are ``IMG x IMG``; positions are stored as ``(x, y)`` with
``y`` pointing down.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

IMG = 64
RADIUS = 4.0
T = 20                 # total frames
C = 6                  # observed past frames (indices 0..C-1)
T_FORK = C - 1         # last shared frame; every future frame diverges
THETA = 30.0           # deflection half-spread of the action-free scene (deg)
START = np.array([32.0, 50.0])
V0 = np.array([0.0, -2.0])                         # initial velocity (moving up)
COLOR = np.array([0.2, 0.85, 1.0], np.float32)     # cyan ball
BG = 0.0

ACTIONS = (-1.0, 0.0, 1.0)
BRANCHES = (-1, 0, 1)
THETA_A = 26.0         # action authority (deg)
THETA_E = 30.0         # hidden environment disturbance (deg)


def _rot(v, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]], np.float32)


def positions(vb, t_fork=T_FORK, steps=T, start=START, v0=V0):
    """Positions ``[steps, 2]``: velocity ``v0`` until ``t_fork``, ``vb`` afterwards."""
    pos = np.zeros((steps, 2), np.float32)
    p = start.astype(np.float32).copy()
    for t in range(steps):
        pos[t] = p
        p = p + (v0 if t < t_fork else vb)
    return pos


def render(pos, img=IMG, radius=RADIUS, color=COLOR, bg=BG):
    """Positions ``[T, 2]`` -> images ``[T, 3, img, img]`` in [0, 1] (filled disks)."""
    out = np.full((len(pos), 3, img, img), bg, np.float32)
    yy, xx = np.mgrid[0:img, 0:img]
    for t, (x, y) in enumerate(pos):
        m = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
        for c in range(3):
            out[t, c][m] = color[c]
    return out


def branch_velocities(K=2, v0=V0, theta=THETA):
    """K post-fork velocities forming a symmetric fan of total spread ``2 * theta``."""
    if K == 2:
        return [_rot(v0, +theta), _rot(v0, -theta)]
    return [_rot(v0, a) for a in np.linspace(-theta, theta, K)]


def analytic_centers(frame=T - 1, K=2):
    """Closed-form ball centre of every branch at ``frame``, shape ``[K, 2]``."""
    return np.stack([positions(v, steps=frame + 1)[frame] for v in branch_velocities(K)])


class ForkBalls(Dataset):
    """Action-free K-way scene. Items: ``(imgs [T,3,H,W], pos [T,1,2], branch)``."""

    def __init__(self, n=2000, K=2, seed=0, jitter_deg=2.0, jitter_speed=0.05):
        self.n, self.K, self.seed = n, K, seed
        self.jitter_deg, self.jitter_speed = jitter_deg, jitter_speed

    def __len__(self):
        return self.n

    def branch(self, idx):
        return int(np.random.default_rng(self.seed * 1_000_003 + idx).integers(self.K))

    def __getitem__(self, idx):
        b = self.branch(idx)
        rng = np.random.default_rng(self.seed * 1_000_003 + idx + 7)
        vb = branch_velocities(self.K)[b]
        if self.jitter_deg or self.jitter_speed:
            vb = _rot(vb, rng.normal(0, self.jitter_deg)) * (1.0 + rng.normal(0, self.jitter_speed))
        pos = positions(vb)
        return torch.from_numpy(render(pos)), torch.from_numpy(pos)[:, None, :], b


class ForkBallsImage(Dataset):
    """Single frames for training the particle encoder. Items: ``(img [3,H,W], idx)``.

    Frames come from random (branch, time step) pairs with small jitter and a
    random ball colour for appearance variety.
    """

    def __init__(self, n=40_000, K=2, seed=0, jitter_deg=2.0, jitter_speed=0.05,
                 randomize_color=True, cache=False):
        self.n, self.K, self.seed = n, K, seed
        self.jitter_deg, self.jitter_speed = jitter_deg, jitter_speed
        self.randomize_color = randomize_color
        self.frames = torch.stack([self._frame(i) for i in range(n)]) if cache else None

    def __len__(self):
        return self.n

    def _frame(self, idx):
        rng = np.random.default_rng(self.seed * 7919 + idx)
        vb = branch_velocities(self.K)[int(rng.integers(self.K))]
        vb = _rot(vb, rng.normal(0, self.jitter_deg)) * (1.0 + rng.normal(0, self.jitter_speed))
        pos = positions(vb)
        t = int(rng.integers(len(pos)))
        color = rng.uniform(0.35, 1.0, 3).astype(np.float32) if self.randomize_color else COLOR
        return torch.from_numpy(render(pos[t:t + 1], color=color)[0])

    def __getitem__(self, idx):
        img = self.frames[idx] if self.frames is not None else self._frame(idx)
        return img, idx


def deflection(a, e, theta_a=THETA_A, theta_e=THETA_E):
    """Post-fork deflection (deg) for action ``a`` and hidden branch ``e``."""
    return a * theta_a + e * theta_e


class ActionForkBalls(Dataset):
    """Controlled planning scene. Items: ``(imgs, pos [T,1,2], action [1], branch)``.

    The action and the hidden branch are drawn uniformly per trajectory, so the
    past frames carry no information about either.
    """

    def __init__(self, n=12000, seed=0, jitter_deg=2.0, jitter_speed=0.05,
                 theta_a=THETA_A, theta_e=THETA_E):
        self.n, self.seed = n, seed
        self.jitter_deg, self.jitter_speed = jitter_deg, jitter_speed
        self.theta_a, self.theta_e = theta_a, theta_e

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed * 1_000_003 + idx)
        a = float(ACTIONS[int(rng.integers(len(ACTIONS)))])
        e = BRANCHES[int(rng.integers(len(BRANCHES)))]
        vb = _rot(V0, deflection(a, e, self.theta_a, self.theta_e))
        if self.jitter_deg or self.jitter_speed:
            vb = _rot(vb, rng.normal(0, self.jitter_deg)) * (1.0 + rng.normal(0, self.jitter_speed))
        pos = positions(vb)
        return (torch.from_numpy(render(pos)), torch.from_numpy(pos)[:, None, :],
                torch.tensor([a], dtype=torch.float32), e)
