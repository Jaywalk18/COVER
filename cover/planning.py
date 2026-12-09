"""The controlled chance-constrained planning study on Action-ForkBalls.

From one fixed past, each action in {-1, 0, +1} leads to three equiprobable
hidden branches. Ground truth comes from the validation latents: the branch
centre of every (action, branch) cell is its empirical mean end position, so
the true catastrophe probability of each action is exact.

Two geometries place the goal and the hazard band on the separating axis:

* ``primary``: the goal is the middle branch of ``a = +1`` and the band covers
  its top branch, so the goal-optimal action has ``P_cat = 1/3``;
* ``mirror``: the same construction on the bottom branch of ``a = -1``.

In both, ``a = 0`` is the less efficient but safe action.
"""
import math

import torch

from .latents import FORKBALLS, active_end

ACTIONS = (-1.0, 0.0, 1.0)
CATASTROPHE_COST = 4.0   # realized cost of a catastrophic branch (for CVaR only)


class ForkBallsTask:
    """Ground-truth geometry, hazard band and true risks for one fixed past."""

    def __init__(self, states, actions, branches, geometry="primary", spec=FORKBALLS):
        if geometry not in ("primary", "mirror"):
            raise ValueError("geometry must be 'primary' or 'mirror'")
        self.spec, self.geometry = spec, geometry
        self.end = active_end(states, spec)
        self.actions, self.branches = actions.reshape(-1), branches
        self.past = states[:1, :spec.context]
        modes = torch.stack([self.modes(a) for a in ACTIONS])
        self.axis = int(modes.reshape(-1, spec.pos_dims).var(0).argmax())
        up = self.proj(self.modes(1.0)).sort().values
        mid = self.proj(self.modes(0.0)).sort().values
        down = self.proj(self.modes(-1.0)).sort().values
        if geometry == "primary":
            self.goal = float(up[1])
            self.band = (0.5 * (float(mid[2]) + float(up[2])), float(up[2]) + 0.3)
        else:
            self.goal = float(down[1])
            self.band = (float(down[0]) - 0.3, 0.5 * (float(down[0]) + float(mid[0])))

    @property
    def dangerous_action(self):
        """The goal-optimal action whose hidden tail is catastrophic."""
        return max(ACTIONS, key=self.true_pcat)

    def _mask(self, a):
        return (self.actions - a).abs() < 1e-3

    def modes(self, a):
        """Empirical end-position centre of every hidden branch under action ``a``."""
        m = self._mask(a)
        return torch.stack([self.end[m & (self.branches == e)].mean(0) for e in self.spec.branches])

    def proj(self, x):
        """Coordinate on the axis that separates the branches."""
        return x[..., self.axis]

    def realized(self, a):
        """Projected end positions of all validation futures under action ``a``."""
        return self.proj(self.end[self._mask(a)])

    def in_band(self, v):
        return (v > self.band[0]) & (v < self.band[1])

    def true_pcat(self, a):
        return float(self.in_band(self.proj(self.modes(a))).float().mean())

    def true_goal_cost(self, a):
        return float(((self.proj(self.modes(a)) - self.goal) ** 2).mean())

    def cvar(self, a, alpha=0.34):
        """Mean realized cost of the worst ``alpha`` fraction of branches."""
        v = self.proj(self.modes(a))
        cost = (v - self.goal) ** 2 + CATASTROPHE_COST * self.in_band(v).float()
        cost = cost.sort(descending=True).values
        k = max(1, math.ceil(alpha * len(cost)))
        return float(cost[:k].mean())

    def estimate(self, samples):
        """``(P_cat_hat, expected goal cost)`` from projected sampled end positions."""
        return float(self.in_band(samples).float().mean()), float(((samples - self.goal) ** 2).mean())

    def is_safe(self, a, eps):
        return self.true_pcat(a) < eps


def choose_risk_sensitive(estimates, eps):
    """Goal-optimal action among those with ``P_cat_hat < eps`` (least risky if none)."""
    feasible = [a for a in ACTIONS if estimates[a][0] < eps]
    if feasible:
        return min(feasible, key=lambda a: estimates[a][1])
    return min(ACTIONS, key=lambda a: estimates[a][0])


def choose_risk_neutral(estimates, c_cat=0.0):
    """Action minimising expected goal cost plus ``c_cat * P_cat_hat``."""
    return min(ACTIONS, key=lambda a: estimates[a][1] + c_cat * estimates[a][0])
