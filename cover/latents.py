"""Frozen particle latents: tensor layout, loading, and read-out.

A latent split is a ``torch.save``-d dict produced by
``scripts/encode_forkballs.py``. Per-particle attributes are concatenated into
one state tensor of shape ``[N, T, n_particles, D]``; ``action`` has shape
``[N, 1]`` and ``e`` holds the hidden branch label of every trajectory.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LatentSpec:
    """Which particle attributes form the state, and where to read it out."""

    attrs: tuple        # per-particle attributes, concatenated in this order
    obj_on_index: int   # feature index of the presence value used to pick a particle
    pos_dims: int       # leading features that hold the particle position
    branches: tuple     # hidden branch labels stored under "e"
    context: int = 6    # observed past frames
    horizon: int = 20   # total frames (past + future)


# 2D DLP particles: z(2) | z_scale(2) | z_obj_on(1) | z_depth(1) | z_features(8) -> D = 14.
FORKBALLS = LatentSpec(
    attrs=("z", "z_scale", "z_obj_on", "z_depth", "z_features"),
    obj_on_index=4,
    pos_dims=2,
    branches=(-1, 0, 1),
)


def load_split(path, spec=FORKBALLS):
    """Return ``(states [N,T,P,D], actions [N,1], branches [N])`` from a split file."""
    d = torch.load(path, weights_only=True)
    states = torch.cat([d[a].float() for a in spec.attrs], -1)
    return states, d["action"].float(), d["e"]


def clamp_past(x, past):
    """Overwrite the first ``past.shape[1]`` frames of ``x`` with the observed past."""
    x = x.clone()
    x[:, :past.shape[1]] = past
    return x


def active_end(x, spec=FORKBALLS):
    """Final-frame position of the most present particle, shape ``[B, pos_dims]``."""
    last = x[:, -1]
    idx = last[:, :, spec.obj_on_index].argmax(1)
    return last[torch.arange(x.shape[0], device=x.device), idx, :spec.pos_dims]
