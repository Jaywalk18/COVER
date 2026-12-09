"""Deterministic head: the same backbone with no latent and no sampling.

It regresses the conditional mean of the future, so its prediction error is low
and its coverage is zero by construction.
"""
import torch
import torch.nn as nn

from .diffusion import transformer


class DeterministicDecoder(nn.Module):
    def __init__(self, D, n_kp, T, dim=384, layers=6, heads=8):
        super().__init__()
        self.D, self.n_kp, self.T = D, n_kp, T
        self.inp = nn.Linear(D, dim)
        self.t_emb = nn.Parameter(torch.randn(T, dim) * .02)
        self.p_emb = nn.Parameter(torch.randn(n_kp, dim) * .02)
        self.act = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.tr = transformer(dim, layers, heads)
        self.out = nn.Linear(dim, D)

    def forward(self, x, a):
        B = x.shape[0]
        h = self.inp(x) + self.t_emb[None, :, None] + self.p_emb[None, None] + self.act(a)[:, None, None]
        h = self.tr(h.reshape(B, self.T * self.n_kp, -1))
        return self.out(h).reshape(B, self.T, self.n_kp, self.D)
