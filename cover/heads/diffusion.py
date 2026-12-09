"""COVER head: action-conditioned conditional diffusion over particle futures.

The denoiser sees the whole clip ``[B, T, P, D]`` as ``T * P`` tokens, the past
frames are inpainted (clamped) at every step, and only future frames enter the
loss. Training uses epsilon prediction with min-SNR-gamma weighting on a
cosine schedule; sampling is plain ancestral DDPM.
"""
import math

import torch
import torch.nn as nn

from ..latents import clamp_past


def cosine_alphas(steps):
    """Cumulative signal levels (alpha-bar) of the cosine schedule, ``t = 0..steps``."""
    t = torch.linspace(0, steps, steps + 1) / steps
    f = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    return (f / f[0]).clamp(1e-5, 0.9999)


class TimeEmb(nn.Module):
    """Sinusoidal diffusion-step embedding followed by an MLP."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, tau):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=tau.device) / half)
        arg = tau[:, None].float() * freqs[None]
        return self.mlp(torch.cat([arg.sin(), arg.cos()], -1))


def transformer(dim, layers, heads):
    """Pre-norm GELU transformer encoder shared by every head."""
    layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, 0.0, batch_first=True,
                                       activation="gelu", norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class ActionDenoiser(nn.Module):
    """Predicts the noise of a noised clip, conditioned on step and action."""

    def __init__(self, D, n_kp, T, dim=384, layers=6, heads=8):
        super().__init__()
        self.D, self.n_kp, self.T = D, n_kp, T
        self.inp = nn.Linear(D, dim)
        self.t_emb = nn.Parameter(torch.randn(T, dim) * .02)
        self.p_emb = nn.Parameter(torch.randn(n_kp, dim) * .02)
        self.tau = TimeEmb(dim)
        self.act = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.tr = transformer(dim, layers, heads)
        self.out = nn.Linear(dim, D)

    def forward(self, x, tau, a):
        B = x.shape[0]
        h = (self.inp(x) + self.t_emb[None, :, None] + self.p_emb[None, None]
             + self.tau(tau)[:, None, None] + self.act(a)[:, None, None])
        h = self.tr(h.reshape(B, self.T * self.n_kp, -1))
        return self.out(h).reshape(B, self.T, self.n_kp, self.D)


class Diffusion:
    """DDPM wrapper: min-SNR-weighted training loss and ancestral sampling."""

    def __init__(self, net, alphas, context, gamma=5.0):
        self.net, self.ac, self.context, self.gamma = net, alphas, context, gamma

    def q(self, x0, t, noise):
        a = self.ac[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, x0, action):
        C = self.context
        t = torch.randint(1, len(self.ac), (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        xt = clamp_past(self.q(x0, t, noise), x0[:, :C])
        eps = self.net(xt, t, action)
        a = self.ac[t]
        snr = a / (1 - a)
        w = (snr.clamp(max=self.gamma) / snr).view(-1, 1, 1, 1)
        return (w * (eps[:, C:] - noise[:, C:]) ** 2).mean()

    @torch.no_grad()
    def sample(self, past, action, n):
        """``n`` futures per past; ``past [B,C,P,D]``, ``action [B,1]`` -> ``[B*n,T,P,D]``."""
        B = past.shape[0]
        past = past.repeat_interleave(n, 0)
        action = action.repeat_interleave(n, 0)
        steps = len(self.ac) - 1
        x = torch.randn(B * n, self.net.T, self.net.n_kp, self.net.D, device=past.device)
        x = clamp_past(x, past)
        for t in range(steps, 0, -1):
            tb = torch.full((x.shape[0],), t, device=x.device)
            eps = self.net(x, tb, action)
            a_t, a_p = self.ac[t], self.ac[t - 1]
            x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
            alpha = a_t / a_p
            beta = 1 - alpha
            mean = (a_p.sqrt() * beta / (1 - a_t)) * x0 + (alpha.sqrt() * (1 - a_p) / (1 - a_t)) * x
            if t == 1:
                x = mean
            else:
                x = mean + (beta * (1 - a_p) / (1 - a_t)).clamp(min=0).sqrt() * torch.randn_like(x)
            x = clamp_past(x, past)
        return x
