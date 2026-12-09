"""Latent-action heads: a decoder driven by a sampled latent ``z``.

Three latent families share the same decoder backbone and anti-collapse
machinery (KL warm-up and per-dimension free bits):

* global Gaussian latent (the latent-action VAE baseline);
* K-component Gaussian mixture latent with a categorical component prior;
* per-particle Gaussian latent, one ``z`` per particle (LPWM-style granularity).

At planning time ``z`` is drawn from the past-conditioned prior.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion import transformer


def reparameterize(mu, logvar):
    return mu + (0.5 * logvar).exp() * torch.randn_like(mu)


def gauss_kl(mq, lq, mp, lp):
    """Elementwise KL( N(mq, e^lq) || N(mp, e^lp) )."""
    return 0.5 * (lp - lq + (lq.exp() + (mq - mp) ** 2) / lp.exp() - 1)


class LatentActionDecoder(nn.Module):
    """Decodes a clip from the clamped past, a global latent ``z`` and the action."""

    def __init__(self, D, n_kp, T, ctx, dim=384, layers=6, heads=8):
        super().__init__()
        self.D, self.n_kp, self.T = D, n_kp, T
        self.inp = nn.Linear(D, dim)
        self.t_emb = nn.Parameter(torch.randn(T, dim) * .02)
        self.p_emb = nn.Parameter(torch.randn(n_kp, dim) * .02)
        self.ctx = nn.Sequential(nn.Linear(ctx, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.act = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.tr = transformer(dim, layers, heads)
        self.out = nn.Linear(dim, D)

    def embed_latent(self, z):
        return self.ctx(z)[:, None, None]

    def forward(self, x, z, a):
        B = x.shape[0]
        h = (self.inp(x) + self.t_emb[None, :, None] + self.p_emb[None, None]
             + self.embed_latent(z) + self.act(a)[:, None, None])
        h = self.tr(h.reshape(B, self.T * self.n_kp, -1))
        return self.out(h).reshape(B, self.T, self.n_kp, self.D)


class PerParticleDecoder(LatentActionDecoder):
    """Same decoder, but ``z`` has shape ``[B, n_kp, ctx]``: one latent per particle."""

    def embed_latent(self, z):
        return self.ctx(z)[:, None]


class GaussianEncoder(nn.Module):
    """Global Gaussian posterior/prior: frames ``[B,L,P,D]`` -> ``(mu, logvar) [B,ctx]``."""

    def __init__(self, D, n_kp, dim, ctx):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D * n_kp, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU())
        self.head = nn.Linear(dim, 2 * ctx)

    def forward(self, x):
        h = self.net(x.reshape(x.shape[0], x.shape[1], -1)).mean(1)
        mu, lv = self.head(h).chunk(2, -1)
        return mu, lv.clamp(-8, 8)


class MixtureEncoder(nn.Module):
    """K-component Gaussian mixture: frames -> ``(mu [B,K,ctx], logvar, logits [B,K])``."""

    def __init__(self, D, n_kp, dim, ctx, K):
        super().__init__()
        self.ctx, self.K = ctx, K
        self.net = nn.Sequential(nn.Linear(D * n_kp, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU())
        self.head = nn.Linear(dim, K * 2 * ctx + K)

    def forward(self, x):
        B, L = x.shape[:2]
        o = self.head(self.net(x.reshape(B, L, -1)).mean(1))
        K, ctx = self.K, self.ctx
        mu = o[:, :K * ctx].reshape(B, K, ctx)
        lv = o[:, K * ctx:2 * K * ctx].reshape(B, K, ctx).clamp(-8, 8)
        return mu, lv, o[:, 2 * K * ctx:]


class ParticleEncoder(nn.Module):
    """Per-particle Gaussian: frames ``[B,L,P,D]`` -> ``(mu, logvar) [B,P,ctx]``."""

    def __init__(self, D, dim, ctx):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU())
        self.head = nn.Linear(dim, 2 * ctx)

    def forward(self, x):
        mu, lv = self.head(self.net(x).mean(1)).chunk(2, -1)
        return mu, lv.clamp(-8, 8)


def categorical_kl(logits_q, logits_p):
    lq, lp = F.log_softmax(logits_q, -1), F.log_softmax(logits_p, -1)
    return (lq.exp() * (lq - lp)).sum(-1)


def mixture_prior_sample(mu, logvar, logits, n):
    """Draw ``n`` latents from the prior of the first batch element: component, then z."""
    comp = torch.multinomial(F.softmax(logits[0], -1), n, replacement=True)
    z = mu[0][comp] + (0.5 * logvar[0][comp]).exp() * torch.randn_like(mu[0][comp])
    return z, comp
