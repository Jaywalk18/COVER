"""Five dynamics heads on one transformer backbone, behind one sampling interface.

==================  ==========================================================
``cover``           conditional diffusion over the whole future (COVER head)
``vae``             latent-action VAE with one global Gaussian latent
``deterministic``   no latent; regresses the conditional mean
``mixture``         latent-action VAE with a K-component mixture latent
``per_particle``    latent-action VAE with one Gaussian latent per particle
==================  ==========================================================
"""
import torch

from ..latents import clamp_past
from .deterministic import DeterministicDecoder
from .diffusion import ActionDenoiser, Diffusion, cosine_alphas
from .latent_action import (GaussianEncoder, LatentActionDecoder, MixtureEncoder,
                            ParticleEncoder, PerParticleDecoder, mixture_prior_sample,
                            reparameterize)

HEADS = ("cover", "vae", "deterministic", "mixture", "per_particle")

# Modules stored in a checkpoint of each head, besides "cfg" and "head".
CHECKPOINT_KEYS = {
    "cover": ("net",),
    "deterministic": ("pred",),
    "vae": ("pred", "penc"),
    "mixture": ("pred", "penc", "qenc"),
    "per_particle": ("pred", "penc", "qenc"),
}


def build(kind, D, n_kp, T, cfg, sampling=False):
    """Fresh modules of a head, keyed as in its checkpoint.

    Training needs the posterior encoder ``qenc``; sampling only needs the
    decoder and the past-conditioned prior ``penc``.
    """
    dim, layers, heads = cfg["dim"], cfg["layers"], cfg["heads"]
    if kind == "cover":
        return {"net": ActionDenoiser(D, n_kp, T, dim, layers, heads)}
    if kind == "deterministic":
        return {"pred": DeterministicDecoder(D, n_kp, T, dim, layers, heads)}
    ctx = cfg["ctx"]
    if kind == "vae":
        decoder, encoder = LatentActionDecoder, lambda: GaussianEncoder(D, n_kp, dim, ctx)
    elif kind == "mixture":
        decoder, encoder = LatentActionDecoder, lambda: MixtureEncoder(D, n_kp, dim, ctx, cfg["K"])
    elif kind == "per_particle":
        decoder, encoder = PerParticleDecoder, lambda: ParticleEncoder(D, dim, ctx)
    else:
        raise ValueError(f"unknown head {kind!r}; expected one of {HEADS}")
    modules = {"pred": decoder(D, n_kp, T, ctx, dim, layers, heads)}
    if not sampling:
        modules["qenc"] = encoder()
    modules["penc"] = encoder()
    return modules


def head_kind(ckpt):
    """Head type of a checkpoint (also for checkpoints saved before the ``head`` field)."""
    if "head" in ckpt:
        return ckpt["head"]
    if "net" in ckpt:
        return "cover"
    if "penc" not in ckpt:
        return "deterministic"
    if "qenc" not in ckpt:
        return "vae"
    return "mixture" if "K" in ckpt["cfg"] else "per_particle"


class Head:
    """A trained head that draws futures for one past under a scalar action."""

    def __init__(self, kind, modules, cfg, context):
        self.kind, self.modules, self.cfg, self.context = kind, modules, cfg, context
        main = modules["net"] if "net" in modules else modules["pred"]
        self.T, self.n_kp, self.D = main.T, main.n_kp, main.D
        if kind == "cover":
            device = main.t_emb.device
            self.diffusion = Diffusion(main, cosine_alphas(cfg["Tdiff"]).to(device), context, cfg["gamma"])

    @torch.no_grad()
    def sample(self, past, action, n):
        """Clips ``[n, T, P, D]`` (observed past + sampled future) for ``past [1, C, P, D]``."""
        a = torch.tensor([[action]], device=past.device)
        if self.kind == "cover":
            return self.diffusion.sample(past, a, n)
        m = self.modules
        zeros = lambda k: torch.zeros(k, self.T, self.n_kp, self.D, device=past.device)
        if self.kind == "deterministic":
            out = m["pred"](clamp_past(zeros(1), past), a)
            return clamp_past(out.expand(n, -1, -1, -1), past.expand(n, -1, -1, -1))
        if self.kind == "mixture":
            mu, lv, logits = m["penc"](past)
            z, _ = mixture_prior_sample(mu, lv, logits, n)
        else:
            mu, lv = m["penc"](past)
            reps = (n, 1) if self.kind == "vae" else (n, 1, 1)
            z = reparameterize(mu.repeat(*reps), lv.repeat(*reps))
        xin = clamp_past(zeros(n), past.repeat(n, 1, 1, 1))
        return clamp_past(m["pred"](xin, z, a.repeat(n, 1)), xin[:, :self.context])


def load_head(path, device="cpu", context=6):
    """Load any head checkpoint (strict, weights only) for sampling."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    kind, cfg = head_kind(ckpt), ckpt["cfg"]
    main = ckpt[CHECKPOINT_KEYS[kind][0]]
    T, n_kp, D = main["t_emb"].shape[0], main["p_emb"].shape[0], main["inp.weight"].shape[1]
    modules = build(kind, D, n_kp, T, cfg, sampling=True)
    for key, module in modules.items():
        module.to(device)
        module.load_state_dict(ckpt[key])
        module.eval()
    return Head(kind, modules, cfg, context)


def save_checkpoint(path, kind, modules, cfg):
    state = {k: modules[k].state_dict() for k in CHECKPOINT_KEYS[kind]}
    torch.save({**state, "cfg": cfg, "head": kind}, path)
