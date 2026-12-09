"""Training loops of the five heads on frozen particle latents.

The loops follow the recipes behind the released checkpoints, including the
periodic monitor, which only logs validation statistics (it draws samples and
therefore advances the random state). Every head keeps its final checkpoint.

Every run writes ``checkpoint.pth`` (the model after the last epoch) and
``train.log``.
"""
import os

import torch
import torch.nn.functional as F

from .audit import mode_tv_recall
from .heads import Head, build, save_checkpoint
from .heads.diffusion import Diffusion, cosine_alphas
from .heads.latent_action import categorical_kl, gauss_kl, reparameterize
from .latents import FORKBALLS, active_end, clamp_past, load_split


def train(kind, data_dir, out_dir, cfg, device="cuda", spec=FORKBALLS):
    """Train one head; ``cfg`` is a config from ``configs/`` plus ``seed``."""
    torch.backends.cuda.matmul.allow_tf32 = cfg["tf32"]
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg["seed"])
    os.makedirs(out_dir, exist_ok=True)
    logfile = open(os.path.join(out_dir, "train.log"), "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logfile.write(msg + "\n")

    s_tr, a_tr, _ = load_split(os.path.join(data_dir, "train.pt"), spec)
    s_va, a_va, e_va = load_split(os.path.join(data_dir, "val.pt"), spec)
    data = [t.to(device) for t in (s_tr, a_tr, s_va, a_va, e_va)]
    N, T, n_kp, D = data[0].shape
    modules = {k: m.to(device) for k, m in build(kind, D, n_kp, T, cfg).items()}
    params = [p for m in modules.values() for p in m.parameters()]
    log(f"{kind}: {sum(p.numel() for p in params) / 1e6:.2f}M parameters, "
        f"train {tuple(s_tr.shape)}, seed {cfg['seed']}")
    loop = _train_cover if kind == "cover" else _train_deterministic if kind == "deterministic" else _train_latent
    try:
        loop(kind, modules, params, data, cfg, spec, log, lambda name: save_checkpoint(
            os.path.join(out_dir, name), kind, modules, cfg))
    finally:
        logfile.close()


def _monitor(kind, modules, cfg, spec, s_va, a_va, e_va):
    """Sample futures at the monitor action and score branch coverage on validation."""
    a = cfg["monitor_action"]
    past0 = s_va[:1, :spec.context]
    head = Head(kind, modules, cfg, spec.context)
    end = active_end(head.sample(past0, a, cfg["M"]), spec)
    val_end = active_end(s_va, spec)
    mask = (a_va.reshape(-1) - a).abs() < 1e-3
    centers = torch.stack([val_end[mask & (e_va == e)].mean(0) for e in spec.branches])
    tv, recall = mode_tv_recall(end, centers)
    return tv, recall, float(end[:, 0].std())


def _epochs(cfg):
    for ep in range(cfg["epochs"]):
        yield ep, ep % cfg["eval_every"] == 0 or ep == cfg["epochs"] - 1


def _train_cover(kind, modules, params, data, cfg, spec, log, save):
    s_tr, a_tr, s_va, a_va, e_va = data
    net, N, bs = modules["net"], s_tr.shape[0], cfg["bs"]
    diff = Diffusion(net, cosine_alphas(cfg["Tdiff"]).to(s_tr.device), spec.context, cfg["gamma"])
    opt = torch.optim.AdamW(params, cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    for ep, monitor in _epochs(cfg):
        net.train()
        perm, total = torch.randperm(N, device=s_tr.device), 0.0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            loss = diff.loss(s_tr[idx], a_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        if monitor:
            net.eval()
            tv, recall, _ = _monitor(kind, modules, cfg, spec, s_va, a_va, e_va)
            log(f"ep {ep:4d}  loss {total / max(1, N // bs):.5f}  TV {tv:.3f}  mode recall {recall:.3f}")
            save("checkpoint.pth")
    log("done")


def _train_deterministic(kind, modules, params, data, cfg, spec, log, save):
    s_tr, a_tr, s_va, a_va, _ = data
    pred, N, bs, C = modules["pred"], s_tr.shape[0], cfg["bs"], spec.context
    opt = torch.optim.AdamW(params, cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    for ep, monitor in _epochs(cfg):
        pred.train()
        perm, total = torch.randperm(N, device=s_tr.device), 0.0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            s = s_tr[idx]
            out = pred(clamp_past(torch.zeros_like(s), s[:, :C]), a_tr[idx])
            rec = ((out[:, C:] - s[:, C:]) ** 2).mean()
            opt.zero_grad()
            rec.backward()
            opt.step()
            total += rec.item()
        sched.step()
        if monitor:
            pred.eval()
            with torch.no_grad():
                out = pred(clamp_past(torch.zeros_like(s_va), s_va[:, :C]), a_va)
                val = ((out[:, C:] - s_va[:, C:]) ** 2).mean().item()
            log(f"ep {ep:4d}  train MSE {total / max(1, N // bs):.5f}  val MSE {val:.5f}")
            save("checkpoint.pth")
    log("done")


def _posterior(kind, modules, s, past):
    """Posterior sample of the latent action, plus the statistics the KL needs."""
    if kind == "mixture":
        mu_q, lv_q, lg_q = modules["qenc"](s)
        mu_p, lv_p, lg_p = modules["penc"](past)
        c = F.gumbel_softmax(lg_q, tau=1.0, hard=True)   # straight-through component pick
        mu = (c.unsqueeze(-1) * mu_q).sum(1)
        lv = (c.unsqueeze(-1) * lv_q).sum(1)
        return reparameterize(mu, lv), (mu_q, lv_q, lg_q, mu_p, lv_p, lg_p)
    mq, lq = modules["qenc"](s)
    mp, lp = modules["penc"](past)
    return reparameterize(mq, lq), (mq, lq, mp, lp)


def _kl(kind, stats, cfg):
    """KL term with per-dimension free bits (and categorical free bits for mixtures)."""
    if kind == "mixture":
        mu_q, lv_q, lg_q, mu_p, lv_p, lg_p = stats
        wq = F.softmax(lg_q, -1)
        gk = gauss_kl(mu_q, lv_q, mu_p, lv_p)
        gk = (wq.unsqueeze(-1) * gk).sum(1).mean(0).clamp(min=cfg["free_bits"]).sum()
        ck = categorical_kl(lg_q, lg_p).mean().clamp(min=cfg["cat_fb"])
        return gk + ck
    kd = gauss_kl(*stats).mean(0 if kind == "vae" else (0, 1))   # per latent dimension
    return kd.clamp(min=cfg["free_bits"]).sum()


def _train_latent(kind, modules, params, data, cfg, spec, log, save):
    s_tr, a_tr, s_va, a_va, e_va = data
    N, bs, C = s_tr.shape[0], cfg["bs"], spec.context
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)
    for ep, monitor in _epochs(cfg):
        for m in modules.values():
            m.train()
        perm, total = torch.randperm(N, device=s_tr.device), 0.0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            s = s_tr[idx]
            z, stats = _posterior(kind, modules, s, s[:, :C])
            out = modules["pred"](clamp_past(torch.zeros_like(s), s[:, :C]), z, a_tr[idx])
            rec = ((out[:, C:] - s[:, C:]) ** 2).mean()
            beta = cfg["beta"] * min(1.0, ep / max(1, cfg["warmup"]))
            loss = rec + beta * _kl(kind, stats, cfg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += rec.item()
        if monitor:
            for m in modules.values():
                m.eval()
            tv, recall, std = _monitor(kind, modules, cfg, spec, s_va, a_va, e_va)
            log(f"ep {ep:4d}  rec {total / max(1, N // bs):.5f}  TV {tv:.3f}  "
                f"mode recall {recall:.3f}  end std {std:.3f}")
            save("checkpoint.pth")
    log("done")
