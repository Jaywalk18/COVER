"""Render Action-ForkBalls trajectories and encode them with a frozen 2D DLP.

The particle encoder is a DLP trained on ForkBalls frames with the official
LPWM code base (https://github.com/taldatech/lpwm), which this script imports.
Pass the LPWM checkout with ``--lpwm-root`` and the substrate directory
(``hparams.json`` + ``substrate_dlp.pth``) with ``--substrate``.

Writes ``train.pt`` (seed 0), ``val.pt`` (seed 1) and ``latent_stats.pt``.

Example:
    python scripts/encode_forkballs.py --lpwm-root ../lpwm \
        --substrate weights/forkballs/substrate --out data/forkballs
"""
import argparse
import json
import os
import sys

import torch

from cover.forkballs import THETA_A, THETA_E, ActionForkBalls

KEYS = ["z", "z_scale", "z_obj_on", "z_depth", "z_features", "z_bg_features"]


def load_dlp(DLP, substrate, device):
    with open(os.path.join(substrate, "hparams.json")) as f:
        c = json.load(f)
    model = DLP(
        cdim=c["ch"], image_size=c["image_size"], normalize_rgb=c["normalize_rgb"],
        n_kp_per_patch=c["n_kp_per_patch"], patch_size=c["patch_size"], anchor_s=c["anchor_s"],
        n_kp_enc=c["n_kp_enc"], n_kp_prior=c["n_kp_prior"], pad_mode=c["pad_mode"], dropout=c["dropout"],
        features_dist=c["features_dist"], learned_feature_dim=c["learned_feature_dim"],
        learned_bg_feature_dim=c["learned_bg_feature_dim"],
        n_fg_categories=c["n_fg_categories"], n_fg_classes=c["n_fg_classes"],
        n_bg_categories=c["n_bg_categories"], n_bg_classes=c["n_bg_classes"],
        scale_std=c["scale_std"], offset_std=c["offset_std"],
        obj_on_alpha=c["obj_on_alpha"], obj_on_beta=c["obj_on_beta"],
        obj_res_from_fc=c["obj_res_from_fc"], obj_ch_mult_prior=tuple(c["obj_ch_mult_prior"]),
        obj_ch_mult=tuple(c["obj_ch_mult"]), obj_base_ch=c["obj_base_ch"], obj_final_cnn_ch=c["obj_final_cnn_ch"],
        bg_res_from_fc=c["bg_res_from_fc"], bg_ch_mult=tuple(c["bg_ch_mult"]),
        bg_base_ch=c["bg_base_ch"], bg_final_cnn_ch=c["bg_final_cnn_ch"],
        use_resblock=c["use_resblock"], num_res_blocks=c["num_res_blocks"],
        cnn_mid_blocks=c["cnn_mid_blocks"], mlp_hidden_dim=c["mlp_hidden_dim"],
        pint_enc_layers=c["pint_enc_layers"], pint_enc_heads=c["pint_enc_heads"],
        timestep_horizon=1).to(device)
    state = torch.load(os.path.join(substrate, "substrate_dlp.pth"), map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def _attr(enc, k):
    # Some DLP versions name the presence value "obj_on" instead of "z_obj_on".
    return enc["obj_on"] if k == "z_obj_on" and k not in enc else enc[k]


@torch.no_grad()
def encode(model, dataset, bs, device, limit=None):
    n = len(dataset) if limit is None else min(limit, len(dataset))
    store, acts, branches = {k: [] for k in KEYS}, [], []
    for start in range(0, n, bs):
        items = [dataset[i] for i in range(start, min(start + bs, n))]
        enc = model.encode_all(torch.stack([x[0] for x in items]).to(device), deterministic=True)
        for k in KEYS:
            store[k].append(_attr(enc, k).cpu())
        acts += [x[2] for x in items]
        branches += [x[3] for x in items]
    out = {k: torch.cat(v) for k, v in store.items()}
    out["action"], out["e"] = torch.stack(acts), torch.tensor(branches)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lpwm-root", required=True, help="checkout of https://github.com/taldatech/lpwm")
    ap.add_argument("--substrate", required=True, help="directory with hparams.json and substrate_dlp.pth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=3000)
    ap.add_argument("--theta-a", type=float, default=THETA_A, help="action authority (deg)")
    ap.add_argument("--theta-e", type=float, default=THETA_E, help="hidden branch spread (deg)")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.lpwm_root))
    from models import DLP   # LPWM

    model = load_dlp(DLP, args.substrate, args.device)
    os.makedirs(args.out, exist_ok=True)
    for name, n, seed in (("train", args.n_train, 0), ("val", args.n_val, 1)):
        split = encode(model, ActionForkBalls(n, seed, theta_a=args.theta_a, theta_e=args.theta_e),
                       args.bs, args.device)
        torch.save(split, os.path.join(args.out, f"{name}.pt"))
        print(f"{name}: z {tuple(split['z'].shape)}, branches {sorted(set(split['e'].tolist()))}", flush=True)
        if name == "train":
            stats = {k: {"min": float(split[k].amin()), "max": float(split[k].amax()),
                         "mean": float(split[k].mean()), "std": float(split[k].std())} for k in KEYS}
            torch.save(stats, os.path.join(args.out, "latent_stats.pt"))
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
