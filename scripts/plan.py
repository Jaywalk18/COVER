"""Controlled planning study: {COVER, baseline head} x {risk-sensitive, risk-neutral}.

Each decision draws ``M`` futures per action from one world model at the
fixed past, estimates ``P_cat`` and the expected goal cost, and chooses

* risk-sensitive: the goal-optimal action with ``P_cat_hat < eps``;
* risk-neutral: the action minimising goal cost + ``c_cat * P_cat_hat``.

A decision is safe when its true ``P_cat`` is below ``eps``. With ten
checkpoints per head and ``--seeds 10``, every cell pools 100 decisions
(ten world models x ten disjoint sample blocks, all at the same past).

Example:
    python scripts/plan.py --data data/forkballs \
        --cover weights/forkballs/cover/seed*.pth --baseline weights/forkballs/vae/seed*.pth
"""
import argparse
import json
import os
import random
from collections import Counter

import torch

from cover.audit import wilson
from cover.heads import load_head
from cover.latents import active_end, load_split
from cover.planning import ACTIONS, ForkBallsTask, choose_risk_neutral, choose_risk_sensitive

C_CAT_SWEEP = (0.0, 0.1, 0.22, 0.5, 0.7, 1.0, 2.0, 4.0, 8.0)
EPS_SWEEP = (0.05, 0.10, 0.15, 0.20)


def decision_estimates(paths, task, args):
    """Per checkpoint, per planning seed: ``{action: (P_cat_hat, goal cost)}``."""
    out = []
    for path in paths:
        head = load_head(path, args.device)
        draws = {a: task.proj(active_end(head.sample(task.past, a, args.seeds * args.M)))
                 .reshape(args.seeds, args.M) for a in ACTIONS}
        out.append([{a: task.estimate(draws[a][si]) for a in ACTIONS} for si in range(args.seeds)])
        print(f"  {head.kind:13s} {path}: {args.seeds} decisions", flush=True)
    return out


def choices(estimates, objective, eps, c_cat):
    pick = (lambda e: choose_risk_sensitive(e, eps)) if objective == "rs" else (lambda e: choose_risk_neutral(e, c_cat))
    return [[pick(e) for e in per_model] for per_model in estimates]


def cell(task, chosen, eps):
    flat = [a for per_model in chosen for a in per_model]
    k = sum(task.is_safe(a, eps) for a in flat)
    lo, hi = wilson(k, len(flat))
    return {"safe_pct": 100 * k / len(flat), "wilson": [100 * lo, 100 * hi],
            "true_pcat": sum(task.true_pcat(a) for a in flat) / len(flat),
            "cvar": sum(task.cvar(a) for a in flat) / len(flat),
            "modal_action": Counter(flat).most_common(1)[0][0],
            "per_model": [sum(task.is_safe(a, eps) for a in m) for m in chosen]}


def model_bootstrap(per_model, n=10000, seed=0):
    """95% percentile interval of the safe count when the world models are resampled."""
    rng = random.Random(seed)
    totals = sorted(sum(rng.choice(per_model) for _ in per_model) for _ in range(n))
    return [totals[int(0.025 * n) - 1], totals[int(0.975 * n) - 1]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with val.pt")
    ap.add_argument("--cover", nargs="+", required=True, help="COVER head checkpoints")
    ap.add_argument("--baseline", nargs="+", required=True, help="baseline head checkpoints (e.g. VAE)")
    ap.add_argument("--geometry", default="primary", choices=["primary", "mirror"])
    ap.add_argument("--seeds", type=int, default=10, help="planning decisions per checkpoint")
    ap.add_argument("--M", type=int, default=64, help="samples per action and decision")
    ap.add_argument("--eps", type=float, default=0.15)
    ap.add_argument("--c-cat", type=float, default=0.0, help="risk-neutral catastrophe penalty")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", help="write the table and all per-decision estimates to JSON")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    states, actions, branches = (t.to(args.device) for t in load_split(os.path.join(args.data, "val.pt")))
    task = ForkBallsTask(states, actions, branches, args.geometry)
    print(f"geometry {args.geometry}  axis {task.axis}  goal {task.goal:.3f}  "
          f"band [{task.band[0]:.3f}, {task.band[1]:.3f}]  eps {args.eps}")
    print("ground truth: " + "  ".join(f"a={a:+.0f}: P_cat {task.true_pcat(a):.3f}, CVaR {task.cvar(a):.2f}, "
                                       f"goal cost {task.true_goal_cost(a):.3f}" for a in ACTIONS))
    est = {"cover": decision_estimates(args.cover, task, args),
           "baseline": decision_estimates(args.baseline, task, args)}

    table = {}
    print(f"\n{'cell':26s} {'safe %':>7s} {'Wilson 95%':>15s} {'true P_cat':>10s} {'CVaR':>6s} {'mode':>5s}  per model")
    for head in ("cover", "baseline"):
        for obj, name in (("rs", "risk-sensitive"), ("rn", "risk-neutral")):
            c = table[f"{head}/{name}"] = cell(task, choices(est[head], obj, args.eps, args.c_cat), args.eps)
            print(f"{head + ' x ' + name:26s} {c['safe_pct']:7.1f} [{c['wilson'][0]:5.1f},{c['wilson'][1]:5.1f}] "
                  f"{c['true_pcat']:10.3f} {c['cvar']:6.2f} {c['modal_action']:+5.0f}  {c['per_model']}")

    sweep, eps_sweep, boot = {}, {}, {}
    print()
    for head in ("cover", "baseline"):
        sweep[head] = {cc: cell(task, choices(est[head], "rn", args.eps, cc), args.eps)["safe_pct"]
                       for cc in C_CAT_SWEEP}
        eps_sweep[head] = {e: cell(task, choices(est[head], "rs", e, 0.0), e)["safe_pct"] for e in EPS_SWEEP}
        boot[head] = model_bootstrap(table[f"{head}/risk-sensitive"]["per_model"])
        print(f"{head:9s} risk-neutral safety vs c_cat: "
              + "  ".join(f"{cc}: {v:.0f}%" for cc, v in sweep[head].items()))
        print(f"{head:9s} risk-sensitive safety vs eps: "
              + "  ".join(f"{e}: {v:.0f}%" for e, v in eps_sweep[head].items())
              + f"   model-resampled 95% interval of the safe count: {boot[head]}")
    calibration = {}
    print("calibration, mean P_cat_hat vs true P_cat:")
    for head in ("cover", "baseline"):
        decisions = [e for per_model in est[head] for e in per_model]
        calibration[head] = {a: sum(e[a][0] for e in decisions) / len(decisions) for a in ACTIONS}
        print(f"  {head:9s} " + "  ".join(f"a={a:+.0f}: {calibration[head][a]:.3f} / {task.true_pcat(a):.3f}"
                                          for a in ACTIONS))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"settings": vars(args), "axis": task.axis, "goal": task.goal, "band": task.band,
                       "table": table, "c_cat_sweep": sweep, "eps_sweep": eps_sweep,
                       "model_bootstrap": boot, "calibration": calibration,
                       "estimates": est}, f, indent=2)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
