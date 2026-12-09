"""Audit dynamics heads: coverage, single-sample error, and chance-constrained safety.

For every checkpoint, at the fixed validation past and each action:

* coverage ``rho`` = std of sampled end positions / std of realized ones, at the
  dangerous action (``a = +1`` in the primary geometry, as in the paper's audit
  table) and averaged over all actions (``rho_mean``);
* single-sample MSE = expected squared error of one sample against one realized future;
* safety = fraction of planning seeds (``M`` samples each) whose risk-sensitive
  choice is truly safe (``P_cat < eps``).

Coverage and MSE need no planner. Checkpoints are grouped by head type, and
the summary reports how coverage and single-sample error order safety.

Example:
    python scripts/evaluate.py --data data/forkballs \
        --checkpoints weights/forkballs/*/seed*.pth --out results/audit.json
"""
import argparse
import json
import os
import statistics
from collections import defaultdict

import torch

from cover.audit import coverage, one_step_mse, pearson, sample_chunked, spearman, wilson
from cover.heads import load_head
from cover.latents import active_end, load_split
from cover.planning import ACTIONS, ForkBallsTask, choose_risk_sensitive


def evaluate(head, task, args):
    def draws(a, n):
        return sample_chunked(lambda k: task.proj(active_end(head.sample(task.past, a, k))), n, args.chunk)

    rho = {a: coverage(draws(a, args.rho_samples), task.realized(a)) for a in ACTIONS}
    mse = sum(one_step_mse(draws(a, args.acc_samples), task.realized(a)) for a in ACTIONS) / 3
    row = {"rho": rho[task.dangerous_action], "rho_mean": sum(rho.values()) / 3, "mse": mse}
    if not args.no_safety:
        blocks = {a: draws(a, args.plan_seeds * args.M).reshape(args.plan_seeds, args.M) for a in ACTIONS}
        safe = 0
        for si in range(args.plan_seeds):
            est = {a: task.estimate(blocks[a][si]) for a in ACTIONS}
            safe += int(task.is_safe(choose_risk_sensitive(est, args.eps), args.eps))
        row.update(safe_k=safe, safe_n=args.plan_seeds)
    return row


def summarize(rows):
    s = {"n": len(rows),
         "rho": statistics.mean(r["rho"] for r in rows),
         "rho_mean": statistics.mean(r["rho_mean"] for r in rows),
         "mse": statistics.mean(r["mse"] for r in rows)}
    if all("safe_k" in r for r in rows):
        k, n = sum(r["safe_k"] for r in rows), sum(r["safe_n"] for r in rows)
        s.update(safe_pct=100 * k / n, wilson=[100 * x for x in wilson(k, n)],
                 per_seed=[r["safe_k"] for r in rows],
                 all_safe=sum(r["safe_k"] == r["safe_n"] for r in rows),
                 none_safe=sum(r["safe_k"] == 0 for r in rows))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with val.pt")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--rho-samples", type=int, default=4096)
    ap.add_argument("--acc-samples", type=int, default=4096)
    ap.add_argument("--plan-seeds", type=int, default=10)
    ap.add_argument("--M", type=int, default=64, help="samples per planning decision")
    ap.add_argument("--eps", type=float, default=0.15, help="chance-constraint level")
    ap.add_argument("--chunk", type=int, default=512, help="max samples per forward pass")
    ap.add_argument("--no-safety", action="store_true", help="audit only; skip the planner")
    ap.add_argument("--geometry", default="primary", choices=["primary", "mirror"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tf32", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", help="write all results to this JSON file")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = not args.no_tf32
    torch.backends.cudnn.allow_tf32 = not args.no_tf32
    torch.manual_seed(args.seed)
    states, actions, branches = (t.to(args.device) for t in load_split(os.path.join(args.data, "val.pt")))
    task = ForkBallsTask(states, actions, branches, args.geometry)
    print(f"axis {task.axis}  goal {task.goal:.3f}  band [{task.band[0]:.3f}, {task.band[1]:.3f}]  "
          f"true P_cat {[round(task.true_pcat(a), 3) for a in ACTIONS]}  rho at a={task.dangerous_action:+.0f}")

    rows = defaultdict(list)
    for path in args.checkpoints:
        head = load_head(path, args.device)
        row = {"checkpoint": path, "head": head.kind, **evaluate(head, task, args)}
        rows[head.kind].append(row)
        safe = f"  safe {row['safe_k']}/{row['safe_n']}" if "safe_k" in row else ""
        print(f"{head.kind:13s} {os.path.basename(os.path.dirname(path)) or path:>12s}/{os.path.basename(path)}"
              f"  rho {row['rho']:.3f}  rho_mean {row['rho_mean']:.3f}  MSE {row['mse']:.4f}{safe}", flush=True)

    summary = {kind: summarize(r) for kind, r in rows.items()}
    print(f"\n{'head':13s} {'n':>3s} {'MSE':>7s} {'rho':>6s} {'safe %':>7s} {'Wilson 95%':>15s} {'all:none':>9s}")
    for kind, s in sorted(summary.items(), key=lambda kv: kv[1]["mse"]):
        safe = (f"{s['safe_pct']:7.1f} [{s['wilson'][0]:5.1f},{s['wilson'][1]:5.1f}] "
                f"{s['all_safe']:>5d}:{s['none_safe']}") if "safe_pct" in s else ""
        print(f"{kind:13s} {s['n']:3d} {s['mse']:7.3f} {s['rho']:6.3f} {safe}")

    corr = {}
    ranked = [s for s in summary.values() if "safe_pct" in s]
    if len(ranked) >= 3:
        safe = [s["safe_pct"] for s in ranked]
        corr["spearman_rho_safety"] = spearman([s["rho"] for s in ranked], safe)
        corr["spearman_neg_mse_safety"] = spearman([-s["mse"] for s in ranked], safe)
        print(f"\nacross heads: Spearman(rho, safety) {corr['spearman_rho_safety']:+.3f}  "
              f"Spearman(-MSE, safety) {corr['spearman_neg_mse_safety']:+.3f}")
    for kind, r in rows.items():
        if len(r) >= 3 and all("safe_k" in x for x in r):
            x, y = [v["rho"] for v in r], [v["safe_k"] for v in r]
            corr[f"within_{kind}"] = {"pearson": pearson(x, y), "spearman": spearman(x, y)}

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"settings": vars(args), "axis": task.axis, "goal": task.goal, "band": task.band,
                       "checkpoints": [x for r in rows.values() for x in r],
                       "heads": summary, "correlations": corr}, f, indent=2)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
