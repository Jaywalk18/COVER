# COVER

**Coverage-Preserving Object-Centric World Models for Risk-Sensitive Planning**

Tianjian Zhou, Yishan Li, Jie Jiang, Ruotong Zhao, Dong Wang, Lixin Zhan, Xinpeng Zhao, Yifei Zhang · AAAI 2027

COVER audits whether a dynamics head's sampled futures cover the observed ones, selects the head by coverage, and plans with a chance constraint over sampled futures. This repository contains the code, data, and checkpoints for the planning study on Action-ForkBalls.

<p align="center">
  <img src="assets/pipeline.png" width="90%" alt="COVER pipeline">
</p>

## Setup

Python 3.9+ and PyTorch 2.1+ are required.

```bash
git clone https://github.com/Jaywalk18/COVER.git
cd COVER
pip install -e .
```

Download the encoded latents, the DLP encoder, and the 50 head checkpoints from the [release page](https://github.com/Jaywalk18/COVER/releases/latest) (SHA-256 checksums included) and unpack them into the repository root:

```text
data/forkballs/                        train.pt, val.pt, latent_stats.pt
weights/forkballs/substrate/           DLP encoder
weights/forkballs/<head>/seed<k>.pth   cover, vae, deterministic, mixture, per_particle
```

## Run

Planning with COVER and the latent-action VAE (`--geometry mirror` for the mirrored setting):

```bash
python scripts/plan.py --data data/forkballs \
  --cover weights/forkballs/cover/seed*.pth \
  --baseline weights/forkballs/vae/seed*.pth \
  --geometry primary --out results/plan_primary.json
```

Coverage audit, single-sample MSE, and safety for the other heads:

```bash
python scripts/evaluate.py --data data/forkballs --out results/audit.json \
  --checkpoints weights/forkballs/{mixture,deterministic,vae,per_particle}/seed*.pth
```

For COVER's coverage, run `evaluate.py --no-safety` on `weights/forkballs/cover/seed0.pth`; with 1,000 sampling steps this takes about an hour on one GPU.

To train a head on the released latents:

```bash
python scripts/train.py --head cover --data data/forkballs --out runs/cover/seed0 --seed 0
```

`--head` also accepts `vae`, `deterministic`, `mixture`, and `per_particle`; the default configs are those of the released checkpoints. `scripts/encode_forkballs.py` regenerates the latents with the DLP model from [LPWM](https://github.com/taldatech/lpwm).

## Code layout

- `cover/heads/`: COVER diffusion head and the four baseline heads
- `cover/forkballs.py`, `cover/planning.py`, `cover/audit.py`: scenes, planner, coverage audit
- `cover/training.py` and `configs/forkballs/`: training loops and configs
- `scripts/`: encode, train, evaluate, plan

Run the CPU tests with `python -m unittest discover -s tests -v`.

## Citation

```bibtex
@inproceedings{zhou2027cover,
  title     = {{COVER}: Coverage-Preserving Object-Centric World Models for Risk-Sensitive Planning},
  author    = {Zhou, Tianjian and Li, Yishan and Jiang, Jie and Zhao, Ruotong and Wang, Dong and Zhan, Lixin and Zhao, Xinpeng and Zhang, Yifei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

[MIT](LICENSE). The DLP encoder comes from [LPWM](https://github.com/taldatech/lpwm) under its own MIT license.
