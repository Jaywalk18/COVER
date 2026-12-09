"""COVER: coverage-preserving dynamics heads, a planner-free coverage audit,
and chance-constrained planning over sampled futures."""
from .heads import HEADS, Head, load_head
from .latents import FORKBALLS, LatentSpec, active_end, load_split

__version__ = "1.0.0"
__all__ = ["HEADS", "Head", "load_head", "FORKBALLS", "LatentSpec", "active_end", "load_split"]
