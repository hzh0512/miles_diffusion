"""Functions that pick the output resolution, or a video's frame count, of one rollout prompt group.

A resolution strategy has signature ``(args, sample, seed) -> (height, width)``, in the style of
``miles.rollout.step_strategy_hub``; ``--diffusion-resolution-strategy-path`` names one. A frame-count
strategy has signature ``(args, sample, seed) -> num_frames`` and ``--diffusion-num-frames-strategy-path``
names one; it runs after the resolution draw, so it can read the group's ``sample.height`` / ``width``.
"""

from __future__ import annotations

import math
from argparse import Namespace

import numpy as np

from miles.utils.types import Sample

__all__ = [
    "check_resolution",
    "parse_num_frames_buckets",
    "parse_num_frames_weights",
    "parse_resolution_buckets",
    "parse_resolution_weights",
    "weighted_buckets",
    "weighted_num_frames",
]


def check_resolution(height: int, width: int, *, granularity: int, source: str) -> None:
    """Reject a size sgl-d would silently floor to the latent grid."""
    for name, value in (("height", height), ("width", width)):
        if value <= 0 or value % granularity != 0:
            raise ValueError(f"{source} gives {name} {value}; each side must be a positive multiple of {granularity}")


def parse_resolution_buckets(raw: str, *, granularity: int) -> list[tuple[int, int]]:
    """Parse ``--diffusion-resolution-buckets`` ('512x512,672x384') into ``[(height, width)]``."""
    if not raw.strip():
        raise ValueError("--diffusion-resolution-buckets is required: 'HxW[,HxW...]', e.g. '512x512,672x384'")
    buckets: list[tuple[int, int]] = []
    for part in raw.split(","):
        token = part.strip()
        dims = token.lower().split("x")
        if len(dims) != 2:
            raise ValueError(f"--diffusion-resolution-buckets entry must be 'HxW', got {token!r}")
        try:
            height, width = (int(dim) for dim in dims)
        except ValueError:
            raise ValueError(f"--diffusion-resolution-buckets entry must be 'HxW' integers, got {token!r}") from None
        check_resolution(height, width, granularity=granularity, source=f"--diffusion-resolution-buckets {token!r}")
        buckets.append((height, width))
    if len(set(buckets)) != len(buckets):
        raise ValueError(
            f"--diffusion-resolution-buckets {raw!r} repeats a bucket; use --diffusion-resolution-weights"
        )
    return buckets


def parse_resolution_weights(raw: str | None, num_buckets: int) -> list[float] | None:
    """Parse ``--diffusion-resolution-weights`` ('2,1,1') into probabilities, or None when unset."""
    return _parse_bucket_weights(raw, num_buckets, flag="--diffusion-resolution")


def parse_num_frames_buckets(raw: str) -> list[int]:
    """Parse ``--diffusion-num-frames-buckets`` ('96,120,192') into frame counts."""
    if not raw.strip():
        raise ValueError("--diffusion-num-frames-buckets is required: 'F[,F...]', e.g. '96,120,192'")
    buckets: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        try:
            num_frames = int(token)
        except ValueError:
            raise ValueError(f"--diffusion-num-frames-buckets entry must be an integer, got {token!r}") from None
        if num_frames <= 0:
            raise ValueError(f"--diffusion-num-frames-buckets entry must be positive, got {token!r}")
        buckets.append(num_frames)
    if len(set(buckets)) != len(buckets):
        raise ValueError(
            f"--diffusion-num-frames-buckets {raw!r} repeats a bucket; use --diffusion-num-frames-weights"
        )
    return buckets


def parse_num_frames_weights(raw: str | None, num_buckets: int) -> list[float] | None:
    """Parse ``--diffusion-num-frames-weights`` ('2,1,1') into probabilities, or None when unset."""
    return _parse_bucket_weights(raw, num_buckets, flag="--diffusion-num-frames")


def _parse_bucket_weights(raw: str | None, num_buckets: int, *, flag: str) -> list[float] | None:
    if raw is None or not raw.strip():
        return None
    try:
        weights = [float(part) for part in raw.split(",")]
    except ValueError:
        raise ValueError(f"{flag}-weights must be comma-separated numbers, got {raw!r}") from None
    if len(weights) != num_buckets:
        raise ValueError(
            f"{flag}-weights has {len(weights)} entries for {num_buckets} "
            f"{flag}-buckets; pass one weight per bucket or none at all"
        )
    if any(not math.isfinite(weight) for weight in weights):
        raise ValueError(f"{flag}-weights must all be finite, got {raw!r}")
    if any(weight < 0 for weight in weights):
        raise ValueError(f"{flag}-weights must be non-negative, got {raw!r}")
    total = sum(weights)
    if total <= 0:
        raise ValueError(f"{flag}-weights must not sum to 0, got {raw!r}")
    return [weight / total for weight in weights]


def weighted_buckets(args: Namespace, sample: Sample, seed: int) -> tuple[int, int]:
    """Draw one of the buckets arg validation parsed, by the weights it normalized."""
    buckets = args.diffusion_resolution_bucket_list
    probabilities = args.diffusion_resolution_bucket_weights
    index = int(np.random.default_rng(seed).choice(len(buckets), p=probabilities))
    return buckets[index]


def weighted_num_frames(args: Namespace, sample: Sample, seed: int) -> int:
    """Draw one of the frame-count buckets arg validation parsed, by the weights it normalized."""
    buckets = args.diffusion_num_frames_bucket_list
    probabilities = args.diffusion_num_frames_bucket_weights
    return buckets[int(np.random.default_rng(seed).choice(len(buckets), p=probabilities))]
