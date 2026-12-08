"""A video rollout can draw its length per prompt group, after and apart from its canvas.

    --diffusion-num-frames-strategy-path      ─► fn(args, group[0], seed) -> num_frames, once per group
    weighted_num_frames + buckets / weights   ─► the built-in, reproducible from the group's own "num_frames" seed
    apply_num_frames_strategy(...)            ─► family check, request body (family hook), sample.num_frames
    check_generated_num_frames(...)           ─► a decoded output of another length fails before its reward
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import asyncio
import contextlib
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

import miles.rollout.sglang_diffusion_rollout as rollout_module
from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.rollout.resolution_strategy_hub import (
    parse_num_frames_buckets,
    parse_num_frames_weights,
    weighted_num_frames,
)
from miles.rollout.sglang_diffusion_rollout import apply_num_frames_strategy, check_generated_num_frames
from miles.utils.types import Sample


class _Video(TrainPipelineConfig):
    supports_mixed_num_frames = True


class _AlignsUp(TrainPipelineConfig):
    """An engine that snaps a request up to its own frame grid, as H3's does."""

    @classmethod
    def rendered_num_frames(cls, num_frames: int) -> int:
        return num_frames + (5 - num_frames) % 17


def _args(buckets=(96, 120, 192), weights=None):
    return Namespace(diffusion_num_frames_bucket_list=buckets, diffusion_num_frames_bucket_weights=weights)


def test_buckets_parse_in_order():
    assert parse_num_frames_buckets(" 96, 120 ,192") == [96, 120, 192]


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("", "is required"),
        ("96,abc", "must be an integer"),
        ("96,0", "must be positive"),
        ("96,96", "repeats a bucket"),
    ],
)
def test_bad_buckets_are_rejected(raw, match):
    with pytest.raises(ValueError, match=match):
        parse_num_frames_buckets(raw)


def test_weights_are_normalized_and_name_their_flag():
    assert parse_num_frames_weights("2,1,1", 3) == [0.5, 0.25, 0.25]
    assert parse_num_frames_weights(None, 3) is None
    with pytest.raises(ValueError, match="--diffusion-num-frames-weights has 2 entries for 3"):
        parse_num_frames_weights("1,1", 3)


def test_the_draw_is_reproducible_and_honours_zero_weights():
    args = _args(weights=(0.0, 1.0, 0.0))
    assert {weighted_num_frames(args, Sample(), seed) for seed in range(32)} == {120}
    uniform = _args()
    draws = [weighted_num_frames(uniform, Sample(), seed) for seed in range(64)]
    assert draws == [weighted_num_frames(uniform, Sample(), seed) for seed in range(64)]
    assert set(draws) == {96, 120, 192}


def test_a_group_shares_one_length_on_request_and_samples():
    group = [Sample(prompt="p") for _ in range(3)]
    sampling_params = {"num_frames": 120}

    drawn = apply_num_frames_strategy(
        _args(weights=(0.0, 0.0, 1.0)),
        group,
        sampling_params,
        num_frames_strategy_fn=weighted_num_frames,
        train_pipeline_config_cls=_Video,
        seed=0,
    )

    assert drawn == 192
    assert sampling_params["num_frames"] == 192
    assert [sample.num_frames for sample in group] == [192] * 3


@pytest.mark.parametrize("drawn", [120.5, 120.0, "120"])
def test_a_strategy_must_return_an_integer(drawn):
    with pytest.raises(TypeError):
        apply_num_frames_strategy(
            Namespace(),
            [Sample()],
            {},
            num_frames_strategy_fn=lambda args, sample, seed: drawn,
            train_pipeline_config_cls=_Video,
            seed=0,
        )


def test_a_custom_length_the_family_rejects_fails_before_the_request():
    group = [Sample(prompt="p")]
    sampling_params = {"num_frames": 120}

    def zero(args, sample, seed):
        return 0

    with pytest.raises(ValueError, match="num-frames strategy zero gives 0 frames"):
        apply_num_frames_strategy(
            Namespace(),
            group,
            sampling_params,
            num_frames_strategy_fn=zero,
            train_pipeline_config_cls=_Video,
            seed=0,
        )
    assert sampling_params["num_frames"] == 120 and group[0].num_frames is None


@pytest.mark.parametrize(
    ("config", "num_frames", "rendered", "ok"),
    [
        (_Video, 120, 120, True),
        (_Video, 120, 96, False),
        # 120 frames snap up to 124 on a 17n+5 grid
        (_AlignsUp, 120, 124, True),
        (_AlignsUp, 120, 120, False),
    ],
)
def test_a_decoded_output_must_have_the_drawn_length(config, num_frames, rendered, ok):
    sample = Sample(prompt="p", generated_output=torch.zeros(3, rendered, 8, 16))
    sample.num_frames = num_frames
    if ok:
        check_generated_num_frames([sample], config)
    else:
        with pytest.raises(ValueError, match=f"returned {rendered} frames for a {num_frames}-frame request"):
            check_generated_num_frames([sample], config)


def test_an_undrawn_or_undecoded_sample_is_not_checked():
    # a fixed-length run, and an engine that skipped the decode (no reward reads the media)
    fixed = Sample(prompt="p", generated_output=torch.zeros(3, 7, 8, 16))
    undecoded = Sample(prompt="p")
    undecoded.num_frames = 120
    check_generated_num_frames([fixed, undecoded], None)


async def test_a_training_group_draws_its_length_after_its_canvas_and_eval_does_not(monkeypatch):
    """The length strategy sees the canvas the resolution strategy drew for the group (a token budget: a square
    canvas may run longer), and draws from a seed of its own."""
    seen, seeds = [], {}

    def square_or_wide(args, sample, seed):
        seeds["resolution"] = seed
        return (768, 768) if sample.group_index == 3 else (768, 1344)

    def budget(args, sample, seed):
        seeds["num_frames"] = seed
        return 192 if (sample.height, sample.width) == (768, 768) else 96

    async def generate(args, microgroup, sampling_params, evaluation=False):
        seeds.setdefault("request", sampling_params["seed"])
        seen.append((evaluation, sampling_params.get("num_frames"), [sample.num_frames for sample in microgroup]))
        return microgroup

    async def reward(args, samples):
        return [1.0] * len(samples)

    state = SimpleNamespace(
        semaphore=asyncio.Semaphore(1),
        dp_rank_context=contextlib.nullcontext,
        resolution_strategy_fn=square_or_wide,
        num_frames_strategy_fn=budget,
        train_pipeline_config_cls=type("_GridVideo", (_Video,), {"resolution_granularity": 16}),
    )
    monkeypatch.setattr(rollout_module, "GenerateState", lambda args: state)
    monkeypatch.setattr(rollout_module, "generate_microgroup", generate)
    monkeypatch.setattr(rollout_module, "batched_async_rm", reward)
    monkeypatch.setattr(rollout_module.hooks, "record_trajectory", lambda sample: None)
    args = Namespace(
        custom_generate_function_path=None,
        group_rm=False,
        n_samples_per_prompt=2,
        rollout_seed=7,
        rollout_microgroup_size=1,
    )

    await rollout_module.generate_and_rm_group(args, [Sample(index=i, group_index=3) for i in (0, 1)], {})
    await rollout_module.generate_and_rm_group(args, [Sample(index=i, group_index=5) for i in (0, 1)], {})
    await rollout_module.generate_and_rm_group(
        args, [Sample(index=i, group_index=4) for i in (0, 1)], {"num_frames": 120}, evaluation=True
    )

    # every microgroup of a training group takes the one draw; eval keeps the run's length
    assert seen == [
        (False, 192, [192]),
        (False, 192, [192]),
        (False, 96, [96]),
        (False, 96, [96]),
        (True, 120, [None]),
        (True, 120, [None]),
    ]
    assert len({seeds["resolution"], seeds["num_frames"], seeds["request"]}) == 3
