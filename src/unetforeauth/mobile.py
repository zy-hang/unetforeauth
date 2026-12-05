"""Sec. V-D: fixed-shape export and stage-by-stage local CPU microbenchmark."""

import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .encoding import encode, observed_input, protocol_error


def export_model(model, c, out, fmt):
    dest = Path(out)
    if dest.exists():
        raise FileExistsError(dest)
    x = observed_input(torch.zeros(1, c.m, 6), c.p, c.kind, c.value_range)
    with torch.no_grad():
        ep = torch.export.export(model.eval(), (x,))
        # Check before serialization (weights and static shape are user-specific).
        probe = torch.randn_like(x)
        torch.testing.assert_close(ep.module()(probe), model(probe))
    if fmt == "torch":
        torch.export.save(ep, dest)
        return
    if fmt != "xnnpack":
        raise ValueError("unknown format")
    try:
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
            XnnpackPartitioner,
        )
        from executorch.exir import to_edge_transform_and_lower
    except ImportError as exc:
        raise RuntimeError(
            "Install an ExecuTorch build matched to your PyTorch version in a separate export environment."
        ) from exc
    lowered = to_edge_transform_and_lower(
        ep, partitioner=[XnnpackPartitioner()]
    ).to_executorch()
    dest.write_bytes(lowered.buffer)


@torch.inference_mode()
def profile(model, c, repeats):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    samples = []
    n = c.m + c.p
    for k in range(repeats + 3):
        raw = torch.randn(1, n, 6)
        a = perf_counter_ns()
        x = observed_input(raw[:, : c.m], c.p, c.kind, c.value_range)
        b = perf_counter_ns()
        out = model(x)
        d = perf_counter_ns()
        y = encode(raw, c.kind, c.value_range)
        e = perf_counter_ns()
        (protocol_error(out, y, c.m, c.score_future_weight).double() < 0.5).item()
        f = perf_counter_ns()
        if k >= 3:
            samples.append((np.array([b - a, d - b, e - d, f - e]) * 1e-6).tolist())
    v = np.array(samples)
    before = v[:, :2].sum(1)
    after = v[:, 2:].sum(1)
    # Forecast is an objective, not a shorter sensing period. An overrun in
    # preprocessing + inference also delays a serial post-window scoring path.
    post = np.maximum(0, before - 1000 * c.p / 100) + after
    stages = ("observed_encode", "network", "reference_encode", "score_and_compare")
    shares = v.sum(0) / v.sum()
    return {
        "compute_stage_fractions": dict(zip(stages, shares.tolist())),
        "gaf_pipeline_compute_fraction": float(shares[0] + shares[2])
        if c.kind != "raw"
        else None,
        "encoding": c.kind,
        "platform": platform.platform(),
        "backend": "eager CPU (not Android)",
        "threads": torch.get_num_threads(),
        "repetitions": repeats,
        "parameters": sum(p.numel() for p in model.parameters()),
        "sensing_ms": 10 * n,
        "mean_ms": dict(
            zip(
                ("observed_encode", "network", "reference_encode", "score_and_compare"),
                v.mean(0).tolist(),
            )
        ),
        "total_compute_mean_ms": float(v.sum(1).mean()),
        "estimated_post_window_ms": float(post.mean()),
        "estimated_decision_ms": float(10 * n + post.mean()),
        "p95_compute_ms": float(np.quantile(v.sum(1), 0.95)),
    }
