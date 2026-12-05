"""Two-stage, in-process reference verifier. No sensor/network/OS control."""

import math
from dataclasses import dataclass

import torch

from .encoding import encode, observed_input, protocol_error


@dataclass(frozen=True)
class PendingWindow:
    prefix: torch.Tensor
    output: torch.Tensor
    future: int
    kind: str
    value_range: str


@torch.inference_mode()
def begin(model, prefix, future, kind="gasf", value_range="unit"):
    """t1: retain precisely this sample prefix for the later reference path.
    Caller supplies [B,m,6] on the model device, model in evaluation mode.
    No threshold decision is possible here. A copy protects against a ring
    buffer being overwritten while more sensor readings arrive.
    """
    if model.training or not torch.isfinite(prefix).all():
        raise ValueError("use eval mode and finite observed samples")
    raw = prefix.detach().clone()
    return PendingWindow(
        raw,
        model(observed_input(raw, future, kind, value_range)),
        future,
        kind,
        value_range,
    )


@torch.inference_mode()
def finish(pending, later, tau, *, score_future_weight=1.0):
    """At t2, score the prediction against the completed current window.
    Session routing and timestamp continuity are caller responsibilities. Return
    a decision, never lock a real device. This is not a freshness protocol.
    """
    b, _, c = pending.prefix.shape
    if (
        later.shape != (b, pending.future, c)
        or not torch.isfinite(later).all()
        or not math.isfinite(tau)
    ):
        raise ValueError("incomplete/nonfinite continuation or threshold")
    full = torch.cat([pending.prefix, later], dim=1)
    err = protocol_error(
        pending.output,
        encode(full, pending.kind, pending.value_range),
        pending.prefix.size(1),
        score_future_weight,
    )
    return err, err.double() < tau
