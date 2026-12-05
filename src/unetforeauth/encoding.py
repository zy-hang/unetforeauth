"""Causal encoders (Secs. IV-B, V-A, V-C). Raw tensors are [batch,time,6]."""

import torch
import torch.nn.functional as F


def normalize(raw, value_range="unit"):
    """Min/max per example and channel, *only* over the supplied time axis.

    R1.2/R2.1: never pass the complete window here when building model input.
    A constant axis has undefined min-max normalization; our explicit convention
    sets it to zero in either range. Do not discard valid extrema on other axes.
    """
    if raw.ndim != 3 or raw.shape[-1] != 6 or raw.shape[1] < 1:
        raise ValueError("expected [batch, positive time, six axes]")
    if value_range not in ("unit", "signed"):
        raise ValueError("range must be unit or signed")
    x = raw.float().transpose(1, 2)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    span = hi - lo
    z = (x - lo) / torch.where(span > 0, span, torch.ones_like(span))
    if value_range == "signed":
        z = 2 * z - 1
    return torch.where(span > 0, z, torch.zeros_like(z)).clamp(-1, 1)


def encode(raw, kind="gasf", value_range="unit"):
    """GASF cos(phi_i+phi_j) / GADF sin(phi_i-phi_j), without arccos.

    R1.8: these are angular encodings, not ordinary real Gram inner products.
    GADF is antisymmetric by construction; its zero diagonal alone does not
    imply that the complete min-max-normalized signal cannot be recovered.
    raw is the time-domain ablation: returns [B,C,T] instead of [B,C,T,T].
    """
    x = normalize(raw, value_range)
    if kind == "raw":
        return x
    s = (1 - x.square()).clamp_min(0).sqrt()
    xi, xj, si, sj = x.unsqueeze(-1), x.unsqueeze(-2), s.unsqueeze(-1), s.unsqueeze(-2)
    if kind == "gasf":
        return xi * xj - si * sj
    if kind == "gadf":
        return si * xj - xi * sj
    raise ValueError(f"unknown representation: {kind}")


def observed_input(prefix, future, kind="gasf", value_range="unit"):
    """The t1 API deliberately has no argument for future measurements.

    Eqs. 7-8: keep the entire m x m observed block. Right/bottom padding
    zeros *both* cross blocks as well as the p x p future block. No extra
    mask channel is supplied to the six-channel network.
    """
    if future < 0:
        raise ValueError("negative forecast horizon")
    image = encode(prefix, kind, value_range)
    pads = (0, future) if kind == "raw" else (0, future, 0, future)
    return F.pad(image, pads)


def training_pair(window, m, kind="gasf", value_range="unit"):
    if not 0 < m <= window.size(1):
        raise ValueError("observed length must fit within the window")
    return (
        observed_input(window[:, :m], window.size(1) - m, kind, value_range),
        encode(window, kind, value_range),
    )


def window_errors(prediction, reference):
    """Eqs. 9-10: one unweighted full-tensor MSE per window, not forecast-only."""
    if prediction.shape != reference.shape:
        raise ValueError(
            "shape mismatch; implicit broadcasting is not an authentication score"
        )
    return (prediction - reference).square().flatten(1).mean(1)
