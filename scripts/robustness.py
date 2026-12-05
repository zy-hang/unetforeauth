"""Offline sensor-noise sensitivity; no device connection, identification or injection.

This tests numerical stability of a trained verifier on held-out genuine data.
It does not create behavioral forgeries or establish imitation/replay resistance.
Only aggregate summaries are emitted; no modified trajectories are saved.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from unetforeauth.data import load_users
from unetforeauth.encoding import training_pair, protocol_error
from unetforeauth.train import RawWindows, restore


@torch.inference_mode()
def measure(trial, data, seed=42, calibration="legitimate_mean"):
    if calibration not in {"legitimate_mean", "legitimate_only"}:
        raise ValueError("choose an enrollment-only threshold")
    trial = Path(trial)
    model, c = restore(trial / "model.pt")
    torch.set_num_threads(1)
    refs = json.loads((trial / "split.json").read_text())["genuine"]
    tau = json.loads((trial / "report.json").read_text())[calibration]["tau"]
    samples = RawWindows(load_users(data), refs, c.m + c.p)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))
    # Pair each noisy measurement with its clean window and keep the threshold fixed.
    result = []
    for sigma in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
        clean_scores = []
        stress_scores = []
        generator = torch.Generator().manual_seed(seed)
        for k in range(0, len(order), c.batch):
            raw = torch.stack([samples[i] for i in order[k : k + c.batch]])
            # Scale by observed per-window axis ranges so sigma is in normalized
            # units; future values do not influence the noise amplitude at t1.
            pre = raw[:, : c.m]
            span = pre.amax(1, keepdim=True) - pre.amin(1, keepdim=True)
            noisy = raw + sigma * span * torch.randn(raw.shape, generator=generator)
            for dest, values in ((clean_scores, raw), (stress_scores, noisy)):
                x, y = training_pair(values, c.m, c.kind, c.value_range)
                dest.extend(
                    protocol_error(model(x), y, c.m, c.score_future_weight).tolist()
                )
        a, b = np.array(clean_scores), np.array(stress_scores)
        result.append(
            {
                "sigma": sigma,
                "windows": len(a),
                "clean_frr": float((a >= tau).mean()),
                "noisy_frr": float((b >= tau).mean()),
                "mean_score_change": float((b - a).mean()),
            }
        )
    return {
        "scope": "sensor noise on genuine windows; not an attack FAR",
        "calibration": calibration,
        "tau": tau,
        "rows": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", required=True)
    p.add_argument("--data", required=True)
    p.add_argument(
        "--calibration",
        choices=["legitimate_mean", "legitimate_only"],
        default="legitimate_mean",
    )
    a = p.parse_args()
    print(json.dumps(measure(a.trial, a.data, calibration=a.calibration), indent=2))
