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
from unetforeauth.encoding import training_pair, window_errors
from unetforeauth.train import RawWindows, restore


@torch.inference_mode()
def measure(trial, data, seed=42):
    trial = Path(trial)
    model, c = restore(trial / "model.pt")
    torch.set_num_threads(1)
    refs = json.loads((trial / "split.json").read_text())["genuine"]
    tau = json.loads((trial / "report.json").read_text())["legitimate_only"]["tau"]
    samples = RawWindows(load_users(data), refs, c.m + c.p)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))
    # A matched clean/noisy design on the same held-out windows isolates
    # sensitivity. It is not the manuscript's mixed-class simulated test set.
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
                dest.extend(window_errors(model(x), y).tolist())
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
        "calibration": "legitimate_only",
        "rows": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", required=True)
    p.add_argument("--data", required=True)
    a = p.parse_args()
    print(json.dumps(measure(a.trial, a.data), indent=2))
