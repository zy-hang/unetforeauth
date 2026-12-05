"""One user, one model. The raw 2-second blocks, not precomputed GAFs, live on disk."""

import json
import random
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import partition
from .encoding import training_pair, protocol_error, region_errors
from .metrics import evaluate
from .model import AuthNet


@dataclass(frozen=True)
class Config:
    m: int = 100
    p: int = 20
    kind: str = "gasf"
    value_range: str = "unit"
    architecture: str = "unet"
    width: int = 32
    epochs: int = 100
    batch: int = 128
    lr: float = 1e-3
    decay: float = 0.97
    patience: int = 10
    seed: int = 42
    folds: int = 5
    quantile: float = 0.95
    train_volume: int | None = None
    loss_future_weight: float = 1.0
    score_future_weight: float = 1.0
    separate_calibration: bool = False

    def check(self):
        if not all(
            math.isfinite(w) and w >= 0
            for w in (self.loss_future_weight, self.score_future_weight)
        ):
            raise ValueError("region weights must be finite and nonnegative")
        if not (1 <= self.m and self.p >= 0 and 16 <= self.m + self.p <= 200):
            raise ValueError("require m>0, p>=0, 16<=m+p<=200 (four pooling stages)")
        if (
            min(self.epochs, self.batch, self.width, self.patience) < 1
            or not (0 < self.lr and 0 < self.decay <= 1 and 0 < self.quantile < 1)
            or self.folds < 2
        ):
            raise ValueError("invalid training or calibration settings")
        if (
            self.kind not in ("raw", "gasf", "gadf")
            or self.value_range not in ("signed", "unit")
            or self.architecture not in ("unet", "ae", "resnet-ae")
        ):
            raise ValueError("invalid architecture or encoding")


class RawWindows(Dataset):
    def __init__(self, users, refs, n):
        self.users, self.refs, self.n = users, refs, n

    def __len__(self):
        return len(self.refs)

    def __getitem__(self, j):
        u, i = self.refs[j]
        return torch.from_numpy(
            np.array(self.users[u][i, : self.n], dtype=np.float32, copy=True)
        )


def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def pass_epoch(
    model, loader, c, device, optimizer=None, *, evaluation=False, diagnostics=None
):
    train = optimizer is not None
    model.train(train)
    errors = []
    with torch.set_grad_enabled(train):
        for raw in loader:
            x, y = training_pair(raw.to(device), c.m, c.kind, c.value_range)
            if train:
                optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            err = protocol_error(
                pred,
                y,
                c.m,
                c.score_future_weight if evaluation else c.loss_future_weight,
            )
            if diagnostics is not None:
                for name, (values, cells) in region_errors(pred, y, c.m).items():
                    row = diagnostics.setdefault(
                        name, {"sum": 0.0, "windows": 0, "cells_per_axis": cells}
                    )
                    row["sum"] += values.detach().double().sum().item()
                    row["windows"] += len(values)
            loss = err.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "nonfinite loss; check sensor data and learning rate"
                )
            if train:
                loss.backward()
                optimizer.step()
            errors.append(err.detach().cpu().numpy())
    return np.concatenate(errors)


def fit_user(users, owner, c, device, out):
    """Fit only genuine windows. Test scores do not select weights/checkpoints."""
    c.check()
    torch.manual_seed(c.seed)
    random.seed(c.seed)
    np.random.seed(c.seed)
    split = partition(
        users, owner, c.seed, c.train_volume, c.folds, c.separate_calibration
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "split.json", split)
    dump(out / "config.json", asdict(c))

    def loader(key, shuffle=False):
        return DataLoader(
            RawWindows(users, split[key], c.m + c.p),
            batch_size=c.batch,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(c.seed),
            num_workers=0,
        )

    model = AuthNet(c.architecture, c.kind, c.width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=c.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=c.decay)
    train, valid = loader("train", True), loader("validation")
    best = float("inf")
    stale = 0
    history = []
    for e in range(c.epochs):
        a = float(pass_epoch(model, train, c, device, opt).mean())
        b = float(pass_epoch(model, valid, c, device).mean())
        history.append(
            {
                "epoch": e + 1,
                "lr": opt.param_groups[0]["lr"],
                "train": a,
                "validation": b,
            }
        )
        sched.step()
        if b < best:
            best = b
            stale = 0
            torch.save(
                {
                    "state": model.state_dict(),
                    "config": asdict(c),
                    "owner": owner,
                    "epoch": e + 1,
                },
                out / "model.pt",
            )
        else:
            stale += 1
            if stale >= c.patience:
                break
    dump(out / "history.json", history)
    model.load_state_dict(
        torch.load(out / "model.pt", map_location=device, weights_only=True)["state"]
    )
    calibration_split = "calibration" if c.separate_calibration else "validation"
    regions = {k: {} for k in ("genuine", "impostor", calibration_split)}
    gs, is_, vs = [
        pass_epoch(model, loader(k), c, device, evaluation=True, diagnostics=regions[k])
        for k in regions
    ]
    for group in regions.values():
        for row in group.values():
            row["mean_mse"] = row.pop("sum") / row["windows"]
    dump(out / "regions.json", regions)
    np.savez(out / "scores.npz", genuine=gs, impostor=is_, **{calibration_split: vs})
    result = evaluate(gs, is_, vs, c.folds, c.seed, c.quantile)
    result["protocol"] = dict(
        checkpoint_selection_weight=c.loss_future_weight,
        scoring_weight=c.score_future_weight,
        calibration_split=calibration_split,
        calibration_count=len(vs),
        shares_early_stop_set=not c.separate_calibration,
        calibration_score_sd=float(np.std(vs, dtype=np.float64, ddof=1))
        if len(vs) > 1
        else None,
    )
    result["owner"] = owner
    result["parameters"] = sum(p.numel() for p in model.parameters())
    result["best_validation_mse"] = best
    dump(out / "report.json", result)
    return result


def restore(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    c = Config(**state["config"])
    c.check()
    model = AuthNet(c.architecture, c.kind, c.width).to(device)
    model.load_state_dict(state["state"])
    model.eval()
    return model, c
