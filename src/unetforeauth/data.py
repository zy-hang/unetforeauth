"""Session-local windowing and deterministic subject-specific partitions (VI-A/B)."""

import csv
import hashlib
from pathlib import Path

import numpy as np

AXES = ("ax", "ay", "az", "gx", "gy", "gz")


def rng_for(seed, *parts):
    key = "\0".join(map(str, (seed, *parts))).encode()
    return np.random.default_rng(
        int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    )


def read_session(path, fs=100):
    """CSV is already aligned at fs; optional seconds timestamps are checked.
    Do not interpolate long gaps or concatenate unrelated activities silently.
    With no timestamps, alignment and cadence are a responsibility of the caller.
    """
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(AXES).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name}: missing six-axis header {AXES}")
        rows, times = [], []
        for row in reader:
            rows.append([float(row[a]) for a in AXES])
            if "timestamp_s" in row:
                times.append(float(row["timestamp_s"]))
    x = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    if not np.isfinite(x).all():
        raise ValueError(f"{path.name}: nonfinite sensor data")
    if times and (
        not np.isfinite(times).all()
        or not np.allclose(np.diff(times), 1 / fs, rtol=0.2, atol=1e-6)
    ):
        raise ValueError(
            f"{path.name}: timestamp discontinuity; align/resample before import"
        )
    return x


def pack(data_root, out, capacity=3000, fs=100):
    """Only complete non-overlapping 200-sample base windows, first 100 min/user.
    Each participant directory has lexically chronological session filenames.
    Discard incomplete tails *within* a session; no window crosses a boundary.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    files = 0
    for folder in sorted(Path(data_root).iterdir()):
        if not folder.is_dir():
            continue
        blocks, remaining = [], capacity
        for session in sorted(folder.glob("*.csv")):
            x = read_session(session, fs)
            k = min(len(x) // 200, remaining)
            if k:
                blocks.append(x[: k * 200].reshape(k, 200, 6))
                remaining -= k
            if not remaining:
                break
        if blocks:
            np.save(
                out / (folder.name + ".npy"), np.concatenate(blocks), allow_pickle=False
            )
            files += 1
    if files == 0:
        raise ValueError("no sessions with a complete 200-sample window")


def load_users(root):
    users = {}
    for path in sorted(Path(root).glob("*.npy")):
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            a.ndim != 3
            or a.shape[1:] != (200, 6)
            or a.dtype.kind != "f"
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"{path.name}: expected finite floating [windows,200,6]")
        users[path.stem] = a
    if len(users) < 2:
        raise ValueError("evaluation needs at least two pseudonymous subjects")
    return users


def partition(users, owner, seed=42, train_volume=None, folds=5):
    """IDs, not image tensors. Split before truncating/encoding for fair ablations.

    Enrollment is 80%, with 10% of enrollment reserved for early stopping.
    A volume cap refers to *enrollment* before that reservation. To preserve
    the 80:20 ratio (VI-G), also cap the test pool. All controls use the same
    seeded permutation. Impostor windows never enter model.fit or early stop.
    """
    ix = rng_for(seed, owner, "owner").permutation(len(users[owner]))
    n_enroll = 4 * len(ix) // 5 if train_volume is None else train_volume
    if n_enroll > 4 * len(ix) // 5 or n_enroll < 3:
        raise ValueError("insufficient genuine data for requested enrollment volume")
    # Use a fixed disjoint test reservoir even when enrollment volume changes.
    cut = 4 * len(ix) // 5
    test = ix[cut:] if train_volume is None else ix[cut : cut + n_enroll // 4]
    n_val = max(1, round(n_enroll * 0.1))
    n_pos = len(test) - len(test) % 2
    if n_pos // 2 < folds:
        raise ValueError("need at least two genuine test windows per threshold fold")
    neg = [(u, i) for u in sorted(users) if u != owner for i in range(len(users[u]))]
    if len(neg) < n_pos // 2:
        raise ValueError(
            "insufficient impostor windows for 2:1 positive:negative evaluation"
        )
    chosen = rng_for(seed, owner, "impostors").choice(
        len(neg), n_pos // 2, replace=False
    )
    refs = lambda ids: [(owner, int(i)) for i in ids]
    return {
        "train": refs(ix[n_val:n_enroll]),
        "validation": refs(ix[:n_val]),
        "genuine": refs(test[:n_pos]),
        "impostor": [neg[i] for i in chosen],
    }


def demo(out, count=3, windows=100, seed=42):
    """Independent artificial six-axis signals for software testing, not study data."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    t = np.arange(200)[None, :, None] / 100
    for u in range(count):
        r = rng_for(seed, "synthetic", u)
        f = r.uniform(0.6, 2.8, (1, 1, 6)) + 0.5 * u
        phase = r.uniform(0, 2 * np.pi, (windows, 1, 6))
        x = np.sin(2 * np.pi * t * f + phase) + 0.25 * np.cos(
            2 * np.pi * t * f * 2 + phase
        )
        x += r.normal(0, 0.06, x.shape)
        np.save(out / f"demo-{u + 1:02}.npy", x.astype("float32"), allow_pickle=False)
