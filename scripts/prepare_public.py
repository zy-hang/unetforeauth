"""Convert manually downloaded UCI HAR or WISDM phone recordings to subject arrays."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from itertools import groupby, zip_longest
from pathlib import Path

import numpy as np

GRID = np.arange(200, dtype=float) / 100.0
CHANNELS = (
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
)


def causal_grid(grid, timestamps, values):
    """Zero-order hold: never borrow a native sample later than the grid time."""
    idx = np.searchsorted(timestamps, grid, side="right") - 1
    if (idx < 0).any() or grid[-1] > timestamps[-1]:
        raise ValueError("grid outside recording")
    return values[idx]


def har(root):
    """Keep alternating frames within each contiguous subject/activity run."""
    data = defaultdict(list)
    times = np.arange(128) / 50.0
    for split in ("train", "test"):
        base = root / split
        with ExitStack() as stack:
            files = [base / f"subject_{split}.txt", base / f"y_{split}.txt"]
            files += [base / "Inertial Signals" / f"{c}_{split}.txt" for c in CHANNELS]
            streams = [stack.enter_context(p.open()) for p in files]
            prev, index = None, 0
            for rows in zip_longest(*streams):
                if any(r is None for r in rows):
                    raise ValueError(f"Inconsistent row counts in {split}")
                key = (int(rows[0]), int(rows[1]))
                index = index + 1 if key == prev else 0
                prev = key
                if index % 2:
                    continue
                axes = [np.fromstring(line, sep=" ") for line in rows[2:]]
                if any(len(x) != 128 or not np.isfinite(x).all() for x in axes):
                    raise ValueError(f"Invalid inertial frame for subject {key[0]}")
                frame = np.stack([causal_grid(GRID, times, x) for x in axes], axis=1)
                data[f"har-{key[0]:02d}"].append(frame.astype("float32"))
    yield from sorted(data.items())


def segments(path, subject):
    """Index contiguous, strictly increasing timestamp intervals by activity."""

    def rows():
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                uid, activity, stamp, x, y, z = line.strip().rstrip(";").split(",")
                if uid != subject:
                    raise ValueError(f"Unexpected subject in {path.name}")
                yield activity, int(stamp), (float(x), float(y), float(z))

    groups = defaultdict(list)
    for act, group in groupby(rows(), key=lambda r: r[0]):
        times, values = [], []
        for _, t, xyz in group:
            if times and not 0 < t - times[-1] <= 250_000_000:
                groups[act].append((np.array(times), np.array(values)))
                times, values = [], []
            if not np.isfinite(xyz).all():
                if times:
                    groups[act].append((np.array(times), np.array(values)))
                times, values = [], []
                continue
            times.append(t)
            values.append(xyz)
        if times:
            groups[act].append((np.array(times), np.array(values)))
    return groups


def wisdm(root):
    base = root / "raw" / "phone"
    paths = sorted((base / "accel").glob("data_*_accel_phone.txt"))
    if not paths:
        raise ValueError("Expected raw/phone/accel/data_<id>_accel_phone.txt")
    offset = np.arange(200, dtype=np.int64) * 10_000_000
    for path in paths:
        uid = path.name.split("_")[1]
        a = segments(path, uid)
        g = segments(base / "gyro" / f"data_{uid}_gyro_phone.txt", uid)
        frames = []
        for act in sorted(a.keys() & g.keys()):
            # Refuse overlapping segments after a clock reset: timestamps alone
            # would not uniquely identify contemporaneous recordings.
            for items in (a[act], g[act]):
                if any(i[0][-1] >= j[0][0] for i, j in zip(items, items[1:])):
                    raise ValueError(
                        f"Ambiguous timestamps: subject {uid}, activity {act}"
                    )
            i = j = 0
            while i < len(a[act]) and j < len(g[act]):
                at, av = a[act][i]
                gt, gv = g[act][j]
                start, end = max(at[0], gt[0]), min(at[-1], gt[-1])
                for t0 in range(int(start), int(end - offset[-1]) + 1, 2_000_000_000):
                    frame = [
                        causal_grid(offset, t - t0, v[:, k])
                        for t, v in ((at, av), (gt, gv))
                        for k in range(3)
                    ]
                    frames.append(np.stack(frame, axis=1).astype("float32"))
                i += int(at[-1] <= gt[-1])
                j += int(gt[-1] <= at[-1])
        yield f"wisdm-{uid}", frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["uci-har", "wisdm"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    loader = har if args.dataset == "uci-har" else wisdm
    # The default five-fold protocol requires ten held-out genuine windows.
    subjects = skipped = windows_kept = 0
    args.out.mkdir(parents=True, exist_ok=False)
    for subject, frames in loader(args.root):
        if len(frames) < 50:
            skipped += 1
            print(f"Skipping {subject}: only {len(frames)} complete windows")
            continue
        windows = np.asarray(frames[:3000], dtype="float32")
        np.save(args.out / f"{subject}.npy", windows, allow_pickle=False)
        windows_kept += len(windows)
        subjects += 1
        print(f"{subject}: {len(windows)} windows")
    (args.out / "source.json").write_text(
        json.dumps(
            {
                "source": args.dataset,
                "grid_hz": 100,
                "nominal_source_hz": 50 if args.dataset == "uci-har" else 20,
                "subjects_retained": subjects,
                "subjects_skipped_too_short": skipped,
                "windows_retained": windows_kept,
                "cadence_check": "vendor frames; assumes 50 Hz"
                if args.dataset == "uci-har"
                else "timestamp order, overlap and gap checks; nominal 20 Hz",
            },
            indent=2,
        )
        + "\n"
    )
    if subjects < 2:
        raise SystemExit(
            "Need at least two subjects with 50 complete windows each for evaluation."
        )


if __name__ == "__main__":
    main()
