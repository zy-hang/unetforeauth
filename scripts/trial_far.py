"""Offline aggregation ONLY of decisions from an authorized independent evaluation.
No sensor access, signal synthesis, device replay, threshold search, or user traces.
One CSV row = one held-out attack attempt. Importing a label cannot prove provenance.
"""

import argparse
import csv
import json
import math
import hashlib
import re
from decimal import Decimal
from pathlib import Path
from collections import defaultdict


TYPES = {
    "zero_effort",
    "human_mimic",
    "generative",
    "replay",
    "sensor_spoof",
    "adversarial",
}


FIELDS = (
    "owner",
    "actor",
    "trial_id",
    "type",
    "level",
    "split",
    "score",
    "actor_source_ref",
    "authorization_ref",
    "model_sha256",
)


def read_trials(stream):
    reader = csv.DictReader(stream)
    if sorted(reader.fieldnames or ()) != sorted(FIELDS):
        raise ValueError("expected unique CSV columns: " + ",".join(FIELDS))
    yield from reader


def digest(path):
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    except OSError as exc:
        raise ValueError(
            "missing or unreadable scoring checkpoint: " + str(path)
        ) from exc
    return h.hexdigest()


def normalized_level(text):
    if text.lower() == "none":
        return "none"
    if not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,12})?%?", text):
        raise ValueError("level must be a nonnegative decimal, a percent, or none")
    v = Decimal(text.rstrip("%"))
    return format((v / 100 if text.endswith("%") else v).normalize(), "f")


def summarize(rows, run, calibration="legitimate_mean"):
    if calibration not in ("legitimate_mean", "legitimate_only"):
        raise ValueError("select a pre-fixed enrollment-only threshold")
    seen, thresholds, groups = set(), {}, defaultdict(lambda: [0, 0])
    fingerprints = {}
    for row in rows:
        if set(row) != set(FIELDS) or any(
            row[k] is None or not str(row[k]).strip() for k in FIELDS
        ):
            raise ValueError("invalid trial row: missing, extra or empty columns")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", row["model_sha256"]):
            raise ValueError("invalid checkpoint fingerprint")
        u, actor, trial, typ, level = (
            row[k].strip() for k in ("owner", "actor", "trial_id", "type", "level")
        )
        if (
            not all((u, actor, trial, level))
            or u != Path(u).name
            or u in {".", ".."}
            or typ not in TYPES
        ):
            raise ValueError("invalid pseudonym, trial ID, level or trial type")
        if not all(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,95}", row[k])
            for k in ("actor_source_ref", "authorization_ref")
        ):
            raise ValueError("expected short opaque source/authorization references")
        level = normalized_level(level)
        if typ in {"human_mimic", "zero_effort"} and u == actor:
            raise ValueError("cross-identity trials require distinct actor and target")
        if row["split"] != "heldout_attack" or (u, trial) in seen:
            raise ValueError("expected unique, held-out attack attempts only")
        seen.add((u, trial))
        if u not in thresholds:
            report = json.loads((Path(run) / u / "report.json").read_text())
            if report["owner"] != u:
                raise ValueError("report/owner mismatch")
            thresholds[u] = float(report[calibration]["tau"])
            fingerprints[u] = digest(Path(run) / u / "model.pt")
        if fingerprints[u] != row["model_sha256"].lower():
            raise ValueError(
                "supplied scoring checkpoint does not match enrolled model"
            )
        score, tau = float(row["score"]), thresholds[u]
        if not all(math.isfinite(v) and v >= 0 for v in (score, tau)):
            raise ValueError("expected finite nonnegative MSE and threshold")
        counts = groups[(typ, level, u)]
        counts[0] += int(score < tau)
        counts[1] += 1
    if not seen:
        raise ValueError("no attack trials supplied")
    merged = defaultdict(list)
    for (typ, level, _), counts in groups.items():
        merged[typ, level].append(counts)

    def report(key, counts):
        a, n = map(sum, zip(*counts))
        return dict(
            type=key[0],
            level=key[1],
            accepted=a,
            attempts=n,
            owners=len(counts),
            attack_only_far=a / n,
            macro_owner_far=sum(x / y for x, y in counts) / len(counts),
        )

    return dict(
        calibration=calibration,
        units="fractions",
        scope="supplied held-out attack scores only",
        rows=[report(k, v) for k, v in sorted(merged.items())],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True)
    p.add_argument("--run", required=True)
    p.add_argument(
        "--calibration",
        default="legitimate_mean",
        choices=["legitimate_mean", "legitimate_only"],
    )
    a = p.parse_args()
    with open(a.csv, newline="", encoding="utf-8-sig") as f:
        print(json.dumps(summarize(read_trials(f), a.run, a.calibration), indent=2))
