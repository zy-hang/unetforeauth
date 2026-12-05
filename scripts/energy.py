"""Summarize actual paired phone runs: run,mode,start_pct,end_pct,minutes.

Example header only (no instrument readings are bundled). mode is on/off.
Every replicate needs both conditions at 150 minutes and a fully charged start.
Brightness, activity, thermal state and charging during a run are controlled
by the experimenter; battery percentage is not a watt-hour measurement.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path


def summarize(path):
    pairs = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            key, mode = r["run"], r["mode"]
            a, b, t = map(float, (r["start_pct"], r["end_pct"], r["minutes"]))
            if (
                not key
                or mode not in ("on", "off")
                or not (0 <= b <= a == 100)
                or t != 150
            ):
                raise ValueError(
                    "expected paired on/off runs, 100% initial charge and duration 150 minutes"
                )
            row = pairs.setdefault(key, {})
            if mode in row:
                raise ValueError("duplicate replicate/condition")
            row[mode] = a - b
    if not pairs or any(set(r) != {"on", "off"} for r in pairs.values()):
        raise ValueError("missing paired observations")
    out = {
        mode: statistics.mean(r[mode] for r in pairs.values()) for mode in ("on", "off")
    }
    delta = [r["on"] - r["off"] for r in pairs.values()]
    return {
        "n_pairs": len(delta),
        "paper_repeat_count_matched": len(delta) == 5,
        "mean_consumption_pct": out,
        "mean_extra_percentage_points": statistics.mean(delta),
        "sd_extra_points": statistics.stdev(delta) if len(delta) > 1 else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    args = parser.parse_args()
    print(json.dumps(summarize(args.csv), indent=2))
