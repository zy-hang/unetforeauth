"""Print experiment commands by default. --execute explicitly starts a full cohort.

Use from the repository root. Only native implementations are scheduled; no
third-party method is silently replaced with a similarly named architecture.
"""

import argparse
import json
import shlex
import subprocess
from pathlib import Path


def variants(suite):
    lengths = (100, 120, 140, 160, 180)
    horizons = (20, 40, 60, 80, 100)
    if suite == "observed":
        return [{"m": m, "p": 20} for m in range(20, 181, 20)]
    if suite == "horizon":
        return [{"m": 100, "p": p} for p in horizons]
    if suite == "forecast":
        return [{"m": m, "p": p} for m in lengths for p in (0, 20)]
    if suite == "fixed-time":
        return [{"m": m, "p": p} for m, p in ((120, 0), (100, 20), (180, 0), (160, 20))]
    if suite == "encoding":
        return [
            {"m": 180, "p": 20, "kind": k, "value_range": r}
            for k in ("gasf", "gadf")
            for r in ("unit", "signed")
        ]
    if suite == "architecture":
        return [
            {"m": 100, "p": 100, "architecture": a} for a in ("unet", "ae", "resnet-ae")
        ]
    if suite == "volume":
        return [{"m": 180, "p": 20, "train_volume": n} for n in range(1200, 2401, 200)]
    pairs = sorted({(m, 20) for m in lengths} | {(100, p) for p in horizons})
    if suite == "raw":
        return [{"m": m, "p": p, "kind": k} for m, p in pairs for k in ("gasf", "raw")]
    return [
        {"m": m, "p": p, "architecture": a} for m, p in pairs for a in ("unet", "ae")
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "suite",
        choices=[
            "observed",
            "horizon",
            "forecast",
            "fixed-time",
            "encoding",
            "architecture",
            "volume",
            "raw",
            "ae",
        ],
    )
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--owner", default="all")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    runs = {}
    for c in variants(args.suite):
        name = "__".join(f"{k}-{v}" for k, v in c.items())
        command = [
            "unetforeauth",
            "run",
            "--config",
            "configs/paper.json",
            "--data",
            args.data,
            "--out",
            str(Path(args.out) / args.suite / name),
            "--owner",
            args.owner,
            "--device",
            args.device,
        ]
        for k, v in c.items():
            command += ["--set", f"{k}={v}"]
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, check=True)
            path = Path(args.out) / args.suite / name / "cohort.json"
            runs[name] = json.loads(path.read_text())
    if args.execute and args.suite == "fixed-time":
        directory = Path(args.out) / args.suite
        (directory / "comparison.json").write_text(
            json.dumps(fixed_time_report(runs), indent=2) + "\n"
        )


def fixed_time_report(runs):
    from unetforeauth.metrics import compare_paired

    deltas, summary = {}, {}
    ids = None
    for total, m in ((120, 100), (180, 160)):
        control, forecast = runs[f"m-{total}__p-0"], runs[f"m-{m}__p-20"]
        current = set(control["per_user"])
        if (
            not current
            or current != set(forecast["per_user"])
            or (ids is not None and ids != current)
        ):
            raise ValueError(
                "fixed-time comparisons require identical enrolled subjects"
            )
        ids = current
        name = f"{total}_samples"
        # compare_paired subtracts alternatives from the reference zero vector.
        deltas[name] = {
            u: control["per_user"][u]["eer"] - forecast["per_user"][u]["eer"]
            for u in ids
        }
        summary[name] = {
            label: {k: v["macro"] for k, v in r["operating_points"].items()}
            for label, r in [("reconstruction_only", control), ("forecast", forecast)]
        }
    return {
        "units": "fractions",
        "direction": "forecast EER minus reconstruction-only EER",
        "macro_by_budget": summary,
        "n_users": len(ids),
        "paired_wilcoxon_holm": compare_paired({u: 0 for u in ids}, deltas)
        if len(ids) > 1
        else None,
    }


if __name__ == "__main__":
    main()
