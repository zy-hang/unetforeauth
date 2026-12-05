"""CLI: prepare data, fit a subject/cohort, inspect paired results, export, or profile."""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data import demo, load_users, pack
from .metrics import compare_paired, evaluate
from .reporting import source_info, host_info, cohort
from .train import Config, dump, fit_user, restore


def configure(args):
    values = json.loads(Path(args.config).read_text()) if args.config else {}
    for arg in args.set:
        name, sep, value = arg.partition("=")
        if not sep or name not in asdict(Config()):
            raise ValueError(f"expected a known config key=value, got {arg}")
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        values[name] = value
    cfg = Config(**values)
    cfg.check()
    return cfg


def run(args):
    c = configure(args)
    users = load_users(args.data)
    out = Path(args.out)
    selected = sorted(users) if args.owner == "all" else [args.owner]
    if not set(selected) <= set(users):
        raise ValueError("unknown owner")
    out.mkdir(parents=True, exist_ok=False)
    dump(
        out / "environment.json",
        {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "device": args.device,
            "threads": torch.get_num_threads(),
            "host": host_info(args.device),
            "data": source_info(args.data, args.collection_metadata),
            "config": asdict(c),
        },
    )
    report = {}
    for owner in selected:
        report[owner] = fit_user(users, owner, c, args.device, out / owner)
        r = report[owner]
        print(
            f"{owner}: genuine-mean FAR={r['legitimate_mean']['far']:.4f}, "
            f"FRR={r['legitimate_mean']['frr']:.4f}; offline EER={r['offline']['eer']:.4f}",
            flush=True,
        )
    dump(out / "cohort.json", cohort(report))


def paired(args):
    def load(path):
        rows = json.loads(Path(path).read_text())["per_user"]
        return {u: r["eer"] for u, r in rows.items()}

    comps = {}
    for spec in args.alternative:
        name, sep, path = spec.partition("=")
        if not sep or name in comps:
            raise ValueError("supply unique method=cohort.json entries")
        comps[name] = load(path)
    return compare_paired(load(args.reference), comps)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    sp = p.add_subparsers(dest="command", required=True)
    a = sp.add_parser("demo", help="make synthetic software-test windows")
    a.add_argument("--out", required=True)
    a.add_argument("--users", type=int, default=3)
    a.add_argument("--windows", type=int, default=100)
    a = sp.add_parser(
        "pack", help="pack aligned session CSVs into local subject arrays"
    )
    a.add_argument("--data", required=True)
    a.add_argument("--out", required=True)
    a = sp.add_parser("run", help="train, select checkpoint, score and calibrate")
    a.add_argument("--data", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--owner", default="all")
    a.add_argument("--device", default="cpu")
    a.add_argument("--config")
    a.add_argument(
        "--collection-metadata",
        metavar="JSON",
        help="Optional nonidentifying source hardware/app metadata (JSON file)",
    )
    a.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = sp.add_parser("paired", help="two-sided paired Wilcoxon with Holm correction")
    a.add_argument("--reference", required=True)
    a.add_argument("--alternative", action="append", required=True)
    a = sp.add_parser(
        "evaluate",
        help="score external .npz genuine/impostor vectors plus genuine calibration (or validation) scores; lower = more genuine",
    )
    a.add_argument("--scores", required=True)
    a.add_argument("--folds", type=int, default=5)
    a.add_argument("--seed", type=int, default=42)
    a = sp.add_parser(
        "export",
        help="export batch-1 inference network; not preprocessing or Android app",
    )
    a.add_argument("--model", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--format", choices=["torch", "xnnpack"], default="torch")
    a = sp.add_parser(
        "profile", help="host timings from locally generated inputs; no phone metrics"
    )
    a.add_argument("--model", required=True)
    a.add_argument("--repeats", type=int, default=20)
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.command == "demo":
        demo(args.out, args.users, args.windows)
    elif args.command == "pack":
        pack(args.data, args.out)
    elif args.command == "run":
        run(args)
    elif args.command == "paired":
        print(json.dumps(paired(args), indent=2))
    elif args.command == "evaluate":
        with np.load(args.scores, allow_pickle=False) as data:
            result = evaluate(
                data["genuine"],
                data["impostor"],
                data["calibration"]
                if "calibration" in data.files
                else data["validation"],
                args.folds,
                args.seed,
            )
        print(json.dumps(result, indent=2))
    elif args.command in ("export", "profile"):
        from .mobile import export_model, profile

        model, c = restore(args.model)
        if args.command == "export":
            export_model(model, c, args.out, args.format)
        else:
            print(json.dumps(profile(model, c, args.repeats), indent=2))


if __name__ == "__main__":
    main()
