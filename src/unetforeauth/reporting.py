"""Run provenance and macro summaries; do not infer a phone model from the host."""

import importlib.metadata as md
import json
import os
import platform
from pathlib import Path
import subprocess

import numpy as np
import torch


def version(package):
    try:
        return md.version(package)
    except md.PackageNotFoundError:
        return None


def host_info(device):
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            cpu = (
                subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
                ).strip()
                or cpu
            )
        except (OSError, subprocess.SubprocessError):
            pass
    elif platform.system() == "Linux" and Path("/proc/cpuinfo").is_file():
        cpu = next(
            (
                l.split(":", 1)[1].strip()
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")
            ),
            cpu,
        )
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        ram = ram if ram > 0 else None
    except (AttributeError, ValueError, OSError):
        ram = None
    d = torch.device(device)
    gpu = (
        torch.cuda.get_device_name(d)
        if d.type == "cuda"
        else (
            cpu + " integrated GPU"
            if d.type == "mps" and platform.machine() == "arm64"
            else None
        )
    )
    return dict(
        cpu=cpu,
        training_gpu=gpu,
        ram_bytes=ram,
        os=platform.platform(),
        executorch=version("executorch"),
        scipy=version("scipy"),
    )


def source_info(data, metadata=None):
    path = Path(data) / "source.json"
    info = (
        json.loads(path.read_text())
        if path.exists()
        else {
            "source": "unspecified",
            "grid_hz": 100,
            "cadence_check": "not verified (prepacked arrays)",
        }
    )
    if metadata:
        supplied = json.loads(Path(metadata).read_text())
        fields = {"device_model", "sensor_models", "firmware", "collection_app_version"}
        if (
            not isinstance(supplied, dict)
            or set(supplied) - fields
            or not all(isinstance(v, str) and v.strip() for v in supplied.values())
        ):
            raise ValueError(
                "metadata must contain only nonempty hardware/app strings: "
                + ", ".join(sorted(fields))
            )
    else:
        supplied = {}
    return {
        **info,
        "collection_hardware": {
            k: supplied.get(k)
            for k in (
                "device_model",
                "sensor_models",
                "firmware",
                "collection_app_version",
            )
        },
    }


def cohort(results):
    """Equal weight per enrolled user. Never average thresholds or counts as rates."""
    methods = {}
    for method in ("offline", "crossfit", "legitimate_mean", "legitimate_only"):
        keys = ("far", "frr", "accuracy", "f1") + (
            ("eer",) if method == "offline" else ()
        )
        rows = {u: {k: r[method][k] for k in keys} for u, r in results.items()}
        macro = {}
        for k in keys:
            values = [r[k] for r in rows.values()]
            macro[k] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            }
        methods[method] = dict(per_user=rows, macro=macro)
    return dict(
        operating_points=methods,
        operating_point_groups={
            "uses_impostors": ["offline", "crossfit"],
            "genuine_only": ["legitimate_mean", "legitimate_only"],
        },
        threshold_sources={
            "offline": "descriptive: genuine and impostor scores in evaluation fold",
            "crossfit": "requires impostors: other evaluation folds",
            "legitimate_mean": "genuine enrollment errors only (mean)",
            "legitimate_only": "genuine enrollment errors only (preset quantile)",
        },
        **methods["offline"],
        units="fractions",
        users=len(results),
        default_deployment="legitimate_mean",
        legacy_fields="per_user/macro are descriptive offline EER operating points",
    )
