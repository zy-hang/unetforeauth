import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

from unetforeauth.encoding import (
    region_errors,
    weighted_error,
    window_errors,
    training_pair,
    protocol_error,
)
from unetforeauth.runtime import begin, finish
from unetforeauth.model import AuthNet
from unetforeauth.metrics import evaluate
from unetforeauth.reporting import cohort
from unetforeauth.train import Config
from unetforeauth.mobile import profile

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("m", [4, 6])
def test_weighted_regions(dim, m):
    x = torch.randn((2, 6) + (6,) * dim)
    r = region_errors(x, torch.zeros_like(x), m)
    assert sum(count for _, count in r.values()) == 6**dim
    torch.testing.assert_close(
        weighted_error(r, 1), window_errors(x, torch.zeros_like(x))
    )
    torch.testing.assert_close(weighted_error(r, 0), r["observed"][0])
    mask = torch.full_like(x, 2)
    if dim == 2:
        mask[..., :m, :m] = 1
    else:
        mask[..., :m] = 1
    torch.testing.assert_close(
        weighted_error(r, 2),
        (x.square() * mask).flatten(1).sum(1) / mask.flatten(1).sum(1),
    )
    assert ("future" not in r) == (m == 6)
    with pytest.raises(ValueError):
        weighted_error(r, float("nan"))


def test_runtime_scoring_control_and_stage_report():
    model = AuthNet(width=2).eval()
    raw = torch.randn(1, 24, 6)
    x, y = training_pair(raw, 20)
    with torch.no_grad():
        expected = protocol_error(model(x), y, 20, 0)
    actual, _ = finish(
        begin(model, raw[:, :20], 4), raw[:, 20:], 0.5, score_future_weight=0
    )
    torch.testing.assert_close(actual, expected)
    timings = profile(model, Config(m=20, p=4, width=2, score_future_weight=0), 1)
    assert sum(timings["compute_stage_fractions"].values()) == pytest.approx(1)
    assert 0 < timings["gaf_pipeline_compute_fraction"] < 1


def test_deployment_does_not_consult_test_scores():
    g, i, v = np.arange(10.0), np.arange(5.0) + 7, np.array([1.0, 3.0, 11.0])
    a, b = evaluate(g, i, v), evaluate(g + 100, i - 5, v)
    for r in (a, b):
        assert r["legitimate_mean"]["tau"] == 5
        assert r["legitimate_only"]["tau"] == np.quantile(v, 0.95)
    grouped = cohort({"a": a, "b": b})
    assert grouped["macro"] == grouped["operating_points"]["offline"]["macro"]
    for k, r in grouped["operating_points"].items():
        assert r["macro"]["far"]["mean"] == (a[k]["far"] + b[k]["far"]) / 2
        assert r["macro"]["frr"]["sd"] == pytest.approx(
            np.std([a[k]["frr"], b[k]["frr"]], ddof=1)
        )


def test_attack_aggregation_counts_only_declared_attempts(tmp_path):
    summarize = runpy.run_path(str(SCRIPTS / "trial_far.py"))["summarize"]
    for owner in ("u", "w"):
        (tmp_path / owner).mkdir()
        (tmp_path / owner / "model.pt").write_bytes(owner.encode())
        (tmp_path / owner / "report.json").write_text(
            json.dumps({"owner": owner, "legitimate_mean": {"tau": 2}})
        )

    def row(owner, index, score, typ="human_mimic", level="0.02"):
        return dict(
            owner=owner,
            actor="v",
            trial_id=str(index),
            score=score,
            type=typ,
            level=level,
            split="heldout_attack",
            actor_source_ref="fixture-study-log",
            authorization_ref="fixture-approval",
            model_sha256=__import__("hashlib").sha256(owner.encode()).hexdigest(),
        )

    rows = [
        row("u", 1, 1),
        row("u", 2, 2, level="2%"),
        row("w", 1, 5),
        row("w", 2, 0, "replay", "none"),
    ]
    s = summarize(rows, tmp_path)["rows"]
    assert (
        s[0]["accepted"] == 1
        and s[0]["attempts"] == 3
        and s[0]["attack_only_far"] == pytest.approx(1 / 3)
    )
    assert s[0]["macro_owner_far"] == 0.25 and s[1]["attack_only_far"] == 1
    for bad in (
        dict(rows[0], actor="u"),
        dict(rows[0], split="train"),
        dict(rows[0], score=float("nan")),
        dict(rows[0], model_sha256="0" * 64),
        dict(rows[0], authorization_ref=""),
        dict(rows[0], actor_source_ref="a" * 97),
        dict(rows[0], level="NaN"),
    ):
        with pytest.raises(ValueError):
            summarize([bad], tmp_path)
    with pytest.raises(ValueError):
        summarize(rows * 2, tmp_path)


def test_trial_header_and_small_sample_errors():
    import io
    from unetforeauth.data import partition

    trials = runpy.run_path(str(SCRIPTS / "trial_far.py"))
    with pytest.raises(ValueError, match="checkpoint"):
        trials["digest"](Path("nonexistent-test-fixture") / "model.pt")
    for header in ["owner,owner", "owner,actor"]:
        with pytest.raises(ValueError, match="columns"):
            list(trials["read_trials"](io.StringIO(header + "\n")))
    for n, reason in [(3, "enrollment split"), (12, "test split")]:
        with pytest.raises(ValueError, match=reason):
            partition({"a": range(n), "b": range(100)}, "a", separate_calibration=True)


def test_independent_calibration(tmp_path):
    from unetforeauth.data import demo, load_users, partition
    from unetforeauth.train import fit_user

    demo(tmp_path / "data", 2, 100)
    users = load_users(tmp_path / "data")
    u = "demo-01"
    a = partition(users, u)
    b = partition(users, u, separate_calibration=True)
    assert all(a[k] == b[k] for k in ["genuine", "impostor", "validation"])
    assert len(b["calibration"]) == 8
    assert set(b["train"]).isdisjoint(set(b["calibration"]))
    assert set(b["train"]) | set(b["calibration"]) == set(a["train"])
    c = Config(
        m=20,
        p=4,
        width=2,
        epochs=1,
        batch=8,
        separate_calibration=True,
        loss_future_weight=2,
        score_future_weight=0,
    )
    r = fit_user(users, u, c, "cpu", tmp_path / "trial")
    with np.load(tmp_path / "trial" / "scores.npz") as s:
        assert "validation" not in s and r["legitimate_mean"]["tau"] == pytest.approx(
            s["calibration"].astype(float).mean()
        )
    assert (
        r["protocol"]["calibration_count"] == 8
        and r["protocol"]["checkpoint_selection_weight"] == 2
        and r["protocol"]["scoring_weight"] == 0
    )


def test_fixed_time_pairing_and_direction():
    fn = runpy.run_path(str(SCRIPTS / "sweep.py"))["fixed_time_report"]

    def result(x):
        return {
            "per_user": {u: {"eer": x} for u in ("a", "b", "c")},
            "operating_points": {"offline": {"macro": {"eer": x}}},
        }

    runs = {
        f"m-{m}__p-{p}": result(x)
        for m, p, x in [(120, 0, 0.2), (100, 20, 0.1), (180, 0, 0.4), (160, 20, 0.2)]
    }
    out = fn(runs)
    assert out["paired_wilcoxon_holm"]["120_samples"][
        "mean_delta_eer"
    ] == pytest.approx(-0.1)
    runs["m-120__p-0"]["per_user"].pop("a")
    with pytest.raises(ValueError):
        fn(runs)
