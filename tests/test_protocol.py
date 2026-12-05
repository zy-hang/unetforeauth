import json

import numpy as np
import pytest
import torch

from unetforeauth.data import AXES, demo, load_users, pack, partition
from unetforeauth.metrics import compare_paired, decisions, evaluate, operating_point
from unetforeauth.mobile import export_model
from unetforeauth.train import Config, fit_user, restore


def test_sessions_never_cross(tmp_path):
    raw = tmp_path / "raw" / "person"
    raw.mkdir(parents=True)
    for name, n, value in [("a", 250, 1), ("b", 270, 2)]:
        (raw / (name + ".csv")).write_text(
            ",".join(AXES) + "\n" + (",".join([str(value)] * 6) + "\n") * n
        )
    pack(raw.parent, tmp_path / "out")
    arr = np.load(tmp_path / "out" / "person.npy")
    assert arr.shape == (2, 200, 6) and (arr[0] == 1).all() and (arr[1] == 2).all()


def test_owner_only_disjoint_and_matched(tmp_path):
    demo(tmp_path / "d", 3, 100)
    users = load_users(tmp_path / "d")
    s = partition(users, "demo-01")
    assert s == partition(users, "demo-01")
    assert [len(s[k]) for k in ("train", "validation", "genuine", "impostor")] == [
        72,
        8,
        20,
        10,
    ]
    a, b, c, d = map(set, s.values())
    assert not ((a & b) | (b & c) | (a & c) | ((a | b | c) & d))
    assert all(u == "demo-01" for u, _ in a | b | c) and all(
        u != "demo-01" for u, _ in d
    )


def test_metric_orientation_and_ties():
    g = np.array([0.0, 0.1, 0.1])
    i = np.array([0.8, 0.9])
    t, e = operating_point(g, i)
    assert e == 0 and decisions(g, i, t)["accuracy"] == 1
    assert decisions([0.5], [0.5], 0.5)["fn"] == 1
    assert operating_point([0.3, 0.3], [0.3, 0.3])[1] == 0.5
    with pytest.raises(ValueError):
        operating_point([np.nan], [1])


def test_quantile_ignores_impostors_and_sensitivity_monotone():
    g = np.linspace(0.03, 0.6, 40)
    i = np.linspace(0.2, 0.9, 20)
    v = np.array([0.01, 0.02, 0.05])
    a = evaluate(g, i, v)
    b = evaluate(g, i + 0.5, v)
    assert (
        a["legitimate_only"]["tau"]
        == b["legitimate_only"]["tau"]
        == np.quantile(v, 0.95)
    )
    assert len(a["offline_folds"]) == 5
    fars = [x["far"] for x in a["sensitivity"].values()]
    assert fars == sorted(fars)
    assert sum(a["crossfit"][k] for k in ("tp", "tn", "fp", "fn")) == 60


def test_paired_not_pooled():
    ref = {"a": 0.2, "b": 0.3, "c": 0.1}
    result = compare_paired(
        ref, {"same": ref, "other": {u: v + 0.01 for u, v in ref.items()}}
    )
    assert (
        result["same"]["p_holm"] == 1
        and result["other"]["p_holm"] >= result["other"]["p_raw"]
    )
    with pytest.raises(ValueError):
        compare_paired(ref, {"missing": {"a": 0.2}})
    with pytest.raises(ValueError):
        compare_paired(ref, {"CALL": ref})


def test_train_reload_and_portable_export(tmp_path):
    torch.set_num_threads(1)
    demo(tmp_path / "d", 2, 55)
    cfg = Config(m=20, p=4, width=2, epochs=1, batch=8)
    report = fit_user(
        load_users(tmp_path / "d"), "demo-01", cfg, "cpu", tmp_path / "trial"
    )
    assert (
        0 <= report["offline"]["eer"] <= 1
        and len(json.loads((tmp_path / "trial/history.json").read_text())) == 1
    )
    model, c = restore(tmp_path / "trial/model.pt")
    dest = tmp_path / "model.pt2"
    export_model(model, c, dest, "torch")
    portable = torch.export.load(dest).module()
    x = torch.rand(1, 6, 24, 24)
    with torch.no_grad():
        torch.testing.assert_close(portable(x), model(x))
