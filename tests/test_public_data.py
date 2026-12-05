"""Small fixtures exercise archive layouts without distributing sensor recordings."""

from pathlib import Path
import runpy
import numpy as np

adapter = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "prepare_public.py")
)


def test_har_selects_non_overlapping_windows_and_axes(tmp_path):
    for subject, split in [(1, "train"), (2, "test")]:
        folder = tmp_path / split
        signals = folder / "Inertial Signals"
        signals.mkdir(parents=True)
        (folder / f"subject_{split}.txt").write_text(f"{subject}\n" * 4)
        (folder / f"y_{split}.txt").write_text("1\n" * 4)
        for axis, c in enumerate(adapter["CHANNELS"]):
            values = np.arange(128)[None, :] + 64 * np.arange(4)[:, None] + 1000 * axis
            np.savetxt(signals / f"{c}_{split}.txt", values)
    data = dict(adapter["har"](tmp_path))
    assert set(data) == {"har-01", "har-02"}
    out = np.stack(data["har-01"])
    assert out.shape == (2, 200, 6)
    np.testing.assert_allclose(out[1, 0, :], 128 + 1000 * np.arange(6))
    assert out[0, -1, 0] == 99  # 1.99 s cannot use the future 2.00 s reading


def test_wisdm_overlap_and_gap(tmp_path):
    for sensor, shift in [("accel", 0), ("gyro", 10_000_000)]:
        folder = tmp_path / "raw" / "phone" / sensor
        folder.mkdir(parents=True)
        lines = []
        for run in (0, 5_000_000_000):
            for i in range(42):
                t = run + shift + i * 50_000_000
                lines.append(f"1600,A,{t},{t / 1e9},2,3;\n")
        (folder / f"data_1600_{sensor}_phone.txt").write_text("".join(lines))
    out = np.stack(dict(adapter["wisdm"](tmp_path))["wisdm-1600"])
    assert out.shape == (2, 200, 6)
    np.testing.assert_allclose(out[:, 0, 0], [0, 5.0])
    np.testing.assert_allclose(out[:, 0, 3], [0.01, 5.01])
    # Unsynchronized clocks: each axis holds its own latest observation.
    assert (np.abs(out[:, :, 0] - out[:, :, 3]) < 0.051).all()
