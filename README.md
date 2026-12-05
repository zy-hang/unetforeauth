# UNetForeAuth

A **from-paper PyTorch reference implementation** of one-class continuous authentication using six-axis inertial signals. Train a separate U-Net for each enrolled user. The input is a partial Gramian angular field (GAF); its target is the independently normalized GAF of the complete **current** sensor window. No private recordings, trained biometric profiles, original study code, or reviewer correspondence are distributed.

**中文入口：** [复现协议与审稿问题对照](docs/reproduction.md)。本仓库交付可运行的方法，不将合成数据、主机耗时或外部论文数据标成原实验复测结果。

## Quick start: no private data required

From the checkout root (Python 3.10+; tested with Python 3.12 and PyTorch 2.7.1):

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
sh run.sh runs/demo
```

The demo creates three synthetic subjects, trains three tiny models, restores the best checkpoints, evaluates two-class scores and prints host CPU stage timings. **Smoke settings are deliberately smaller than the paper**; the demo validates software, not biometric accuracy. Commands that create data or run directories require fresh output paths.

## Real data and paper settings

Prepare consented, de-identified **100 Hz**, synchronized accelerometer + gyroscope recordings with one CSV per session: `data/sessions/<study-id>/<chronological-session>.csv`. Column names: `ax,ay,az,gx,gy,gz`; optional `timestamp_s` in seconds. Use consistent axes and units (e.g. m/s² and rad/s). Convert asynchronous sensor streams to a common time grid first. Do not treat a row number as a sensor timestamp. Sessions never share a window; pack up to 3,000 non-overlapping 200-row blocks per subject. Grids with gaps, NaNs, or missing columns are rejected; screen device faults and incomplete sessions before packing. A prepacked alternative is one floating `[windows,200,6]` `.npy` file per study ID.

```sh
unetforeauth pack --data data/sessions --out data/packed
unetforeauth run --config configs/paper.json --data data/packed --out runs/paper --device cuda
# One user, smaller physical batch (a different optimization condition):
unetforeauth run --config configs/paper.json --data data/packed --owner P001 \
  --set batch=8 --out runs/P001-smallbatch --device cpu
```

The paper uses 70 users, 80% enrollment, 10% of enrollment for early stopping, and a 2:1 genuine/impostor test ratio. The software adapts to the supplied cohort. For example, 3,000 windows give 2,160 model-training, 240 validation, 600 genuine test and 300 sampled impostor test windows per enrolled user. The remaining users are never used to fit that user's neural network. Default `m=100,p=20` gives 1.2 s at 100 Hz. Increasing `m` to 160 gives 1.8 s, not a faster decision. Batch 128 at full image resolution can require substantial GPU memory; choose a smaller batch deliberately and report it. Seeds align sample identities across ablations; numerical identity across hardware is not guaranteed.

## What a run produces

| Output | Meaning |
|---|---|
| `environment.json`, `<user>/config.json`, `split.json` | Settings, runtime and exact local base-window IDs |
| `<user>/history.json`, `model.pt` | Learning curves and the lowest genuine-validation-loss checkpoint |
| `<user>/scores.npz` | One error per genuine, impostor and genuine-validation window, in split order |
| `<user>/report.json` | Per-fold descriptive EER and thresholds, independent-fold decisions, genuine-only calibration and threshold sensitivity |
| `cohort.json` | Per-user results and unweighted macro mean/sample SD; rates are fractions, not percentages |

## Experiments

```sh
# Without --execute this just prints the full set of training commands.
python scripts/sweep.py fixed-time --data data/packed --out runs/ablations --device cuda
python scripts/sweep.py encoding --data data/packed --out runs/ablations --device cuda --execute
unetforeauth paired --reference runs/unet/cohort.json \
  --alternative ae=runs/ae/cohort.json --alternative resnet-ae=runs/resnet/cohort.json
```

Available sweeps: `observed`, `horizon`, `forecast`, `fixed-time`, `encoding`, `raw`, `ae`, `architecture`, `volume`. Use the same participants, base-window IDs, and predeclared comparison family. See [experiment mapping](docs/reproduction.md) for differences between native baselines, external comparisons and hardware-only measurements.

## On-device path

`unetforeauth.runtime.begin` consumes **only** the observed prefix; it cannot decide whether to accept. `finish` receives the remaining samples and compares against the complete current window. It returns scores and booleans, never locks an OS or sends sensor data anywhere.

```sh
unetforeauth export --model runs/demo/results/demo-01/model.pt --out runs/demo/network.pt2
unetforeauth profile --model runs/demo/results/demo-01/model.pt --repeats 100
# Optional: use a matched ExecuTorch/XNNPACK build in a separate Python environment.
unetforeauth export --format xnnpack --model runs/demo/results/demo-01/model.pt --out runs/demo/network.pte
```

The exported network accepts one already encoded tensor of the checkpoint's configured size. Apply the same normalization, masking, full-window MSE and user-specific threshold in the host application. The `.pt2` path uses `torch.export`; `.pte` lowering requires the optional ExecuTorch dependency and actual device verification. This repository is not the original Android app or an APK.

## Project layout

```
configs/              paper defaults and reduced smoke settings
src/unetforeauth/     data, encoding, model, training, metrics, online runtime, mobile export, CLI
scripts/sweep.py      reproducible experiment launcher
scripts/robustness.py offline paired sensor-noise sensitivity analysis
scripts/energy.py     summarize manually collected, paired battery measurements
tests/                regression and integration tests
docs/reproduction.md  implementation choices, reviewer traceability and evidence boundaries
run.sh                local synthetic end-to-end example
```
