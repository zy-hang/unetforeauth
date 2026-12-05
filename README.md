# UNetForeAuth

PyTorch implementation of **Leveraging UNet for Sensor-Based Continuous Authentication via Short-Horizon Forecasting** by Yantao Li, Yuhang Zhou, Caike Ouyang, Hailong Hu, Huafeng Qin, and Hongyu Huang.

UNetForeAuth trains one model per user on six-axis accelerometer and gyroscope signals. The model reconstructs the observed portion of a Gramian angular field (GAF) and forecasts its masked portion. Once the complete sensor window arrives, the verifier compares the prediction with the GAF of that same window and applies a user-specific threshold.

## Installation

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
```

## Datasets

**No datasets or pretrained user profiles are distributed with this repository.** The 70-participant smartphone recordings used in the paper are not available for public download. To run the pipeline, download one of the public datasets below from its publisher or supply your own synchronized recordings. The public datasets are **alternative evaluation cohorts**, not the source of the results reported in the paper.

| Dataset | Download and prepare |
|---|---|
| [UCI HAR — official download](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | Extract the archive until `train/Inertial Signals/` and `test/Inertial Signals/` are visible under `data/UCI_HAR/`. Use the inertial signals, not the 561-feature tables. |
| [WISDM Smartphone and Smartwatch — official download](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) | Extract the archive until `raw/phone/accel/` and `raw/phone/gyro/` are visible under `data/WISDM_HARB/`. Use raw phone files, not watch data or derived feature tables. |
| Your own recordings | Put each 100 Hz session in `data/sessions/<subject>/<session>.csv` with columns `ax,ay,az,gx,gy,gz` and optional `timestamp_s` in seconds. Align both sensors before import. |

Choose **one** preparation command. Pass the extracted dataset root if its folder name differs. The converters read local files only; they do not download or redistribute recordings.

```sh
python scripts/prepare_public.py uci-har --root data/UCI_HAR --out data/packed-har
python scripts/prepare_public.py wisdm --root data/WISDM_HARB --out data/packed-wisdm
unetforeauth pack --data data/sessions --out data/packed-own
```

The public adapters preserve subject identities and write `[windows, 200, 6]` NumPy arrays on a 100 Hz grid. Interpolation does not increase the information in the source signals. See [data preparation and evaluation](docs/reproduction.md) for window selection, synchronization, and split details. Please cite the dataset you use in addition to the method.

## Train and evaluate

```sh
# Example: train and evaluate one model per subject on the downloaded UCI HAR data.
unetforeauth run --config configs/paper.json --data data/packed-har --out runs/har --device cuda

# CPU example with one enrolled user and a smaller batch size.
unetforeauth run --config configs/paper.json --data data/packed-har --owner har-01 \
  --set batch=8 --out runs/har-01 --device cpu
```

For WISDM or your own data, substitute `data/packed-wisdm` or `data/packed-own`. Use a new output directory for each run. The paper configuration uses 100 observed samples and a 20-sample forecast at 100 Hz: the decision uses **1.2 s of sensing**, even when inference overlaps with acquisition. Reduce `batch` if GPU memory is limited; record the value when comparing runs.

Each run saves `cohort.json` with per-user metrics and their macro mean and standard deviation. Each subject directory contains the data split, checkpoint, training history, window scores, and threshold report. Rates are stored as fractions.

## Experiments and tests

```sh
# Print matched-duration ablations. Add --execute to run them.
python scripts/sweep.py fixed-time --data data/packed-har --out runs/ablations --device cuda
python -m pytest -q
```

The [experiment guide](docs/reproduction.md) covers forecast horizons, GAF variants, architectural controls, calibration, statistical tests, and model export. To check installation without downloading data, run `sh run.sh runs/demo`; the smoke test generates temporary-purpose synthetic signals locally, not study data.
