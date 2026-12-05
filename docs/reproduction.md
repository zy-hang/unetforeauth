# Data preparation and evaluation

## Input conventions

Every model consumes six channels in this order: `ax, ay, az, gx, gy, gz`. Each subject has a floating-point NumPy file of shape `[number_of_windows, 200, 6]`. A run uses the first `m+p` points of each base window. Preprocessing preserves session boundaries. Do not concatenate different people, sessions or activities to fill short windows.

### Public data adapters

Download and extract a dataset using the [official links in the README](../README.md#datasets). Keep the original files and the prepared arrays outside version control.

- **UCI HAR:** the [publisher](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) provides 128-sample, 50 Hz windows with 50% overlap. The adapter uses `total_acc_{x,y,z}` and `body_gyro_{x,y,z}`, with the subject and activity labels from the same split. Within each contiguous subject/activity run, it retains every other source window so adjacent retained windows do not overlap. It interpolates the first two seconds of each retained frame onto a 100 Hz grid; it never stitches frames. Both vendor splits provide subjects; the authentication experiment uses its own per-user enrollment/test partition, not the vendor activity-classification task.
- **WISDM:** the [publisher](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) supplies raw accelerometer and gyroscope streams at nominally 20 Hz. The adapter uses phone recordings, pairs the same subject and activity, and splits on activity changes, time reversals, or gaps greater than 250 ms. It interpolates both streams only inside their common time interval. It never extrapolates, joins across gaps or uses a row number as a timestamp. Use the raw nanosecond timestamps, not the precomputed activity feature tables.
- **Scope:** the 100 Hz grid preserves a common sensing duration but does not recover high-frequency motion absent in either public source. Record the dataset, original sampling rate and number of retained subjects when reporting results. Do not compare public-cohort metrics directly to the private smartphone cohort as if they were the same experiment.
- **Own data:** use `unetforeauth pack`. For each pseudonymous subject, it takes complete, non-overlapping 200-sample windows in chronological filename order, up to 3,000 windows. Check units, axis order, timestamps and device faults before import. The five-fold default needs at least 50 base windows per enrolled user and an adequate pool of other-user samples.

## Training and scoring

Each enrolled user has an independent U-Net. The random split assigns 80% of that user's windows to enrollment, of which 10% are reserved for early stopping. Other users supply unseen impostor windows for evaluation, never for fitting the network. The genuine-to-impostor test ratio is 2:1. This is a window-level protocol, not a cross-session or cross-device test.

At the end of the observed prefix, min-max normalization is applied independently per axis using only that prefix. The six GAF planes occupy the upper-left `m x m` block; all future rows and columns are zero. After the remaining samples arrive, the completed window is normalized independently to form the target. Scoring uses the unweighted mean squared error over all six full planes, including the two observed/future cross blocks. A score strictly below the user-specific threshold is accepted; equality is rejected.

The default model uses 32, 64, 128, 256 and 512 encoder channels. The training configuration in `configs/paper.json` uses Adam, an initial learning rate of 0.001, exponential decay of 0.97 per epoch, and up to 100 epochs with patience 10. The lowest genuine validation-loss checkpoint is restored before evaluation.

## Reading a threshold report

| Field | Meaning |
|---|---|
| `offline`, `offline_folds` | Descriptive EER operating points from both genuine and impostor scores within each fold. The discrete threshold minimizes the absolute FAR–FRR gap; ties favor lower FAR. |
| `tau_base`, `sensitivity` | Mean of the fold thresholds and metrics at 90%, 95%, 100%, 105% and 110% of that value. |
| `crossfit` | Threshold estimated on the other folds and applied to held-out decisions. Calibration still needs examples from other users. |
| `legitimate_only` | An additional calibration option: a preset quantile (default 0.95) of the enrolled user's validation errors, without impostor scores. That subset is also used for early stopping. |

## Experiment entry points

| Question | Entry point |
|---|---|
| How does the sensing window affect performance? | `scripts/sweep.py observed` or `horizon` |
| Does forecasting help for the same sensing duration? | `fixed-time`: compare 120+0 with 100+20, and 180+0 with 160+20; retrain each configuration. |
| What do encoding and skip connections contribute? | `encoding` compares GASF/GADF and two normalization ranges; `raw` uses a 1-D control. `ae` and `architecture` compare the U-Net, plain AE and residual AE. |
| How much enrollment data is needed? | `volume` sweeps enrollment volume before validation reservation. |
| Are differences paired by enrolled user? | `unetforeauth paired` runs a two-sided signed-rank test with Holm correction on matched per-user EERs. |
| How sensitive are scores to sensor noise? | `scripts/robustness.py` compares held-out genuine windows before and after perturbation. These are noise-sensitivity measurements, not human imitation trials. |

A scalar-score external baseline can use `unetforeauth evaluate --scores scores.npz` with 1-D `genuine`, `impostor` and `validation` arrays; smaller scores must indicate more genuine-like windows. Use identical splits for comparisons. External baseline training code and results are not bundled.

## Export and timing

```sh
unetforeauth export --model runs/har/har-01/model.pt --out runs/har/network.pt2
unetforeauth profile --model runs/har/har-01/model.pt --repeats 100
```

The exported network accepts a batch of one encoded input at its configured size. The host application must supply prefix preprocessing, the complete-window target and the enrolled user's threshold. Optional `--format xnnpack` requires a compatible ExecuTorch environment. `profile` measures the local host, not phone latency. `scripts/energy.py` summarizes separately collected, paired battery measurements; it does not simulate them.
