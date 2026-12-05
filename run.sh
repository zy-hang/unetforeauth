#!/usr/bin/env sh
# Run from the repo root after installing the package. New paths only.
set -eu
root=${1:-runs/demo}
unetforeauth demo --out "$root/data"
unetforeauth run --data "$root/data" --config configs/smoke.json --out "$root/results"
unetforeauth profile --model "$root/results/demo-01/model.pt" --repeats 5
