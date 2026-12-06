#!/usr/bin/env bash
# Reproduce the calibration benchmark of the report from the trained checkpoints (no training).
#
#   bash run_benchmark.sh          # both models (4-region and 2-region)
#   bash run_benchmark.sh 4        # only the 4-region model
#
# Needs checkpoints/checkpoint_{n}_lat_sd_base/best_model.pth and checkpoints/checkpoint_{n}_lat_sd_ls/best_model.pth
# (see README, section 3). Writes temperature.json next to each checkpoint, the CSV tables (including paired
# differences between methods) to calibration_results/ and the figures to report/images/.
set -euo pipefail
cd "$(dirname "$0")"

models=("$@"); [ ${#models[@]} -eq 0 ] && models=(4 2)
for n_ in "${models[@]}"; do
  data=oasis-redefined; [ "$n_" = 2 ] && data=oasis-redefined-2
  base=checkpoints/checkpoint_${n_}_lat_sd_base
  ls=checkpoints/checkpoint_${n_}_lat_sd_ls
  for d in "$base" "$ls"; do
    [ -f "$d/best_model.pth" ] || { echo "missing $d/best_model.pth (see README, section 3)"; exit 1; }
  done

  echo "== ${n_}-region model: temperature scaling (fit on the validation split)"
  python temperature_scaling.py --num-brain-parts "$n_" --data-dir "$data" --checkpoint "$base/best_model.pth"
  python temperature_scaling.py --num-brain-parts "$n_" --data-dir "$data" --checkpoint "$ls/best_model.pth"

  echo "== ${n_}-region model: benchmark on the test split"
  python compare_calibration.py --num-brain-parts "$n_" --data-dir "$data" \
    --baseline-ckpt "$base/best_model.pth" --temperature-file "$base/temperature.json" \
    --ls-ckpt "$ls/best_model.pth" --ls-temperature-file "$ls/temperature.json" \
    --out-dir calibration_results
  python paired_differences.py "calibration_results/comparison-${n_}-per-volume.csv"
done

if [ -f calibration_results/comparison-4-per-volume.csv ] && [ -f calibration_results/comparison-2-per-volume.csv ]; then
  echo "== figures"
  python report/make_figures.py reliability
  python report/make_figures.py qualitative
fi
echo "Done: tables in calibration_results/, figures in report/images/"
