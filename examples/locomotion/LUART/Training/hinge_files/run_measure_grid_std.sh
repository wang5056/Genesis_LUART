#!/usr/bin/env bash
# Measure command tracking WITH across-env std for the command-tracking score, one isolated
# subprocess per model (per-model timeout so a Genesis hang can't cascade). Covers the full
# count×k grid + the full-model reference (count 0); cells without a trained model are skipped,
# so this is safe to run before/after the grid finishes. Resumable, then computes scores.
set -u; cd "$(dirname "$0")"; PY=${PY:-python}
L=measure_grid_std.log; : > $L
echo "######## measure grid std start $(date) ########" | tee -a $L
for g in walking crawling; do
  "$PY" -u measure_one_std.py --gait $g --count 0 --k 5 >> $L 2>&1 || echo "!! full $g" | tee -a $L
  for n in 1 2 3 4 5 6 7 8; do
    for k in 1 5 15 50; do
      f="sweep_meas_std/${g}_c${n}k${k}.json"
      [ -f "$f" ] && { echo "[skip] $g c${n}k${k}" >> $L; continue; }
      to=$([ "$n" -ge 6 ] && echo 1800 || echo 700)          # heavy high-count cells get longer
      timeout $to "$PY" -u measure_one_std.py --gait $g --count $n --k $k >> $L 2>&1 \
        || echo "!! TIMEOUT/FAIL $g c${n}k${k}" | tee -a $L
    done
  done
done
echo "######## MEASURE_GRID_STD_DONE $(date) ########" | tee -a $L
