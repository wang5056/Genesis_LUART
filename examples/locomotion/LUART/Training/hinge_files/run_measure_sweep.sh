#!/usr/bin/env bash
# Robust sweep measurement: one isolated subprocess per model (per-model timeout so a Genesis
# hang can't cascade), then merge -> sweep_measured.json and plot. Resumable (skips done).
set -u; cd "$(dirname "$0")"; PY=${PY:-python}
LOG=measure_sweep2.log; : > $LOG
echo "######## measure sweep start $(date) ########" | tee -a $LOG
for g in walking crawling; do
  for t in h1 h2 h3 h4 h5 h6 h7 h8 k1 k15 k50; do
    [ -f "sweep_meas/${g}_${t}.json" ] && { echo "[skip] $g $t (done)" | tee -a $LOG; continue; }
    echo "=== $(date +%H:%M) measure $g $t ===" | tee -a $LOG
    timeout 480 "$PY" -u measure_one.py --gait $g --tag $t >> $LOG 2>&1 \
      || echo "!! TIMEOUT/FAIL $g $t (left unmeasured)" | tee -a $LOG
  done
done
echo "=== merging -> sweep_measured.json ===" | tee -a $LOG
"$PY" - <<'PYEOF' | tee -a $LOG
import json, glob
out={}
for f in glob.glob('sweep_meas/*.json'):
    r=json.load(open(f)); out.setdefault(r['gait'],{})[r['tag']]=r['data']
json.dump(out, open('sweep_measured.json','w'), indent=2)
print('models merged:', sum(len(v) for v in out.values()))
PYEOF
echo "######## MEASURE_SWEEP_DONE $(date) ########" | tee -a $LOG
