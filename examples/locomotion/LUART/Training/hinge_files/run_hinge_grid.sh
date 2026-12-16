#!/usr/bin/env bash
# Fill the FULL count×k grid: counts 1-8 × k {1,5,15,50}, both gaits, teacher(350)+distill(300).
# The existing cross is REUSED (counts 1-8 at k=5 = h{N}; count=4 at k=1/15/50 = k{K}); only the
# 21 missing cells/gait (count≠4 AND k≠5) are trained, into exp {gait}_hinge_c{N}k{K}. Resumable.
# Order: WALKING first (sharpest story -> a walking 3D surface is ready sooner), then crawling.
set -u; cd "$(dirname "$0")"; PY=${PY:-python}
PROG=hinge_grid_progress.log

peak() { "$PY" - "$1" <<'PYEOF'
import re,sys
it=None;rows=[]
for ln in open(sys.argv[1]):
    m=re.search(r'Learning iteration (\d+)/',ln)
    if m: it=int(m.group(1))
    m2=re.search(r'rew_tracking_lin_vel: ([-0-9.]+)',ln)
    if m2 and it is not None: rows.append((it,float(m2.group(1))))
print(int(round((max(rows,key=lambda r:r[1])[0] if rows else 200)/50)*50) or 50)
PYEOF
}

have_cell() {  # gait n k  -> 0 if a trained student already covers this grid cell
  local g=$1 n=$2 k=$3
  [ -f "logs/${g}_hinge_c${n}k${k}_student/model_300.pt" ] && return 0
  { [ "$k" = 5 ]  && [ -f "logs/${g}_hinge_h${n}_student/model_300.pt" ]; } && return 0
  { [ "$n" = 4 ] && [ "$k" = 5 ] && [ -f "logs/${g}_hinge_h4_student/model_300.pt" ]; } && return 0
  { [ "$n" = 4 ] && [ -f "logs/${g}_hinge_k${k}_student/model_300.pt" ]; } && return 0
  return 1
}

train_cell() {  # gait n k
  local g=$1 n=$2 k=$3 T=${1}_hinge_c${2}k${3} S=${1}_hinge_c${2}k${3}_student
  if have_cell $g $n $k; then echo "[skip] $g c${n}k${k} (already covered)" | tee -a $PROG; return; fi
  echo "=== $(date +%m-%d_%H:%M) TEACHER $T (n_hinges=$n, k=$k) ===" | tee -a $PROG
  PYTHONUNBUFFERED=1 "$PY" -u train_gait_teacher_ts.py --gait $g --variant hinge -e $T \
      -B 10000 --max_iterations 350 --n_hinges $n --hinge_k $k > grid_${T}.log 2>&1
  local BK; BK=$(peak grid_${T}.log); echo "  $T peak=model_$BK" | tee -a $PROG
  echo "=== $(date +%m-%d_%H:%M) DISTILL $S ===" | tee -a $PROG
  PYTHONUNBUFFERED=1 "$PY" -u distill_gait_student.py --teacher_exp $T --student_exp $S \
      --teacher_ckpt $BK --iters 300 > grid_distill_${S}.log 2>&1
  echo "  $(date +%m-%d_%H:%M) $S DONE" | tee -a $PROG
}

GAITS="${*:-walking crawling}"    # optional args pick gaits; default both (walking first)
echo "######## hinge grid start $(date)  gaits=[$GAITS] ########" | tee -a $PROG
for g in $GAITS; do
  for n in 1 2 3 4 5 6 7 8; do
    for k in 1 5 15 50; do train_cell $g $n $k; done
  done
done
echo "######## HINGE_GRID_DONE $(date) ########" | tee -a $PROG
