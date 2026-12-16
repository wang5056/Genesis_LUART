#!/usr/bin/env bash
# Hinge-count + stiffness-k sweep, both gaits, full teacher-student protocol.
#   count study : n_hinges = 1..8 per leg, FIXED k=5      -> exp {gait}_hinge_h{N}
#   k     study : k = 1,15,50 at n_hinges=4 (k=5 == h4)   -> exp {gait}_hinge_k{K}
# Each: teacher (350 iters, best-tracking ckpt) -> student distill (300 iters).
# Resumable: skips any model whose distilled student (model_300.pt) already exists.
set -u; cd "$(dirname "$0")"; PY=${PY:-python}
PROG=hinge_sweep_progress.log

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

train_one() {  # gait tag n_hinges k
  local gait=$1 tag=$2 nh=$3 k=$4
  local T=${gait}_hinge_${tag} S=${gait}_hinge_${tag}_student
  if [ -f "logs/${S}/model_300.pt" ]; then echo "[skip] $S (done)" | tee -a $PROG; return; fi
  echo "=== $(date +%m-%d_%H:%M) TEACHER $T  (n_hinges=$nh, k=$k) ===" | tee -a $PROG
  PYTHONUNBUFFERED=1 "$PY" -u train_gait_teacher_ts.py --gait $gait --variant hinge -e $T \
      -B 10000 --max_iterations 350 --n_hinges $nh --hinge_k $k > sweep_${T}.log 2>&1
  local BK; BK=$(peak sweep_${T}.log); echo "  $T peak=model_$BK" | tee -a $PROG
  echo "=== $(date +%m-%d_%H:%M) DISTILL $S ===" | tee -a $PROG
  PYTHONUNBUFFERED=1 "$PY" -u distill_gait_student.py --teacher_exp $T --student_exp $S \
      --teacher_ckpt $BK --iters 300 > sweep_distill_${S}.log 2>&1
  echo "  $(date +%m-%d_%H:%M) $S DONE" | tee -a $PROG
}

echo "######## hinge sweep start $(date) ########" | tee -a $PROG
for gait in walking crawling; do
  for nh in 1 2 3 4 5 6 7 8; do train_one $gait h${nh} $nh 5; done   # count study (k=5 fixed)
  for k in 1 15 50;        do train_one $gait k${k}  4  $k; done      # k study (count=4); k5==h4
done
echo "######## HINGE_SWEEP_DONE $(date) ########" | tee -a $PROG
