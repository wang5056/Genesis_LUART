#!/usr/bin/env bash
set -u; cd "$(dirname "$0")"; PY=${PY:-python}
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
for gait in walking crawling; do
  for variant in hinge; do
    T=${gait}_${variant}_teacher; S=${gait}_${variant}_student
    echo "=== train $T ==="
    PYTHONUNBUFFERED=1 "$PY" -u train_gait_teacher_ts.py --gait $gait --variant $variant -e $T -B 10000 --max_iterations 350 > full_$T.log 2>&1
    BK=$(peak full_$T.log); echo "$T peak=model_$BK"
    PYTHONUNBUFFERED=1 "$PY" -u distill_gait_student.py --teacher_exp $T --student_exp $S --teacher_ckpt $BK --iters 300 > distill_$S.log 2>&1
    echo "$S distilled"
  done
done
echo "=== GAIT_MODELS_DONE ==="
