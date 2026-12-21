#!/bin/bash
# Evaluate a checkpoint on many LIBERO tasks in parallel (one process per task, spread over GPUs).
#   scripts/eval.sh CKPT OUT_DIR SUITE EPISODES [TASKS...]     env: GPUS=0,1 PROCS=16 ALIAS=sim/libero_10=sim/libero_90
# Writes OUT_DIR/task<i>.json and OUT_DIR/summary.json (mean success over the tasks).
. "$(dirname "$0")/env.sh"
CK=$1; OUT=$2; SUITE=$3; EPS=$4; shift 4
TASKS=${*:-$(seq 0 $([ "$SUITE" = libero_90 ] && echo 89 || echo 9))}
mkdir -p "$OUT"; export CK OUT SUITE EPS ROOT TEACHER GPUS=${GPUS:-0} ALIAS=${ALIAS:-}
echo $TASKS | tr ' ' '\n' | awk '{print NR-1, $0}' | xargs -P ${PROCS:-16} -L 1 bash -c '
  i=$0; t=$1; IFS=, read -ra G <<< "$GPUS"; g=${G[$((i % ${#G[@]}))]}
  CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g python -m rlfinetune.eval --policy $CK --teacher $TEACHER --root $ROOT \
    --suite $SUITE --tasks $t --episodes $EPS --dtype fp32 ${ALIAS:+--store_alias $ALIAS} --out $OUT/task$t.json > $OUT/task$t.log 2>&1'
python - "$OUT" <<'PY'
import glob, json, sys
r = {}
for f in sorted(glob.glob(sys.argv[1] + "/task*.json")):
    r.update(json.load(open(f))["results"])
m = sum(r.values()) / max(1, len(r))
json.dump({"mean": m, "n_tasks": len(r), "tasks": r}, open(sys.argv[1] + "/summary.json", "w"), indent=1)
print(f"mean success {m:.3f} over {len(r)} tasks")
PY
