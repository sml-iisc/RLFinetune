#!/bin/bash
# Collect the replay set: rollouts of the base policy on the old suite (LIBERO-90) from demo initial states.
#   scripts/collect_replay.sh BASE_CKPT OUT_DIR [EPISODES_PER_TASK=20]    env: GPUS=0,1 PROCS=16
# Then:  python -m rlfinetune.replay --dir OUT_DIR --out OUT_DIR/ref_success.json     (J_ref)
. "$(dirname "$0")/env.sh"
CK=$1; OUT=$2; EPS=${3:-20}
mkdir -p "$OUT"; export CK OUT EPS ROOT TEACHER DEMOS GPUS=${GPUS:-0}
seq 0 89 | awk '{print NR-1, $0}' | xargs -P ${PROCS:-16} -L 1 bash -c '
  i=$0; t=$1; IFS=, read -ra G <<< "$GPUS"; g=${G[$((i % ${#G[@]}))]}
  CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g python -m rlfinetune.collect --policy $CK --teacher $TEACHER --root $ROOT \
    --suite libero_90 --tasks $t --episodes $EPS --init_hdf5 $DEMOS --demo_offset 0 --seed $((50000 + t)) \
    --out $OUT/task$t > $OUT/task$t.log 2>&1'
echo "collected $(ls $OUT/task*/t*.npz 2>/dev/null | wc -l) episodes"
