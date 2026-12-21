#!/bin/bash
# VAA-R end to end: rollout pool in the background, trainer in the foreground.
#   scripts/run_vaar.sh BASE_CKPT REPLAY_DIR RUN_DIR      env: TRAIN_GPUS=0 POOL_GPUS=1,2,3 POOL_PROCS=36 CONFIG=configs/vaar_libero10.yaml
# REPLAY_DIR holds the collected base rollouts and ref_success.json (scripts/collect_replay.sh).
. "$(dirname "$0")/env.sh"
BASE=$1; REPLAY=$2; RUN=$3
CONFIG=${CONFIG:-configs/vaar_libero10.yaml}; TG=${TRAIN_GPUS:-0}; PG=${POOL_GPUS:-1}
mkdir -p "$RUN/pool"
python -m rlfinetune.pool --dir "$RUN/pool" --init "$BASE" --gpus "$PG" --procs ${POOL_PROCS:-36} \
  --teacher "$TEACHER" --root "$ROOT" --init_hdf5 "$DEMOS" > "$RUN/pool.log" 2>&1 &
POOL=$!
CUDA_VISIBLE_DEVICES=$TG torchrun --standalone --nproc_per_node $(echo $TG | tr , '\n' | wc -l) -m rlfinetune.train \
  --config "$CONFIG" --root "$ROOT" --teacher "$TEACHER" --init "$BASE" --replay "$REPLAY" \
  --ref_json "$REPLAY/ref_success.json" --pool_dir "$RUN/pool" --out "$RUN" "${@:4}"
touch "$RUN/pool/STOP"; wait $POOL
