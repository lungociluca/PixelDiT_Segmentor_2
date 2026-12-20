#!/usr/bin/env bash
# Caption-training sweep: every combination of
#   MODEL.CONCEPT.CAPTIONS.TRAIN_ATTN_BIAS  in {True, False}
#   MODEL.CONCEPT.CAPTIONS.MIN_OBJECTNESS   in {0.2, 0.5, 0.7}
# 4000 iterations each, evaluated (and checkpointed) every 2000.
#
# Run from the repo root:   bash tools/sweep_captions.sh
# TRAIN_ATTN_BIAS True needs fix_lse_attn_bias.patch applied.
#
# Each run goes to output_captions_sweep/attnbias<T|F>_minobj<x>/ with its log in
# train.log. A run with model_final.pth is skipped; one with a checkpoint but no
# model_final.pth is resumed. A failed run does not stop the sweep.
# At the end, the mIoU of every run and evaluation is printed (also in summary.txt).

set -u

export DETECTRON2_DATASETS="${DETECTRON2_DATASETS:-../datasets}"

CONFIG="configs/san_pixeldit_6blocks_region_learned_bias_joint_246_talk2dino_noimgproj_infonce_captions.yaml"
WEIGHTS="output_6blocks_region_learned_joint_246_talk2dino_noimgproj_infonce/model_final.pth"
SWEEP_DIR="output_captions_sweep"
NUM_GPUS=1

ATTN_BIAS_VALUES=(True False)
MIN_OBJ_VALUES=(0.2 0.5 0.7)

# Fixed for every run.
FIXED_OPTS=(
  MODEL.WEIGHTS "$WEIGHTS"
  SOLVER.MAX_ITER 4000
  TEST.EVAL_PERIOD 2000
  SOLVER.CHECKPOINT_PERIOD 2000
  MODEL.CONCEPT.MASK_HEAD.IMAGE_PROJ norm
  MODEL.CONCEPT.CAPTIONS.CLASS_DISTILL_WEIGHT 0.0
)

if [[ ! -f "$WEIGHTS" ]]; then
  echo "Starting checkpoint not found: $WEIGHTS" >&2
  exit 1
fi
mkdir -p "$SWEEP_DIR"

failed=()
for bias in "${ATTN_BIAS_VALUES[@]}"; do
  for minobj in "${MIN_OBJ_VALUES[@]}"; do
    name="attnbias${bias:0:1}_minobj${minobj}"
    out="$SWEEP_DIR/$name"
    mkdir -p "$out"

    if [[ -f "$out/model_final.pth" ]]; then
      echo "=== $name: already done, skipping"
      continue
    fi
    resume=()
    if [[ -f "$out/last_checkpoint" ]]; then
      resume=(--resume)
      echo "=== $name: resuming from $(cat "$out/last_checkpoint")"
    else
      echo "=== $name: starting ($(date '+%F %T'))"
    fi

    python train_net.py \
      --config-file "$CONFIG" \
      --num-gpus "$NUM_GPUS" \
      "${resume[@]}" \
      OUTPUT_DIR "$out" \
      "${FIXED_OPTS[@]}" \
      MODEL.CONCEPT.CAPTIONS.TRAIN_ATTN_BIAS "$bias" \
      MODEL.CONCEPT.CAPTIONS.MIN_OBJECTNESS "$minobj" \
      2>&1 | tee -a "$out/train.log"

    if [[ ${PIPESTATUS[0]} -ne 0 ]]; then
      echo "=== $name: FAILED (see $out/train.log)"
      failed+=("$name")
    else
      echo "=== $name: finished ($(date '+%F %T'))"
    fi
  done
done

# Summary: every mIoU-type metric detectron2 wrote to metrics.json, per run and iteration.
python - "$SWEEP_DIR" <<'EOF' | tee "$SWEEP_DIR/summary.txt"
import json, os, sys

root = sys.argv[1]
rows = []
for name in sorted(os.listdir(root)):
    path = os.path.join(root, name, "metrics.json")
    if not os.path.isfile(path):
        continue
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            metrics = {k: v for k, v in rec.items() if k.endswith(("mIoU", "fwIoU", "mACC", "pACC"))}
            if metrics:
                rows.append((name, rec.get("iteration", -1), metrics))

if not rows:
    print("No evaluation results found.")
    sys.exit(0)
keys = sorted({k for _, _, m in rows for k in m})
print(f"{'run':<24} {'iter':>5}  " + "  ".join(f"{k:>20}" for k in keys))
for name, it, m in rows:
    print(f"{name:<24} {it + 1:>5}  " + "  ".join(
        f"{m[k]:>20.2f}" if k in m else f"{'-':>20}" for k in keys))
EOF

if (( ${#failed[@]} )); then
  echo "Failed runs: ${failed[*]}"
  exit 1
fi
