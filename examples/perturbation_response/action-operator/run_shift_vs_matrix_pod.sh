#!/usr/bin/env bash
# Is a round-16 transition more than a learned translation? The protocol is the docstring of
# action-operator/08_shift_vs_matrix.py; this script produces everything its --score mode reads.
#
# Needs round 16's 48 trained runs on the volume (norman_r16_{aff,exp,auto,tdep}_{jepa,joint,random,v2p}_s{0,1,2},
# each with checkpoints/transition.pt and count_decoder.pt, and its reports). Nothing is retrained. Per run:
#   08_shift_vs_matrix.py --decompose                      reports/shift_decomposition.json
#   06_eval_effect_size.py   --transition-ablate shift     reports/effect_size_shift.json
#   19_score_interaction.py  --transition-ablate shift     reports/interaction_transition_shift.json, profiles_transition_shift.npz
#   10_eval_calibration.py   --transition-ablate shift     reports/calibration_transition_shift.json
# Every file is new; round 16's own reports are read, never written. The field arms are read at the step count they
# were trained and scored with (K = 20).
#
# One pod job, in order:
#   preflight  every run's checkpoint, decoder and round-16 reports; CUDA
#   0. first   one run (aff jepa s0) on its own; any failure stops the job
#   1. rest    the other 47 runs, PARALLEL at a time
#   2. score   08_shift_vs_matrix.py --score -> $OUT/round16_shift_vs_matrix.json
#
# Usage (on the pod, from the repo root):
#   bash examples/perturbation_response/action-operator/run_shift_vs_matrix_pod.sh
# Local test on one run (bash 3.2 works):
#   ARMS=aff ENCODERS=jepa SEEDS=0 OUT=<root with norman_r16_aff_jepa_s0> DATA=data DEV=cpu bash ...

set -uo pipefail

VOL="${VOL:-/runpod-volume/ssl-lab}"
DATA="${DATA:-$VOL/data}"
OUT="${OUT:-$VOL/output}"
DEV="${DEV:-cuda}"
PARALLEL="${PARALLEL:-4}"
EP=examples/perturbation_response
AO=$EP/action-operator
ARMS="${ARMS:-aff exp auto tdep}"              # the three lists: local tests only; the protocol uses all
ENCODERS="${ENCODERS:-jepa joint random v2p}"
SEEDS="${SEEDS:-0 1 2}"
LOGS="$OUT/round16_shift_logs"; mkdir -p "$LOGS"

# ---- preflight ----------------------------------------------------------------------------- #
fail=0
for a in $ARMS; do for e in $ENCODERS; do for s in $SEEDS; do
  r="$OUT/norman_r16_${a}_${e}_s$s"
  for f in checkpoints/transition.pt checkpoints/count_decoder.pt reports/effect_size.json \
           reports/profiles_transition.npz reports/calibration_transition.json; do
    [ -f "$r/$f" ] || { echo "FATAL: missing $r/$f"; fail=1; }
  done
done; done; done
[ "$DEV" = cuda ] && { python -c "import torch; assert torch.cuda.is_available()" || { echo "FATAL: no CUDA"; fail=1; }; }
[ "$fail" -eq 1 ] && { echo "PREFLIGHT FAILED; nothing was run."; exit 1; }
echo "preflight OK"

one() {   # $1 = experiment: decomposition, then the three readouts of its mean shift
  local exp=$1
  python $AO/08_shift_vs_matrix.py --decompose --experiment "$exp" --output-root "$OUT" --data-dir "$DATA" \
    --device "$DEV" > "$LOGS/decomp_$exp.log" 2>&1 || { echo "DECOMPOSE FAILED: $exp"; return; }
  python $EP/06_eval_effect_size.py --experiment "$exp" --split combo --stage-b transition --transition-ablate shift \
    --report-name effect_size_shift --output-root "$OUT" --data-dir "$DATA" --device "$DEV" \
    > "$LOGS/eff_$exp.log" 2>&1 || { echo "EFFECT FAILED: $exp"; return; }
  python $EP/19_score_interaction.py --experiment "$exp" --kind transition --transition-ablate shift --suffix _shift \
    --output-root "$OUT" --data-dir "$DATA" --device "$DEV" > "$LOGS/int_$exp.log" 2>&1 || echo "19 FAILED: $exp"
  python $EP/10_eval_calibration.py --experiment "$exp" --split combo --stage-b transition --transition-ablate shift \
    --report-name calibration_transition_shift --output-root "$OUT" --data-dir "$DATA" --device "$DEV" \
    > "$LOGS/pop_$exp.log" 2>&1 || echo "POP FAILED: $exp"
  echo "done $exp"
}

# ---- 0. first run on its own --------------------------------------------------------------- #
echo "==== 0. first run ===="
one norman_r16_aff_jepa_s0 | tee "$LOGS/first.out"
if grep -q FAILED "$LOGS/first.out" || grep -lq Traceback "$LOGS"/*norman_r16_aff_jepa_s0.log; then
  echo "FIRST RUN FAILED; nothing else was run."; exit 1
fi

# ---- 1. the other 47 ----------------------------------------------------------------------- #
echo "==== 1. the rest ===="
for s in $SEEDS; do for e in $ENCODERS; do for a in $ARMS; do
  exp="norman_r16_${a}_${e}_s$s"
  [ "$exp" = norman_r16_aff_jepa_s0 ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do sleep 2; done
  one "$exp" &
done; done; done
wait

# ---- 2. score ------------------------------------------------------------------------------ #
echo "==== 2. scoring ===="
python $AO/08_shift_vs_matrix.py --score --arms $ARMS --encoders $ENCODERS --seeds $SEEDS --output-root "$OUT" --data-dir "$DATA" \
  --out "$OUT/round16_shift_vs_matrix.json" > "$LOGS/score.log" 2>&1 || echo "SCORER FAILED"
tail -12 "$LOGS/score.log"
echo "done. fetch: $OUT/round16_shift_vs_matrix.json, $OUT/round16_shift_logs, and reports/ of norman_r16_*"
