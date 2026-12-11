#!/usr/bin/env bash
# Round 16 — which assumption in the transition does measurable work? The protocol is the docstring of
# action-operator/06_score_round16.py; this script produces everything that scorer reads.
#
# Four arms (05_train_transition.py), each on four encoders, three seeds: 48 trainings.
#   aff   (I + M_p) z + b_p          exp   exp(M_p) z + b_p
#   auto  dz/dt = v(z, c)            tdep  dz/dt = v(z, t, c)
# Encoders: jepa (frozen norman_stage_a), joint (round 12), random (round 13, encoder rate 1e-3),
# v2p (Geneformer V2-104M gene mean projected to 256, a precomputed store).
#
# Per run, read through the encoder's own decoder (copied into the run):
#   06_eval_effect_size.py   Δr                                      effect_size.json
#   19_score_interaction.py  profiles, e_p, own-control prediction   interaction_/profiles_transition
#   10_eval_calibration.py   population quality and calibration     calibration_transition.json
# and, for the field arms, the same three at K = 40 Euler steps with the suffix _k40 (gate c), so a failed
# discretization gate needs no second pass.
# The frozen-JEPA reference flow, norman_sweep_control_s{s}, is re-read through round 11's decoder in
# norman_r16_flow_jepa_s{s} (gate d checks it reproduces norman_r11_flow_hvg_s{s}). The other encoders'
# reference flows are read as published.
# Secondary 6: the round-5 Koopman probe on each encoder (seed 0's), in norman_r16_probe_<encoder>, with
# --latents for the Geneformer store. Secondary 9: 07_affine_breakdown.py on each encoder, in the probe's
# subspace, written to norman_r16_affine_breakdown. (Both steps check that their script supports what they
# call, and skip with a message otherwise, so an older checkout still runs the primary.)
#
# One pod job, in order:
#   preflight  every input on the volume, md5s, the store, CUDA
#   0. smoke   the whole round at tiny settings (seed 0, 2,000 cells, 1 epoch of 5 steps) in a separate
#              output directory whose inputs are symlinks to the real ones (nothing in it writes into them),
#              then 06_score_round16.py --smoke; any failure stops the job
#   1. full    48 trainings and their readouts, the reference re-reads, the probes, the breakdown
#   2. score   06_score_round16.py -> $OUT/round16_compare.json
#
# Usage (on the pod, from the repo root):
#   bash examples/perturbation_response/action-operator/run_round16_pod.sh
#   ONLY_SMOKE=1 bash ...          stop after the smoke
# Local test of the smoke on the encoders present locally (bash 3.2 works):
#   LOCAL=1 ONLY_SMOKE=1 ENCODERS=jepa VOL=<scratch> OUT=output DATA=data DEV=cpu bash ...

set -uo pipefail

VOL="${VOL:-/runpod-volume/ssl-lab}"
DATA="${DATA:-$VOL/data}"
OUT="${OUT:-$VOL/output}"
LOCAL="${LOCAL:-0}"
DEV="${DEV:-cuda}"
EP=examples/perturbation_response
AO=$EP/action-operator
DE_MD5="${DE_MD5:-9844c2c25d2903872e1c0a92c722f105}"
STAGE_A_MD5_PREFIX=38f51067
SMOKE_ROOT="${SMOKE_ROOT:-$VOL/smoke_r16}"
SMOKE="$SMOKE_ROOT/output"
ONLY_SMOKE="${ONLY_SMOKE:-0}"
ARMS="aff exp auto tdep"
ENCODERS="${ENCODERS:-jepa joint random v2p}"     # local tests only; the protocol uses all four
STORE=geneformer_full/stores_p256/V2-104M_cell

md5of() { if command -v md5sum >/dev/null 2>&1; then md5sum "$1" 2>/dev/null | cut -d' ' -f1; else md5 -q "$1" 2>/dev/null; fi; }
is_field() { case "$1" in auto|tdep) return 0 ;; *) return 1 ;; esac; }

# Functions rather than associative arrays, so the script also runs under the bash 3.2 macOS ships.
latents_of() {   # $1 = encoder, $2 = seed, $3 = output root -> the trainer's latent flag
  case "$1" in
    jepa) echo "--encoder $3/norman_stage_a/checkpoints/encoder.pt" ;;
    joint) echo "--encoder $3/norman_r12_joint_s$2/checkpoints/encoder.pt" ;;
    random) echo "--encoder $3/norman_r13_random_lr3_s$2/checkpoints/encoder.pt" ;;
    v2p) echo "--latents $3/$STORE" ;;
  esac
}
decoder_of() {   # $1 = encoder, $2 = seed -> the run holding the encoder's decoder
  case "$1" in
    jepa) echo "norman_r11_dec_hvg_s$2" ;; joint) echo "norman_r12_joint_s$2" ;;
    random) echo "norman_r13_random_lr3_s$2" ;; v2p) echo "norman_gf_dec_v2_cell_p_s$2" ;;
  esac
}
flow_of() {      # $1 = encoder, $2 = seed -> the published reference flow (jepa: the run that is re-read)
  case "$1" in
    jepa) echo "norman_sweep_control_s$2" ;; joint) echo "norman_r12_flow_joint_s$2" ;;
    random) echo "norman_r13_flow_random_lr3_s$2" ;; v2p) echo "norman_gf_flow_v2_cell_p_s$2" ;;
  esac
}
ceiling_of() {
  case "$1" in
    jepa) echo "norman_ceiling_r11_hvg_s$2" ;; joint) echo "norman_ceiling_r12_joint_s$2" ;;
    random) echo "norman_ceiling_r13_random_lr3_s$2" ;; v2p) echo "norman_gf_ceiling_v2_cell_p_s$2" ;;
  esac
}
inputs_of() {    # $1 = seed -> every input run this round reads for that seed (directories)
  local s=$1 e dirs
  dirs="norman_rb_operator_s$s"
  for e in $ENCODERS; do
    dirs="$dirs $(decoder_of $e $s) $(flow_of $e $s) $(ceiling_of $e $s)"
    [ "$e" = jepa ] && dirs="$dirs norman_r11_flow_hvg_s$s"
  done
  echo "$dirs"
}

# ---- preflight ------------------------------------------------------------------------------ #
fail=0
if [ "$LOCAL" != "1" ]; then
  python -c "import torch; assert torch.cuda.is_available(); print('cuda:', torch.cuda.get_device_name(0))" || { echo "FATAL: no CUDA"; fail=1; }
fi
[ "$(md5of "$DATA/norman2019/de_genes.json")" = "$DE_MD5" ] || { echo "FATAL: de_genes md5"; fail=1; }
m=$(md5of "$OUT/norman_stage_a/checkpoints/encoder.pt"); [ "${m:0:8}" = "$STAGE_A_MD5_PREFIX" ] || { echo "FATAL: norman_stage_a encoder md5 ${m:0:8}"; fail=1; }
need=(norman_additive/reports/effect_size_additive.json norman_additive/reports/profiles_additive.npz)
for s in 0 1 2; do
  need+=("norman_rb_operator_s$s/reports/effect_size.json" "norman_rb_operator_s$s/reports/interaction_operator.json")
  for e in $ENCODERS; do
    d=$(decoder_of $e $s); c=$(ceiling_of $e $s); f=$(flow_of $e $s)
    need+=("$d/checkpoints/count_decoder.pt" "$c/reports/ceiling.json" "$c/reports/ceiling_profiles.npz")
    case "$e" in
      jepa) need+=("$f/checkpoints/cond_flow.pt" "norman_r11_flow_hvg_s$s/reports/effect_size.json") ;;
      v2p) need+=("$f/reports/effect_size.json" "$f/reports/profiles_flow.npz" "$f/reports/calibration_flow.json") ;;
      *) need+=("$d/checkpoints/encoder.pt"
                "$f/reports/effect_size.json" "$f/reports/profiles_flow.npz" "$f/reports/calibration_flow.json") ;;
    esac
  done
done
for f in "${need[@]}"; do [ -f "$OUT/$f" ] || { echo "FATAL: missing $OUT/$f"; fail=1; }; done
in_v2p=0; case " $ENCODERS " in *" v2p "*) in_v2p=1 ;; esac
if [ "$in_v2p" = 1 ]; then
  [ -f "$OUT/$STORE/manifest.json" ] || { echo "FATAL: missing store $OUT/$STORE"; fail=1; }
fi
[ "$fail" -eq 1 ] && { echo "PREFLIGHT FAILED; nothing was run."; exit 1; }
if [ "$in_v2p" = 1 ]; then
  python - "$DATA/norman2019" "$OUT/$STORE" <<'PY' || { echo "PREFLIGHT FAILED: the store does not load or match its manifest"; exit 1; }
import sys
from ssllab.data.perturbseq import cache_fingerprint_from_dir
from ssllab.embeddings import load_store
s = load_store(sys.argv[2], expect_fingerprint=cache_fingerprint_from_dir(sys.argv[1]), verify_content=True)
print("store ok", sys.argv[2], s.n, s.width)
PY
fi
echo "preflight OK"

run_parallel() {   # runs the given commands, at most PARALLEL at a time
  # Counts the jobs still running instead of trusting `wait -n` (see run_gf_compare_pod.sh); `jobs -rp`
  # and `sleep` also work in bash 3.2.
  for job in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do sleep 2; done
    eval "$job" &
  done
  wait
}

read_run() {   # $1 = experiment, $2 = Euler steps (20 or 40); the three readouts of one transition run
  local exp=$1 k=$2 sfx="" ; [ "$k" = 40 ] && sfx=_k40
  python $EP/06_eval_effect_size.py --experiment "$exp" --split combo --stage-b transition --transition-steps "$k" \
    --report-name "effect_size$sfx" --output-root "$O" --data-dir "$DATA" --device "$DEV" \
    > "$LOGS/eff_$exp$sfx.log" 2>&1 || { echo "EFFECT FAILED: $exp$sfx"; return; }
  python $EP/19_score_interaction.py --experiment "$exp" --kind transition --transition-steps "$k" --suffix "$sfx" \
    --output-root "$O" --data-dir "$DATA" --device "$DEV" > "$LOGS/int_$exp$sfx.log" 2>&1 || echo "19 FAILED: $exp$sfx"
  python $EP/10_eval_calibration.py --experiment "$exp" --split combo --stage-b transition --transition-steps "$k" \
    --report-name "calibration_transition$sfx" --output-root "$O" --data-dir "$DATA" --device "$DEV" \
    > "$LOGS/pop_$exp$sfx.log" 2>&1 || echo "POP FAILED: $exp$sfx"
}

arm_run() {   # $1 = arm, $2 = encoder, $3 = seed: train, then read
  local exp="norman_r16_$1_$2_s$3"
  python $AO/05_train_transition.py --arm "$1" --experiment "$exp" $(latents_of $2 $3 "$O") --output-root "$O" \
    --data-dir "$DATA" --seed "$3" --epochs "$EPOCHS" --steps-per-epoch "$STEPS" ${limit_flag[@]+"${limit_flag[@]}"} --device "$DEV" \
    > "$LOGS/train_$exp.log" 2>&1 || { echo "TRAIN FAILED: $exp"; return; }
  cp "$O/$(decoder_of $2 $3)/checkpoints/count_decoder.pt" "$O/$exp/checkpoints/count_decoder.pt"
  read_run "$exp" 20
  is_field "$1" && read_run "$exp" 40
  echo "done $exp"
}

jepa_reference() {   # $1 = seed: the frozen-JEPA transport flow read through round 11's decoder
  local exp="norman_r16_flow_jepa_s$1"
  mkdir -p "$O/$exp/checkpoints"
  cp "$O/$(flow_of jepa $1)/checkpoints/cond_flow.pt" "$O/$exp/checkpoints/cond_flow.pt"
  cp "$O/$(decoder_of jepa $1)/checkpoints/count_decoder.pt" "$O/$exp/checkpoints/count_decoder.pt"
  python $EP/06_eval_effect_size.py --experiment "$exp" --split combo --output-root "$O" --data-dir "$DATA" \
    --device "$DEV" > "$LOGS/eff_$exp.log" 2>&1 || { echo "EFFECT FAILED: $exp"; return; }
  python $EP/19_score_interaction.py --experiment "$exp" --kind flow --output-root "$O" --data-dir "$DATA" \
    --device "$DEV" > "$LOGS/int_$exp.log" 2>&1 || echo "19 FAILED: $exp"
  python $EP/10_eval_calibration.py --experiment "$exp" --model flow --split combo --output-root "$O" \
    --data-dir "$DATA" --device "$DEV" > "$LOGS/pop_$exp.log" 2>&1 || echo "POP FAILED: $exp"
  echo "done $exp"
}

probe() {   # $1 = encoder: the round-5 Koopman probe on seed 0's latents (secondary 6)
  local flag; flag=$(latents_of $1 0 "$O")
  if [ "${flag%% *}" = "--latents" ] && ! python $EP/co-adaptation/01_koopman_linearity_probe.py --help 2>/dev/null | grep -q -- "--latents"; then
    echo "probe $1 skipped: the Koopman probe has no --latents option yet"; return
  fi
  python $EP/co-adaptation/01_koopman_linearity_probe.py --experiment "norman_r16_probe_$1" $flag --split combo \
    --pca-dim 20 ${probe_flags[@]+"${probe_flags[@]}"} --output-root "$O" --data-dir "$DATA" --device "$DEV" \
    > "$LOGS/probe_$1.log" 2>&1 && echo "done probe $1" || echo "PROBE FAILED: $1"
}

breakdown() {   # $1 = encoder: where the affine assumption breaks (secondary 9)
  # The interface 07 is to provide: --encoder-name <name>, --encoder <ckpt> or --latents <store>, --output-root,
  # --data-dir, --smoke (tiny settings); it writes norman_r16_affine_breakdown/reports/affine_breakdown_<name>.json
  # with per_pert[<perturbation>] = {affine_residual, added_multimodality, effect_size}, which 06 reads.
  if [ ! -f "$AO/07_affine_breakdown.py" ]; then echo "breakdown $1 skipped: 07_affine_breakdown.py not built yet"; return; fi
  python $AO/07_affine_breakdown.py --encoder-name "$1" $(latents_of $1 0 "$O") --output-root "$O" \
    --data-dir "$DATA" ${breakdown_flags[@]+"${breakdown_flags[@]}"} > "$LOGS/breakdown_$1.log" 2>&1 \
    && echo "done breakdown $1" || echo "BREAKDOWN FAILED: $1"
}

round16() {   # everything under the current O, SEEDS, EPOCHS, STEPS, LIMIT, PARALLEL
  LOGS="$O/round16_logs"; mkdir -p "$LOGS"
  limit_flag=(); [ -n "$LIMIT" ] && limit_flag=(--limit "$LIMIT")
  local jobs=() s a e
  for s in $SEEDS; do
    for e in $ENCODERS; do for a in $ARMS; do jobs+=("arm_run $a $e $s"); done; done
    case " $ENCODERS " in *" jepa "*) jobs+=("jepa_reference $s") ;; esac
  done
  run_parallel "${jobs[@]}"
  jobs=()
  for e in $ENCODERS; do jobs+=("probe $e" "breakdown $e"); done
  PARALLEL="${AUX_PARALLEL:-2}" run_parallel "${jobs[@]}"
}

# ---- 0. smoke ------------------------------------------------------------------------------ #
echo "==== 0. smoke ===="
rm -rf "$SMOKE_ROOT"; mkdir -p "$SMOKE"
links="norman_stage_a norman_additive geneformer_full $(inputs_of 0)"
for d in $links; do
  [ -e "$SMOKE/$d" ] || { [ -e "$OUT/$d" ] && ln -s "$(cd "$OUT/$d" && pwd)" "$SMOKE/$d"; }
done
O="$SMOKE" SEEDS=0 EPOCHS=1 STEPS=5 LIMIT=2000 PARALLEL="${SMOKE_PARALLEL:-4}"
probe_flags=(--seeds 1 --steps 5 --limit-perts 3 --bootstrap 100 --no-fig)
breakdown_flags=(--smoke)
round16 > "$SMOKE_ROOT/round16.out" 2>&1
enc_flags=(--encoders $ENCODERS)
python $AO/06_score_round16.py --output-root "$SMOKE" --data-dir "$DATA" --seeds 0 "${enc_flags[@]}" --smoke --n-boot 500 \
  --out "$SMOKE_ROOT/round16_smoke.json" > "$SMOKE_ROOT/score.out" 2>&1 || echo "SMOKE: scorer FAILED"
bad=$(grep -lE "FAILED|Traceback" "$SMOKE_ROOT"/*.out "$SMOKE"/round16_logs/*.log 2>/dev/null)
if [ -n "$bad" ] || [ ! -f "$SMOKE_ROOT/round16_smoke.json" ]; then
  echo "SMOKE FAILED; nothing full was run. Problem files:"; echo "$bad"; exit 1
fi
grep -E "skipped" "$SMOKE_ROOT/round16.out"
echo "smoke passed"
[ "$ONLY_SMOKE" = "1" ] && { echo "ONLY_SMOKE=1: stopping after the smoke"; exit 0; }

# ---- 1. full ------------------------------------------------------------------------------- #
echo "==== 1. round 16 ===="
O="$OUT" SEEDS="0 1 2" EPOCHS=60 STEPS=100 LIMIT="" PARALLEL="${PARALLEL:-4}"
probe_flags=(--seeds 3 --steps 300)
breakdown_flags=()
round16

# ---- 2. score ------------------------------------------------------------------------------ #
echo "==== 2. scoring ===="
python $AO/06_score_round16.py --output-root "$OUT" --data-dir "$DATA" --out "$OUT/round16_compare.json" \
  > "$OUT/round16_logs/score.log" 2>&1 || echo "SCORER FAILED"
head -40 "$OUT/round16_logs/score.log"
echo "done. fetch: $OUT/round16_compare.json, $OUT/round16_logs, and the reports/ of norman_r16_*"
