#!/usr/bin/env bash
# Round-1 fine-tune on a remote GPU host.
# This script does not rent, start, or stop a machine.
#
# Required:
#   WHALEMIX_SSH_KEY       private key path (never a default)
#   WHALEMIX_CHECKPOINT    local Whale-Mix final.pt
#   WHALEMIX_BUNDLE        local Light v1 bundle directory
#   WHALEMIX_LABELS        local human_labels.json (from inventory_dryad.py)
#   WHALEMIX_TEACHER_TAR   tar that contains teacher-scores/
#   WHALEMIX_SEALED_WAV_ROOT  local sealed wav tree
# Optional:
#   WHALEMIX_SSH_USER      default: root
#   WHALEMIX_REMOTE_ROOT   remote working directory (required)
#   WHALEMIX_SRC           repo root; default: four levels above this script
#
# Usage: WHALEMIX_SSH_KEY=... ... bash run_r1_gpu.sh <ssh-port> <ssh-host>
set -euo pipefail
PORT=${1:?ssh-port}
HOST=${2:?ssh-host}
KEY=${WHALEMIX_SSH_KEY:?set WHALEMIX_SSH_KEY to the private key path}
USER_NAME=${WHALEMIX_SSH_USER:-root}
REMOTE=${WHALEMIX_REMOTE_ROOT:?set WHALEMIX_REMOTE_ROOT}
: "${WHALEMIX_CHECKPOINT:?set WHALEMIX_CHECKPOINT}"
: "${WHALEMIX_BUNDLE:?set WHALEMIX_BUNDLE}"
: "${WHALEMIX_LABELS:?set WHALEMIX_LABELS}"
: "${WHALEMIX_TEACHER_TAR:?set WHALEMIX_TEACHER_TAR}"
: "${WHALEMIX_SEALED_WAV_ROOT:?set WHALEMIX_SEALED_WAV_ROOT}"

FT=$(cd "$(dirname "$0")" && pwd)
REPO=${WHALEMIX_SRC:-$(cd "$FT/../../../.." && pwd)}
TRAINING=$REPO/app/training
K=(-i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new)
S=(ssh "${K[@]}" -p "$PORT" "${USER_NAME}@${HOST}")

"${S[@]}" "mkdir -p $REMOTE/ft-r1/teacher-scores $REMOTE/ft-r1/run $REMOTE/scripts $REMOTE/runs/final $REMOTE/training $REMOTE/light-v1-bundle $REMOTE/sealed-wavs $REMOTE/sealed-eval $REMOTE/mars-2015"

scp "${K[@]}" -P "$PORT" \
  "$FT/finetune_r1.py" "$FT/hl_common.py" "$FT/mine_hardneg.py" \
  "$FT/mars-days.txt" "$TRAINING/eval/sealed/sealed-manifest.jsonl" \
  "${USER_NAME}@${HOST}:$REMOTE/ft-r1/"
scp "${K[@]}" -P "$PORT" "$WHALEMIX_LABELS" "${USER_NAME}@${HOST}:$REMOTE/ft-r1/human_labels.json"
scp "${K[@]}" -P "$PORT" "$FT/mining/hardneg.json" "${USER_NAME}@${HOST}:$REMOTE/ft-r1/hardneg.json"
scp "${K[@]}" -P "$PORT" "$TRAINING/whale_mix/model_v2.py" "$TRAINING/whale_mix/train_v4.py" \
  "${USER_NAME}@${HOST}:$REMOTE/scripts/"
tar cf - -C "$TRAINING" --exclude=__pycache__ --exclude='*.pyc' whalemix_training pyproject.toml | "${S[@]}" "tar xf - -C $REMOTE/training"
scp "${K[@]}" -P "$PORT" "$WHALEMIX_BUNDLE"/* "${USER_NAME}@${HOST}:$REMOTE/light-v1-bundle/"
scp "${K[@]}" -P "$PORT" "$WHALEMIX_CHECKPOINT" "${USER_NAME}@${HOST}:$REMOTE/runs/final/final.pt"
if [[ -d $FT/run/human-cache ]]; then
  tar cf - -C "$FT/run" human-cache | "${S[@]}" "tar xf - -C $REMOTE/ft-r1/run"
fi
rm -rf /tmp/whale-mix-teacher-scores
mkdir -p /tmp/whale-mix-teacher-scores
tar xf "$WHALEMIX_TEACHER_TAR" -C /tmp/whale-mix-teacher-scores
(cd /tmp/whale-mix-teacher-scores/teacher-scores && tar cf - $(sed 's/$/.npz/' "$FT/mars-days.txt")) | "${S[@]}" "tar xf - -C $REMOTE/ft-r1/teacher-scores"
scp "${K[@]}" -P "$PORT" "$TRAINING/eval/sealed/predict_sealed.py" "$TRAINING/eval/sealed/sealed-manifest.jsonl" \
  "${USER_NAME}@${HOST}:$REMOTE/sealed-eval/"
tar cf - -C "$WHALEMIX_SEALED_WAV_ROOT" . | "${S[@]}" "tar xf - -C $REMOTE/sealed-wavs"

"${S[@]}" "cd $REMOTE/mars-2015 && cat $REMOTE/ft-r1/mars-days.txt | xargs -P 12 -I{} sh -c 'd={}; m=\$(echo \$d | cut -c10-11); [ -s \$d.wav ] || curl -sf -o \$d.wav https://pacific-sound-2khz.s3.us-west-2.amazonaws.com/2015/\$m/\$d.wav'; ls *.wav | wc -l; du -sh ."

"${S[@]}" "cd $REMOTE/ft-r1 && PYTHONPATH=$REMOTE/scripts:$REMOTE/training WHALEMIX_SCRIPTS=$REMOTE/scripts WHALEMIX_TRAINING_SRC=$REMOTE/training nohup timeout 75m python -u finetune_r1.py --hardneg $REMOTE/ft-r1/hardneg.json --bundle $REMOTE/light-v1-bundle --init $REMOTE/runs/final/final.pt --labels $REMOTE/ft-r1/human_labels.json --mars-wav-dir $REMOTE/mars-2015 --teacher-dir $REMOTE/ft-r1/teacher-scores --sealed-manifest $REMOTE/ft-r1/sealed-manifest.jsonl --out-dir $REMOTE/ft-r1/run --workers 16 > run/train.log 2>&1 &"
echo "watch: ssh -p $PORT ${USER_NAME}@${HOST} tail -f $REMOTE/ft-r1/run/train.log"
