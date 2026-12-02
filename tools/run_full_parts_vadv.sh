#!/usr/bin/env bash
# Full 120-epoch training of parts + view-adversarial (weight tag 01 or 03), launched like
# tools/run_full_personvit_experts4.sh. Resumes from model_latest.pth if interrupted.
# Usage: bash tools/run_full_parts_vadv.sh 01|03
cd "$(dirname "$0")/.."
PY=../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
w=$1
cfg=configs/CARGO/visa_personvit_parts_vadv${w}.yml
out=logs/CARGO/ViSA_personvit_parts_vadv${w}
mkdir -p "$out"
resume=(); tag=start
if [ -e "$out/model_latest.pth" ]; then
  resume=(--resume); tag=resume
  n=1; while [ -e "$out/attempt$n" ]; do n=$((n+1)); done; mkdir -p "$out/attempt$n"
  for f in train.stdout.log train.stderr.log; do [ -e "$out/$f" ] && mv "$out/$f" "$out/attempt$n/$f"; done
fi
git rev-parse HEAD > "$out/source_commit.txt"; git diff HEAD > "$out/source_changes.patch" 2>/dev/null
git status --short > "$out/source_status.txt" 2>/dev/null
cp configs/CARGO/visa_personvit_parts_vadv${w}.yml "$out/"
sha256sum weights/personvit_vitb_lup_teacher_e240_s12.pth > "$out/pretrain_sha256.txt"
echo "[$(date '+%F %T')] $tag full personvit_parts_vadv${w}" | tee -a logs/CARGO/runs.log
"$PY" -u tools/train_net.py --config-file "$cfg" "${resume[@]}" > "$out/train.stdout.log" 2> "$out/train.stderr.log"
echo "[$(date '+%F %T')] end full personvit_parts_vadv${w} exit=$?" | tee -a logs/CARGO/runs.log
