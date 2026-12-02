#!/usr/bin/env bash
# Waits for the vadv03 pilot bootstrap, applies the pre-registered rule, launches one E120.
cd "/c/Project/CV final project/ViSA"
J=../dlfm_probe/val_bootstrap.json; KEY='personvit_parts_vadv03 - personvit_parts_vadv_seed1'
for i in $(seq 1 720); do  # up to 6 h
  grep -q "$KEY" "$J" 2>/dev/null && break; sleep 30
done
grep -q "$KEY" "$J" || { echo "[$(date '+%F %T')] vadv03 bootstrap missing; nothing launched"; exit 1; }
w=$(../.venv/Scripts/python.exe - <<'PY'
import json
d = json.load(open('../dlfm_probe/val_bootstrap.json'))
def m(a, b, p): return d[f'{a} - {b}'][p]['mAP']['diff']
parts = ['personvit_parts', 'personvit_parts_seed1']
ag01 = sum(m(v, p, 'AG') for v in ['personvit_parts_vadv', 'personvit_parts_vadv_seed1'] for p in parts) / 4
ag03 = sum(m('personvit_parts_vadv03', p, 'AG') for p in parts) / 2
guard = {q: sum(m('personvit_parts_vadv03', p, q) for p in parts) / 2 for q in ['ALL', 'AA', 'GG']}
ok = guard['ALL'] >= -0.2 and guard['AA'] >= -0.3 and guard['GG'] >= -0.3
w = '03' if (ok and ag03 >= ag01) else '01'
open('../dlfm_probe/e120_decision.txt', 'w').write(
    f'AG gain vs parts: w0.1 {ag01:.3f} (2 seeds), w0.3 {ag03:.3f} (1 seed); w0.3 guards {guard} ok={ok}; chosen weight tag {w}\n')
print(w)
PY
)
echo "[$(date '+%F %T')] decision: $(cat ../dlfm_probe/e120_decision.txt)"
bash tools/run_full_parts_vadv.sh "$w"
