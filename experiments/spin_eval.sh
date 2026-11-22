#!/bin/bash
# Run after experiments/export_mp4.py has written data/spin/mp4 (ok_XX.mp4, fail_XX.mp4).
# rollout-diff on plain mp4 files: calibrate on even-numbered successes, test odd successes + 3 real failures
R=./.venv/Scripts/rollout-diff.exe
V=data/spin/mp4
REF=$(./.venv/Scripts/python.exe -c "
import cv2, glob
c = sorted(glob.glob('$V/ok_*.mp4'))[0::2]
n = sorted(c, key=lambda p: cv2.VideoCapture(p).get(cv2.CAP_PROP_FRAME_COUNT))
print(n[len(n)//2].replace(chr(92), '/'))")
GOOD=$(ls $V/ok_*.mp4 | awk 'NR%2==1' | grep -v "$(basename $REF)")
for FP in global residual; do
  echo "=========== fingerprint $FP, reference $REF"
  $R calibrate "$REF" $GOOD --fp $FP --out out/floor_spin_$FP.json 2>&1 | grep -E "looks alike|timing|wrote"
  for B in $(ls $V/ok_*.mp4 | awk 'NR%2==0') $V/fail_*.mp4; do
    OUT=$($R "$REF" "$B" --floor out/floor_spin_$FP.json --out out/report_spin_${FP}_$(basename $B .mp4).html 2>&1)
    echo "$(basename $B): $(echo "$OUT" | grep -oE 'Result: (PASS|FAIL)')  $(echo "$OUT" | grep -E '^  [A-Z]' | head -2 | tr -s ' ' | tr '\n' '|')"
  done
done
