#!/bin/bash
# Batch 6 at 4096, then mips. Needs the scans in common.DL plus dl/vcol.json (average colour of each vanilla texture, used as the target hue).
OUT=${1:-../hires6}; mkdir -p logs6
for g in wood concrete terracotta stone misc; do VN=4096 python3 batch6.py $OUT $g > logs6/$g.log 2>&1; echo "done $g rc=$? ($(grep -c ^saved logs6/$g.log) saved)"; done
python3 mip.py $OUT > logs6/mip.log 2>&1; echo "mip done rc=$?"
for r in 4096 2048 1024 512 256; do echo "$r: $(find $OUT/$r -name '*_n.png' | wc -l) textures"; done
