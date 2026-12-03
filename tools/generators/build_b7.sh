#!/bin/bash
# Batch 7 at 4096, then mips. Needs the scans in common.DL plus dl/vcol.json (average colour of each vanilla texture, used as the target hue).
OUT=${1:-../hires7}; mkdir -p logs7
for g in powder nether ocean stone wood misc; do VN=4096 python3 batch7.py $OUT $g > logs7/$g.log 2>&1; echo "done $g rc=$? ($(grep -c ^saved logs7/$g.log) saved)"; done
python3 mip.py $OUT > logs7/mip.log 2>&1; echo "mip done rc=$?"
for r in 4096 2048 1024 512 256; do echo "$r: $(find $OUT/$r -name '*_n.png' | wc -l) textures"; done
