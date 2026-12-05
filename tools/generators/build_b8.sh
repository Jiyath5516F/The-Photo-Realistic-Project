#!/bin/bash
# Batch 8: build every group at 4096, then mip to 2K/1K/512/256.
OUT=${1:-../hires8}; mkdir -p logs8
for g in reef rock wood work mech; do VN=4096 python3 batch8.py $OUT $g > logs8/$g.log 2>&1; echo "done $g rc=$? ($(grep -c ^saved logs8/$g.log) saved)"; done
python3 mip.py $OUT > logs8/mip.log 2>&1; echo "mip done rc=$?"
for r in 4096 2048 1024 512 256; do echo "$r: $(find $OUT/$r -name '*_n.png' | wc -l) textures"; done
