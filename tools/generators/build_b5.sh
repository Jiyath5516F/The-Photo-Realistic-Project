#!/bin/bash
# Batch 5 at 4096, then mips. Run from tools/generators with the scans in common.DL (repo4k/ holds copper_block and obsidian from the 4K pack).
OUT=${1:-../hires5}; mkdir -p logs5
for g in copper nether ice pumpkin misc; do VN=4096 python3 batch5.py $OUT $g > logs5/$g.log 2>&1; echo "done $g rc=$? ($(grep -c ^saved logs5/$g.log) saved)"; done
python3 mip.py $OUT > logs5/mip.log 2>&1; echo "mip done rc=$?"
for r in 4096 2048 1024 512 256; do echo "$r: $(find $OUT/$r -name '*_n.png' | wc -l) textures"; done
