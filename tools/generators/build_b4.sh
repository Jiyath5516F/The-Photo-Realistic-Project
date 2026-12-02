#!/bin/bash
# Batch 4 (mangrove + swamp) at 4096, then mips. Run from tools/generators with the scans in common.DL.
set -e; OUT=${1:-../hires4}; mkdir -p logs4
for g in mud wood roots plants propagule; do VN=4096 python3 batch4.py $OUT $g > logs4/$g.log 2>&1; echo "done $g ($(grep -c ^saved logs4/$g.log) saved)"; done
for w in door_bottom door_top trapdoor; do python3 door.py $OUT $w mangrove > logs4/$w.log 2>&1; echo "done mangrove $w"; done
python3 mip.py $OUT > logs4/mip.log 2>&1; echo "mip done"
for r in 4096 2048 1024 512 256; do echo "$r: $(find $OUT/$r -name '*_n.png' | wc -l) textures"; done
