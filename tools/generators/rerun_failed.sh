#!/bin/bash
# Serial reruns (one 4K job at a time to stay inside memory), then rebuild every lower resolution.
cd "$(dirname "$0")"; export VN=4096; OUT=../hires
for j in "survival.py $OUT stone" "survival.py $OUT metal" "survival.py $OUT furnace" "blocks.py $OUT mossy" "torch_lantern.py $OUT lantern"; do
  python3 $j > "logs/re_$(echo $j | tr ' /.' '___').log" 2>&1 && echo "done: $j" || echo "FAILED: $j"
done
python3 mip.py $OUT > logs/re_mip.log 2>&1 && echo "mip done" || echo "mip FAILED"
for r in 4096 2048 1024 512 256; do echo "$r: $(find $OUT/$r -name '*_n.png' | wc -l) textures $(du -sh $OUT/$r | cut -f1)"; done
