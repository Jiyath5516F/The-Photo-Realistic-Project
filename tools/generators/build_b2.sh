#!/bin/bash
# Batch 2: redo ores + storage blocks, add new blocks; all at 4096, one job at a time, then mip to 2048..256.
cd "$(dirname "$0")"; export VN=4096; OUT=../hires2; mkdir -p $OUT logs2
for j in "ores2.py $OUT ores" "ores2.py $OUT storage" "batch2.py $OUT hay" "batch2.py $OUT spruce" "batch2.py $OUT bookshelf" \
         "batch2.py $OUT wool" "batch2.py $OUT glass" "batch2.py $OUT ladder" "batch2.py $OUT chest"; do
  python3 $j > "logs2/$(echo $j | tr ' /.' '___').log" 2>&1 && echo "done: $j ($(grep -c saved logs2/$(echo $j | tr ' /.' '___').log) saved)" || echo "FAILED: $j"
done
python3 mip.py $OUT > logs2/mip.log 2>&1 && echo "mip done" || echo "mip FAILED"
grep -h ERROR logs2/mip.log | head
for r in 4096 2048 1024 512 256; do echo "$r: $(find $OUT/$r -name '*_n.png' | wc -l) textures $(du -sh $OUT/$r | cut -f1)"; done
