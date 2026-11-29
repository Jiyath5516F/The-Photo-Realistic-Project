#!/bin/bash
# Rebuild every texture at 4096, add the workbench set, then mip down to 2048/1024/512/256.
cd "$(dirname "$0")"; OUT=../hires; mkdir -p $OUT logs
export VN=4096
jobs=(
 "survival.py $OUT natural" "survival.py $OUT stone" "survival.py $OUT ores" "survival.py $OUT metal" "survival.py $OUT furnace"
 "blocks.py $OUT stone cobblestone mossy" "blocks.py $OUT log stripped" "blocks.py $OUT leaves" "grass.py $OUT"
 "door.py $OUT door_bottom" "door.py $OUT door_top" "door.py $OUT trapdoor" "torch_lantern.py $OUT torch" "torch_lantern.py $OUT lantern")
printf '%s\n' "${jobs[@]}" | xargs -P 3 -I{} sh -c 'python3 {} > "logs/hi_$(echo {} | tr " /." "___").log" 2>&1 && echo "done: {}" || echo "FAILED: {}"'
mkdir -p $OUT/4096/assets/minecraft/textures/block && cp -r ../out/4096/assets/minecraft/textures/block/. $OUT/4096/assets/minecraft/textures/block/
python3 mip.py $OUT > logs/hi_mip.log 2>&1 && echo "mip done" || echo "mip FAILED"
for r in 4096 2048 1024 512 256; do echo "$r: $(find $OUT/$r -name '*_n.png' | wc -l) textures $(du -sh $OUT/$r | cut -f1)"; done
