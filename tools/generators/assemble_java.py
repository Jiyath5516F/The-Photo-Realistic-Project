"""Assemble ready-to-use Java resource-pack folders per resolution from a hires/<res>/ texture tree."""
import os, sys, json, shutil
from PIL import Image
SRC, DST, MODELS, ICONS, ICON_PNG = sys.argv[1:6]          # hires root, java out root, tl models dir, icon dir, pack.png
LABEL = {4096: '4K', 2048: '2K', 1024: '1K', 512: '512', 256: '256'}
def build(res):
    root = os.path.join(DST, LABEL[res]); a = os.path.join(root, 'assets', 'minecraft')
    if os.path.exists(root): shutil.rmtree(root)
    shutil.copytree(os.path.join(SRC, str(res), 'assets', 'minecraft', 'textures'), os.path.join(a, 'textures'))
    os.makedirs(os.path.join(a, 'blockstates')); os.makedirs(os.path.join(a, 'models', 'block', 'vibe')); os.makedirs(os.path.join(a, 'models', 'item'))
    w = lambda p, d: json.dump(d, open(os.path.join(a, p), 'w'), indent=2)
    tables = []
    for v in range(1, 6):
        t = lambda f: f'minecraft:block/vibe/crafting_table_v{v}_{f}'
        name = 'crafting_table' if v == 1 else f'vibe/crafting_table_v{v}'
        w(f'models/block/{name}.json', {"parent": "minecraft:block/cube", "textures": {"particle": t('north'), "down": "minecraft:block/oak_planks",
          "up": t('top'), "north": t('north'), "east": t('east'), "south": t('south'), "west": t('west')}})
        tables += [dict({"model": f"minecraft:block/{name}"}, **({"y": y} if y else {})) for y in (0, 90, 180, 270)]
    w('blockstates/crafting_table.json', {"variants": {"": tables}})
    planks = []
    for v in range(1, 6):
        name = 'oak_planks' if v == 1 else f'vibe/oak_planks_v{v}'
        if v > 1: w(f'models/block/{name}.json', {"parent": "minecraft:block/cube_all", "textures": {"all": f"minecraft:block/{name}"}})
        planks += [{"model": f"minecraft:block/{name}"}, {"model": f"minecraft:block/{name}", "y": 180}]
    w('blockstates/oak_planks.json', {"variants": {"": planks}})
    side = "minecraft:block/grass_block_side"
    w('models/block/grass_block.json', {"parent": "minecraft:block/cube", "textures": {"particle": "minecraft:block/dirt", "down": "minecraft:block/dirt",
      "up": "minecraft:block/grass_block_top", "north": side, "east": side, "south": side, "west": side}})
    w('models/block/oak_leaves.json', {"parent": "minecraft:block/cube_all", "textures": {"all": "minecraft:block/oak_leaves"}})
    for f in ('torch', 'wall_torch', 'lantern', 'lantern_hanging'): shutil.copy(os.path.join(MODELS, 'block', f + '.json'), os.path.join(a, 'models', 'block'))
    for f in ('torch', 'lantern'): shutil.copy(os.path.join(MODELS, 'item', f + '.json'), os.path.join(a, 'models', 'item'))
    os.makedirs(os.path.join(a, 'textures', 'item', 'vibe'), exist_ok=True); isz = min(res, 1024)
    for f in ('torch', 'lantern'):
        Image.open(os.path.join(ICONS, f'render_{f}.png')).resize((isz, isz), Image.LANCZOS).save(os.path.join(a, 'textures', 'item', 'vibe', f + '.png'))
    json.dump({"pack": {"pack_format": 34, "supported_formats": [34, 999], "min_format": 34, "max_format": 999,
                        "description": f"The Photo Realistic Project {LABEL[res]} - labPBR"}}, open(os.path.join(root, 'pack.mcmeta'), 'w'), indent=2)
    shutil.copy(ICON_PNG, os.path.join(root, 'pack.png'))
    n = sum(1 for _ in os.scandir(os.path.join(a, 'textures', 'block')))
    print(LABEL[res], 'assembled')
if __name__ == '__main__':
    for r in (4096, 2048, 1024, 512, 256): build(r)
