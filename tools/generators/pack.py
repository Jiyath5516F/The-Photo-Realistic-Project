"""Assemble Java Edition labPBR resource packs (one per resolution) from ../out/<res>/."""
import os, json, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'out'); PK = os.path.join(HERE, '..', 'packs')
NAMES = {512: '512x', 1024: '1K', 2048: '2K', 4096: '4K'}
README = """Vibe Photoreal Workbench ({label}) - labPBR 1.3 resource pack for Minecraft Java Edition

Contents
  * Oak planks: 5 variations (random per block, also turned 180 deg) to break up tiling.
  * Crafting table: 5 variations, each with its own top and 4 different sides
    (blade/knife, round knife, tailor's shears, leather hides and straps), random per block
    and in 4 rotations. Bottom uses the oak planks.

labPBR maps (per texture: name.png, name_n.png, name_s.png)
  _n: RG = normal (DirectX, Y-), B = material AO, A = height (POM, min 1)
  _s: R = perceptual smoothness, G = F0 (10 = 4 % for wood/leather, 255 = metal using albedo as F0),
      B = porosity (wood 12, leather 18, metal 0), A = 255 (no emission)
  Height uses real dimensions at 2x: full POM depth (0.25 block) = 125 mm of real depth.

Needs a shader with labPBR support (Iris/OptiFine), e.g. Vibe Shader with PBR format = labPBR.

Credits: wood, leather and rust come from photo-scans on Poly Haven (CC0):
  "Wood Planks", "Brown Leather", "Fabric Leather 02", "Rust Coarse 01" - https://polyhaven.com
"""
def build(res):
    label = NAMES[res]; root = os.path.join(PK, f'Vibe_Photoreal_Workbench_{label}')
    if os.path.exists(root): shutil.rmtree(root)
    a = os.path.join(root, 'assets', 'minecraft')
    shutil.copytree(os.path.join(OUT, str(res), 'assets', 'minecraft', 'textures'), os.path.join(a, 'textures'))
    os.makedirs(os.path.join(a, 'blockstates')); os.makedirs(os.path.join(a, 'models', 'block', 'vibe'))
    w = lambda p, d: json.dump(d, open(os.path.join(a, p), 'w'), indent=2)
    tables = []
    for v in range(1, 6):
        t = lambda f: f'minecraft:block/vibe/crafting_table_v{v}_{f}'
        model = {"parent": "minecraft:block/cube", "textures": {
            "particle": t('north'), "down": "minecraft:block/oak_planks", "up": t('top'),
            "north": t('north'), "east": t('east'), "south": t('south'), "west": t('west')}}
        name = 'crafting_table' if v == 1 else f'vibe/crafting_table_v{v}'
        w(f'models/block/{name}.json', model)
        for y in (0, 90, 180, 270):
            e = {"model": f"minecraft:block/{name}"}
            if y: e["y"] = y
            tables.append(e)
    w('blockstates/crafting_table.json', {"variants": {"": tables}})
    planks = []
    for v in range(1, 6):
        if v > 1: w(f'models/block/vibe/oak_planks_v{v}.json', {"parent": "minecraft:block/cube_all", "textures": {"all": f"minecraft:block/vibe/oak_planks_v{v}"}})
        name = 'oak_planks' if v == 1 else f'vibe/oak_planks_v{v}'
        planks += [{"model": f"minecraft:block/{name}"}, {"model": f"minecraft:block/{name}", "y": 180}]
    w('blockstates/oak_planks.json', {"variants": {"": planks}})
    json.dump({"pack": {"pack_format": 34, "supported_formats": [34, 999], "min_format": 34, "max_format": 999,
                        "description": f"Vibe Photoreal Workbench {label} - labPBR oak planks + crafting table"}},
              open(os.path.join(root, 'pack.mcmeta'), 'w'), indent=2)
    open(os.path.join(root, 'README.txt'), 'w').write(README.format(label=label))
    icon = os.path.join(PK, 'pack.png')
    if os.path.exists(icon): shutil.copy(icon, os.path.join(root, 'pack.png'))
    zp = shutil.make_archive(root, 'zip', root)
    print(label, os.path.getsize(zp) // 1048576, 'MB', zp)
if __name__ == '__main__':
    os.makedirs(PK, exist_ok=True)
    for r in (map(int, sys.argv[1:]) if len(sys.argv) > 1 else (512, 1024, 2048, 4096)): build(r)
