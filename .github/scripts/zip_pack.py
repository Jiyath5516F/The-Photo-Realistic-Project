"""Zip one java/<res> pack for a GitHub release. Packs over the 2 GiB asset limit are split
into several complete resource packs (each with pack.mcmeta) that Minecraft merges when all are enabled."""
import json, os, sys, zipfile
src, res, out, version = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
LIMIT = int(1.85 * 2**30)
files = []
for d, _, fs in os.walk(src):
    for f in fs:
        p = os.path.join(d, f); files.append((os.path.relpath(p, src), os.path.getsize(p)))
files.sort()
total = sum(s for _, s in files)
meta = json.load(open(os.path.join(src, 'pack.mcmeta')))
base = [f for f in files if '/textures/' not in f[0]]            # pack.mcmeta, pack.png, models, blockstates
tex = [f for f in files if '/textures/' in f[0]]
nparts = max(1, -(-total // LIMIT))
bins = [list(base)] + [[] for _ in range(nparts - 1)]
sizes = [sum(s for _, s in base)] + [0] * (nparts - 1)
groups = {}
for rel, s in tex:                                                 # keep x.png / x_n.png / x_s.png together
    k = rel[:-4].removesuffix('_n').removesuffix('_s'); groups.setdefault(k, []).append((rel, s))
for k, g in sorted(groups.items(), key=lambda kv: -sum(s for _, s in kv[1])):
    i = sizes.index(min(sizes)); bins[i] += g; sizes[i] += sum(s for _, s in g)
names = []
for i, b in enumerate(bins):
    name = f'PhotoRealistic_{res}_{version}' + (f'_part{i + 1}of{nparts}' if nparts > 1 else '') + '.zip'
    m = json.loads(json.dumps(meta))
    if nparts > 1: m['pack']['description'] = f"The Photo Realistic Project {res} - part {i + 1} of {nparts} (enable all {nparts})"
    with zipfile.ZipFile(os.path.join(out, name), 'w', zipfile.ZIP_STORED) as z:   # PNGs are already compressed
        z.writestr('pack.mcmeta', json.dumps(m, indent=2))
        if i > 0 and os.path.exists(os.path.join(src, 'pack.png')): z.write(os.path.join(src, 'pack.png'), 'pack.png')
        for rel, _ in b:
            if rel != 'pack.mcmeta': z.write(os.path.join(src, rel), rel)
    names.append((name, os.path.getsize(os.path.join(out, name))))
    print(name, round(names[-1][1] / 2**20), 'MiB')
split = ''
if nparts > 1:
    split = (f"\n**This resolution is split into {nparts} zips** because GitHub limits each release file to 2 GB. "
             f"Put all {nparts} zips in your `resourcepacks` folder and enable **all of them**. Minecraft merges them, "
             "and the order doesn't matter. A missing part shows purple and black textures.\n")
notes = f"""Photoreal **labPBR 1.3** resource pack for Minecraft Java Edition at **{res}**.
{split}
### Install
1. Download the zip{'s' if nparts > 1 else ''} below.
2. Put {'them' if nparts > 1 else 'it'} in your resource packs folder:
   - Windows: `%appdata%\\.minecraft\\resourcepacks`
   - macOS: `~/Library/Application Support/minecraft/resourcepacks`
   - Linux: `~/.minecraft/resourcepacks`
3. Enable it in-game, and set your shader's PBR format to labPBR (Iris or OptiFine).

### Contents
- **Oak set:** planks (5 random variations), log, stripped log, leaves, door, trapdoor
- **Crafting table:** 5 random variations, each with 4 different sides and a top
- **Ground:** grass, dirt, sand, gravel, clay, snow, farmland
- **Stone:** stone, cobblestone, mossy cobblestone, andesite, diorite, granite, deepslate, sandstone, obsidian, bricks, stone bricks, smooth stone
- **Ores:** all 8 ores in stone and deepslate versions; iron, gold, diamond and coal blocks; furnace
- **Torch and lantern:** new 3D models, glowing flame and panes
- **Mobs:** zombie, skeleton, sheep (wool and undercoat), iron golem (with crack overlays)

Built from CC0 photo-scans from [Poly Haven](https://polyhaven.com). Total size {round(total / 2**20)} MiB.
"""
open(os.path.join(out, '..', 'notes.md'), 'w').write(notes)
