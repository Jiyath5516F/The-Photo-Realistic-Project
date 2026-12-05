"""Split a resource pack into download parts of at most MAX textures each, for docs/parts.json.

A "texture" is one base image plus its labPBR maps (x.png, x_n.png, x_s.png). Textures that a model or blockstate
uses together stay in the same part, together with those models and blockstates, so every part works on its own.
Every resolution has the same file names, so one list serves all of them.
Usage: python3 gen_parts.py java/256 docs/parts.json [MAX]"""
import json, os, sys
PACK, OUT = sys.argv[1], sys.argv[2]; MAX = int(sys.argv[3]) if len(sys.argv) > 3 else 100
A = os.path.join(PACK, 'assets', 'minecraft')
files = sorted(os.path.relpath(os.path.join(d, f), PACK).replace(os.sep, '/') for d, _, fs in os.walk(A) for f in fs)
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
def base_of(rel):                       # textures/block/x_n.png -> textures/block/x
    b = rel[:-4]
    for s in ('_n', '_s'):
        if b.endswith(s) and f'{b[:-2]}.png' in fileset: return b[:-2]
    return b
fileset = set(files)
units = {}                              # base -> [files]
for f in files:
    if f.startswith('assets/minecraft/textures/') and f.endswith('.png'): units.setdefault(base_of(f), []).append(f)
def tex_node(ref):                      # "minecraft:block/x" or "block/x" -> unit base, if the pack has it
    b = 'assets/minecraft/textures/' + ref.split(':')[-1]
    return b if b in units else None
def model_file(ref):
    p = 'assets/minecraft/models/' + ref.split(':')[-1] + '.json'
    return p if p in fileset else None
for b in units: find(b)
for f in files:
    if f.startswith('assets/minecraft/models/') and f.endswith('.json'):
        find(f); m = json.load(open(os.path.join(PACK, f)))
        for v in m.get('textures', {}).values():
            t = tex_node(v) if isinstance(v, str) and not v.startswith('#') else None
            if t: union(f, t)
        if 'parent' in m and model_file(m['parent']): union(f, model_file(m['parent']))
    elif f.startswith('assets/minecraft/blockstates/') and f.endswith('.json'):
        find(f); s = json.load(open(os.path.join(PACK, f)))
        vs = [x for v in s.get('variants', {}).values() for x in (v if isinstance(v, list) else [v])]
        vs += [x for p in s.get('multipart', []) for x in (p['apply'] if isinstance(p['apply'], list) else [p['apply']])]
        for v in vs:
            mf = model_file(v['model'])
            if mf: union(f, mf)
for f in files:                         # 1.21.4+ item definitions: keep them with the block or item texture of the same name
    if f.startswith('assets/minecraft/items/') and f.endswith('.json'):
        find(f); nm = f.rsplit('/', 1)[1][:-5]
        for t in (f'assets/minecraft/textures/block/{nm}', f'assets/minecraft/textures/item/{nm}'):
            if t in units: union(f, t)
comps = {}
for node in list(parent): comps.setdefault(find(node), []).append(node)

CATS = [('Wood, crafting & storage', ('planks', '_log', 'leaves', 'crafting_table', 'bookshelf', 'ladder', 'door', 'trapdoor', 'entity/chest', 'hay_block', 'mangrove', 'crimson_stem', 'warped_stem', 'bamboo')),
        ('Ground & plants', ('grass', 'dirt', 'podzol', 'mud', 'sand', 'gravel', 'clay', 'snow', 'farmland', 'moss_block', 'carrot', 'wildflowers', 'lily_pad', 'vine', 'orchid', 'sugar_cane', 'mushroom', 'frogspawn', 'melon', 'nylium', 'mycelium', 'moss', 'wart_block', 'kelp', 'sculk', 'mushroom_block', 'mushroom_stem', 'coral', 'cactus', 'soul_soil')),
        ('Ores & metals', ('_ore', 'raw_', 'iron_block', 'gold_block', 'copper_block', 'diamond_block', 'emerald_block', 'lapis_block', 'redstone_block', 'coal_block', 'netherite', 'ancient_debris', 'lodestone')),
        ('Stone & building', ('stone', 'cobble', 'andesite', 'diorite', 'granite', 'deepslate', 'brick', 'obsidian', 'tuff', 'terracotta', 'glass', 'wool', 'clay', 'concrete', 'calcite', 'dripstone', 'basalt', 'blackstone', 'prismarine', 'purpur', 'quartz', 'cinnabar', 'sulfur', 'resin', 'end_stone', 'bedrock')),
        ('Machines & workstations', ('piston', 'observer', 'dispenser', 'dropper', 'smoker', 'blast_furnace', 'cauldron', 'smithing', 'fletching', 'cartography', 'loom', 'barrel', 'composter', 'beehive', 'bee_nest', 'note_block', 'jukebox', 'target', 'spawner', 'heavy_core')),
        ('Lights, furnace & mobs', ('torch', 'lantern', 'furnace', 'froglight', 'entity/'))]
def category(names):
    for i, (_, keys) in enumerate(CATS):
        if any(any(k in n for k in keys) for n in names): return i
    return len(CATS)
groups = []
for nodes in comps.values():
    texs = sorted(n for n in nodes if n in units)
    if not texs: continue                                    # a model or blockstate that only uses vanilla textures: nothing to show
    fl = sorted({f for t in texs for f in units[t]} | {n for n in nodes if n.endswith('.json')})
    groups.append(dict(cat=category(texs), first=texs[0], textures=len(texs), files=fl))
groups.sort(key=lambda g: (g['cat'], g['first']))
parts, cur = [], None
for g in groups:
    if g['textures'] > MAX: raise SystemExit(f"group starting {g['first']} has {g['textures']} textures > {MAX}")
    if cur is None or cur['textures'] + g['textures'] > MAX: cur = dict(textures=0, files=[], cats=[]); parts.append(cur)
    cur['textures'] += g['textures']; cur['files'] += g['files']
    cn = CATS[g['cat']][0] if g['cat'] < len(CATS) else 'Other'
    if cn not in cur['cats']: cur['cats'].append(cn)
covered = sorted(f for p in parts for f in p['files'])
missing = [f for f in files if f.startswith('assets/minecraft/textures/') and f not in covered]
assert not missing, missing[:5]
out = dict(max_textures=MAX, total_textures=len(units), parts=[dict(name=f'Part {i + 1}', label=' · '.join(p['cats']), textures=p['textures'], files=p['files']) for i, p in enumerate(parts)])
os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True); json.dump(out, open(OUT, 'w'), indent=1)
for p in out['parts']: print(p['name'], p['textures'], 'textures,', len(p['files']), 'files |', p['label'])
print('total', len(units), 'textures in', len(parts), 'parts; models/blockstates included:', sum(f.endswith('.json') for f in covered))
