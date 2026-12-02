"""Build docs/catalog.json (every block in the latest Minecraft, with Done / Cooking status, plus the file groups the
pack builder needs) and docs/thumbs/ (small previews of every texture in the pack).

A block is Done when every texture its vanilla models use is in this pack. Texture names come from the vanilla
blockstates and models (only their names are stored, no Mojang files). Files that a model or blockstate uses together
stay in one group, so any selection in the builder is a working pack.
Usage: python3 gen_catalog.py <vanilla assets/minecraft dir> <version> java/256 docs"""
import json, os, sys, re
from PIL import Image
VAN, VERSION, PACK, DOCS = sys.argv[1:5]
A = os.path.join(PACK, 'assets', 'minecraft')
files = sorted(os.path.relpath(os.path.join(d, f), PACK).replace(os.sep, '/') for d, _, fs in os.walk(A) for f in fs)
fileset = set(files)

# ---------------------------------------------------------------- texture units and dependency groups (as in gen_parts.py)
def base_of(rel):
    b = rel[:-4]
    for s in ('_n', '_s'):
        if b.endswith(s) and f'{b[:-2]}.png' in fileset: return b[:-2]
    return b
units = {}
for f in files:
    if f.startswith('assets/minecraft/textures/') and f.endswith('.png'): units.setdefault(base_of(f), []).append(f)
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
def tex_node(ref):
    b = 'assets/minecraft/textures/' + ref.split(':')[-1]; return b if b in units else None
def model_file(ref):
    p = 'assets/minecraft/models/' + ref.split(':')[-1] + '.json'; return p if p in fileset else None
def state_models(s):
    vs = [x for v in s.get('variants', {}).values() for x in (v if isinstance(v, list) else [v])]
    vs += [x for p in s.get('multipart', []) for x in (p['apply'] if isinstance(p['apply'], list) else [p['apply']])]
    return [v['model'] for v in vs]
for b in units: find(b)
for f in files:
    if f.startswith('assets/minecraft/models/') and f.endswith('.json'):
        find(f); m = json.load(open(os.path.join(PACK, f)))
        for v in m.get('textures', {}).values():
            t = tex_node(v) if isinstance(v, str) and not v.startswith('#') else None
            if t: union(f, t)
        if 'parent' in m and model_file(m['parent']): union(f, model_file(m['parent']))
    elif f.startswith('assets/minecraft/blockstates/') and f.endswith('.json'):
        find(f)
        for mr in state_models(json.load(open(os.path.join(PACK, f)))):
            if model_file(mr): union(f, model_file(mr))
    elif f.startswith('assets/minecraft/items/') and f.endswith('.json'):
        find(f); nm = f.rsplit('/', 1)[1][:-5]
        for t in (f'assets/minecraft/textures/block/{nm}', f'assets/minecraft/textures/item/{nm}'):
            if t in units: union(f, t)
comps = {}
for node in list(parent): comps.setdefault(find(node), []).append(node)
groups, gid_of = [], {}
for nodes in comps.values():
    texs = [n for n in nodes if n in units]
    if not texs: continue
    gid = len(groups); groups.append(sorted({f for t in texs for f in units[t]} | {n for n in nodes if n.endswith('.json')}))
    for t in texs: gid_of[t] = gid
short = lambda u: u.replace('assets/minecraft/textures/', '')                          # 'block/oak_planks'

# ---------------------------------------------------------------- vanilla blocks and the textures they use
VM = os.path.join(VAN, 'models'); _mc = {}
def vmodel(ref):
    ref = ref.split(':')[-1]
    if ref not in _mc:
        pp = os.path.join(A, 'models', ref + '.json'); p = os.path.join(VM, ref + '.json')            # this pack's model wins
        _mc[ref] = json.load(open(pp)) if os.path.exists(pp) else json.load(open(p)) if os.path.exists(p) else {}
    return _mc[ref]
def resolve(ref):
    """Textures a vanilla model really draws with (follows parents and #references); also whether it has elements."""
    tex, elems, chain, r = {}, False, [], ref
    while r:
        m = vmodel(r); chain.append(m)
        for k, v in m.get('textures', {}).items(): tex.setdefault(k, v)
        if m.get('elements'): elems = True
        r = m.get('parent')
        if r and r.split(':')[-1].startswith('builtin/'): break
    used = set()
    for m in chain:
        for e in m.get('elements', []):
            for f in e.get('faces', {}).values(): used.add(f.get('texture', '').lstrip('#'))
        if m.get('elements'): break
    out = set()
    for k in (used if elems else ['particle']):
        v, seen = tex.get(k), 0
        while isinstance(v, str) and v.startswith('#') and seen < 10: v = tex.get(v[1:]); seen += 1
        if isinstance(v, str): out.add(v.split(':')[-1])
    return out, elems
lang = json.load(open(os.path.join(VAN, 'lang', 'en_us.json')))
ENTITY = {'chest': ['entity/chest/normal'], 'trapped_chest': ['entity/chest/trapped'], 'ender_chest': ['entity/chest/ender']}
EXTRA = {'bell': ['entity/bell/bell_body'], 'enchanting_table': ['entity/enchantment/enchanting_table_book'], 'lectern': ['entity/enchantment/enchanting_table_book']}   # parts the game draws as entities
CATS = [('Wood', r'(oak|spruce|birch|jungle|acacia|dark_oak|mangrove|cherry|pale_oak|bamboo|crimson|warped)_|planks|log|wood\b|leaves|sapling|bookshelf|crafting_table|ladder|chest|barrel|composter'),
        ('Copper', r'copper'),
        ('Nether', r'nether|magma|glowstone|quartz|soul_|basalt|blackstone|crimson|warped|shroomlight|crying_obsidian|ancient_debris|netherite|respawn_anchor|wart'),
        ('End', r'end_|purpur|chorus|dragon'),
        ('Ocean', r'prismarine|sea_|coral|kelp|seagrass|sponge|conduit|turtle|sniffer'),
        ('Ground and plants', r'grass|dirt|podzol|mud|sand(?!stone)|gravel|clay|snow|ice|farmland|moss|flower|tulip|orchid|daisy|poppy|dandelion|allium|bluet|lily|vine|mushroom|fern|bush|cane|cactus|pumpkin|melon|carrot|potato|beetroot|wheat|bamboo|azalea|dripleaf|roots|propagule|frogspawn|hay|petal|berries|cocoa|spore|lichen|eyeblossom|wildflowers|cactus'),
        ('Ores and minerals', r'_ore|raw_|diamond|emerald|lapis|gold|iron|coal|amethyst|redstone_block|calcite|dripstone'),
        ('Redstone', r'redstone|repeater|comparator|piston|observer|hopper|dropper|dispenser|lever|button|pressure_plate|tripwire|target|daylight|lamp|rail|tnt|note_block|sculk|crafter|bell'),
        ('Colour blocks', r'(white|orange|magenta|light_blue|yellow|lime|pink|gray|light_gray|cyan|purple|blue|brown|green|red|black)_'),
        ('Stone', r'stone|cobble|andesite|diorite|granite|deepslate|brick|tuff|obsidian|terracotta|bedrock|smooth|polished|chiseled|cut_|slab|stairs|wall')]
def category(bid):
    for name, rx in CATS:
        if re.search(rx, bid): return name
    return 'Other'
blocks = []
for fn in sorted(os.listdir(os.path.join(VAN, 'blockstates'))):
    bid = fn[:-5]; ps = os.path.join(A, 'blockstates', fn)
    st = json.load(open(ps if os.path.exists(ps) else os.path.join(VAN, 'blockstates', fn))); tex = set(); elems = False
    for mr in state_models(st):
        t, e = resolve(mr); tex |= t; elems = elems or e
    if bid in ENTITY: tex = set(ENTITY[bid])
    elif bid in EXTRA: tex |= set(EXTRA[bid])
    elif not elems: tex = set()                          # drawn by the game (signs, beds, heads, banners, fluids, fire...): no block texture to replace
    if not tex: continue
    tex = sorted(tex); have = [t for t in tex if 'assets/minecraft/textures/' + t in units or any(u.startswith('assets/minecraft/textures/' + t + '_') for u in units if t.startswith('entity/'))]
    g = sorted({gid_of[u] for t in tex for u in units if u == 'assets/minecraft/textures/' + t or (t.startswith('entity/') and u.startswith('assets/minecraft/textures/' + t))})
    done = len(have) == len(tex)
    blocks.append(dict(id=bid, name=lang.get(f'block.minecraft.{bid}', bid.replace('_', ' ').title()), cat=category(bid), done=done,
                       tex=tex, have=len(have), g=g if done else []))
# entities and items in the pack that are not blocks (mobs, item icons)
used = {gi for b in blocks for gi in b['g']}
extras = []
for u in sorted(units):
    s = short(u)
    if s.startswith('block/') or gid_of[u] in used: continue
    nm = s.split('/')[-1]; label = lang.get(f'entity.minecraft.{nm}', lang.get(f'item.minecraft.{nm}', nm.replace('_', ' ').title()))
    extras.append(dict(id=s, name=label, cat='Mobs and items', done=True, tex=[s], have=1, g=[gid_of[u]])); used.add(gid_of[u])
# thumbnails: 128 px JPEG of every base texture (cut-outs on a neutral ground)
T = os.path.join(DOCS, 'thumbs'); os.makedirs(T, exist_ok=True)
for u in units:
    p = os.path.join(PACK, u + '.png'); o = os.path.join(T, short(u).replace('/', '__') + '.jpg')
    im = Image.open(p).convert('RGBA'); w, h = im.size; im = im.crop((0, 0, min(w, h), min(w, h)))
    bg = Image.new('RGBA', im.size, (226, 221, 210, 255)); bg.alpha_composite(im); bg.convert('RGB').resize((128, 128), Image.LANCZOS).save(o, quality=82)
lp = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'latest.json')     # block ids of the newest batch, for the home page
latest = [b for b in json.load(open(lp)) if any(x['id'] == b and x['done'] for x in blocks)] if os.path.exists(lp) else []
out = dict(version=VERSION, latest=latest, blocks=blocks + extras, groups=groups,
           totals=dict(blocks=len(blocks), done=sum(b['done'] for b in blocks), textures=len(units)))
json.dump(out, open(os.path.join(DOCS, 'catalog.json'), 'w'), separators=(',', ':'))
print(f"{len(blocks)} blocks, {out['totals']['done']} done, {len(extras)} extras, {len(groups)} groups, {len(units)} textures")
