"""3D plant models (Java JSON): crops as 4 crossed planes at angles plus a 'hash' ring, grass as 3 rotated planes,
wildflowers keep vanilla's flowerbed models (the textures carry the detail). Writes into OUT/assets/minecraft."""
import json, os, sys
A = os.path.join(sys.argv[1], 'assets', 'minecraft'); os.makedirs(os.path.join(A, 'models', 'block'), exist_ok=True); os.makedirs(os.path.join(A, 'blockstates'), exist_ok=True)
def plane(x0, x1, y0, y1, z, ang, tex='#t', uv=(0, 0, 16, 16), tint=None, origin=(8, 8, 8)):
    f = {"uv": list(uv), "texture": tex}
    if tint is not None: f["tintindex"] = tint
    return {"from": [x0, y0, z], "to": [x1, y1, z], "rotation": {"origin": list(origin), "axis": "y", "angle": ang, "rescale": True},
            "shade": False, "faces": {"north": dict(f), "south": dict(f)}}
def crop(stage):
    tex = f"minecraft:block/carrots_stage{stage}"
    els = [plane(0, 16, -1, 15, 8, a) for a in (-45, 45)]                                   # big cross through the middle
    for z, a in ((4, 22.5), (12, -22.5)):                                                     # two offset rows at a slant: fuller, less "X"
        els.append(plane(0, 16, -1, 15, z, a, origin=(8, 8, z)))
    return {"parent": "minecraft:block/block", "ambientocclusion": False, "textures": {"t": tex, "particle": tex}, "elements": els}
def grass(name, tex):
    # untinted: the textures are already full photographic colour (same choice as the grass block and leaves)
    els = [plane(0.8, 15.2, 0, 16, 8, a) for a in (-45, 45, 22.5)]
    return {"parent": "minecraft:block/block", "ambientocclusion": False, "textures": {"t": tex, "particle": tex}, "elements": els}
w = lambda p, d: json.dump(d, open(os.path.join(A, p), 'w'), indent=1)
for s in range(4): w(f'models/block/carrots_stage{s}.json', crop(s))
w('models/block/short_grass.json', grass('short_grass', 'minecraft:block/short_grass'))
w('models/block/grass.json', grass('grass', 'minecraft:block/grass'))
w('models/block/tall_grass_bottom.json', grass('tall_grass_bottom', 'minecraft:block/tall_grass_bottom'))
w('models/block/tall_grass_top.json', grass('tall_grass_top', 'minecraft:block/tall_grass_top'))
# random rotation for the grass so neighbouring tufts differ (the cross is symmetric, so 4 y-rotations look distinct)
for n in ('short_grass', 'grass'):
    w(f'blockstates/{n}.json', {"variants": {"": [{"model": f"minecraft:block/{n}", **({"y": y} if y else {})} for y in (0, 90, 180, 270)]}})
w('blockstates/tall_grass.json', {"variants": {"half=lower": [{"model": "minecraft:block/tall_grass_bottom", **({"y": y} if y else {})} for y in (0, 90, 180, 270)],
                                               "half=upper": [{"model": "minecraft:block/tall_grass_top", **({"y": y} if y else {})} for y in (0, 90, 180, 270)]}})
print('plant models written')
