"""Java block models for the torch / wall torch / lantern / hanging lantern (16 units = 1 block)."""
import json, os, sys
OUT = os.path.join(sys.argv[1], 'assets/minecraft/models')
def box(frm, to, faces, rot=None, shade=True):
    e = {"from": frm, "to": to, "faces": faces}
    if rot: e["rotation"] = rot
    if not shade: e["shade"] = False
    return e
def sides(uv, tex='#t', dirs=('north', 'east', 'south', 'west')): return {d: {"uv": uv, "texture": tex} for d in dirs}
def plane_x(frm, to, uv, rot=None):   # zero-thickness plane facing +-z
    return box(frm, to, {"north": {"uv": uv, "texture": "#t"}, "south": {"uv": uv, "texture": "#t"}}, rot, shade=False)
def plane_z(frm, to, uv, rot=None):   # facing +-x
    return box(frm, to, {"east": {"uv": uv, "texture": "#t"}, "west": {"uv": uv, "texture": "#t"}}, rot, shade=False)

STICK, STICK_END, HEAD, HEAD_TOP, HEAD_BOT, FLAME = [0, 0, 1.5, 8.5], [1.5, 0, 3, 1.5], [3, 0, 5.5, 3], [5.5, 0, 8, 2.5], [3, 3, 5.5, 5.5], [8, 0, 13, 6.5]
def torch_parts(rot=None, dx=0.0, dy=0.0):
    f = lambda a: a
    stick = box([7.25 + dx, 0 + dy, 7.25], [8.75 + dx, 8.5 + dy, 8.75], dict(sides(STICK), down={"uv": STICK_END, "texture": "#t"}), rot)
    head = box([6.75 + dx, 7.5 + dy, 6.75], [9.25 + dx, 10.5 + dy, 9.25], dict(sides(HEAD), up={"uv": HEAD_TOP, "texture": "#t"}, down={"uv": HEAD_BOT, "texture": "#t"}), rot)
    return [stick, head]
torch = {"ambientocclusion": False, "textures": {"t": "minecraft:block/vibe/torch", "particle": "minecraft:block/vibe/torch"},
         "elements": torch_parts() + [
             plane_x([5.5, 10, 8], [10.5, 16.5, 8], FLAME, {"origin": [8, 8, 8], "axis": "y", "angle": 45}),
             plane_x([5.5, 10, 8], [10.5, 16.5, 8], FLAME, {"origin": [8, 8, 8], "axis": "y", "angle": -45})]}
# wall torch: leans 22.5 deg away from the wall (vanilla pivot), flame stays upright above the tilted head
rot = {"origin": [0, 3.5, 8], "axis": "z", "angle": -22.5}
wall = {"ambientocclusion": False, "textures": {"t": "minecraft:block/vibe/torch", "particle": "minecraft:block/vibe/torch"},
        "elements": [
            box([-0.75, 3.5, 7.25], [0.75, 12, 8.75], dict(sides(STICK), down={"uv": STICK_END, "texture": "#t"}), rot),
            box([-1.25, 11, 6.75], [1.25, 14, 9.25], dict(sides(HEAD), up={"uv": HEAD_TOP, "texture": "#t"}, down={"uv": HEAD_BOT, "texture": "#t"}), rot),
            plane_x([1.52, 13.2, 8], [6.52, 19.7, 8], FLAME, {"origin": [4.02, 13.2, 8], "axis": "y", "angle": 45}),
            plane_x([1.52, 13.2, 8], [6.52, 19.7, 8], FLAME, {"origin": [4.02, 13.2, 8], "axis": "y", "angle": -45})]}

PANE, POST, PLATE_TOP, PLATE_SIDE, CAP_SIDE, CAP_TOP, CHIM_SIDE, CHIM_TOP, BAIL, CHAIN = (
    [0, 0, 6, 7], [6, 0, 6.75, 7], [0, 7, 7, 14], [0, 14, 7, 15], [7, 8, 12, 9.25], [7, 9.5, 12, 14.5], [12, 0, 15, 1], [12, 1, 15, 4], [12, 4, 16, 8], [7, 0, 10, 5.5])
def lantern_parts(y):
    els = [box([4.5, y, 4.5], [11.5, y + 1, 11.5], dict(sides(PLATE_SIDE), up={"uv": PLATE_TOP, "texture": "#t"}, down={"uv": PLATE_TOP, "texture": "#t"})),
           box([5, y + 1, 5], [11, y + 8, 11], sides(PANE))]
    for (x, z) in ((4.6, 4.6), (10.6, 4.6), (4.6, 10.6), (10.6, 10.6)):
        els.append(box([x, y + 1, z], [x + 0.8, y + 8, z + 0.8], sides(POST)))
    els += [box([4.5, y + 8, 4.5], [11.5, y + 9, 11.5], dict(sides(PLATE_SIDE), up={"uv": PLATE_TOP, "texture": "#t"}, down={"uv": PLATE_TOP, "texture": "#t"})),
            box([5.5, y + 9, 5.5], [10.5, y + 10.25, 10.5], dict(sides(CAP_SIDE), up={"uv": CAP_TOP, "texture": "#t"})),
            box([6.5, y + 10.25, 6.5], [9.5, y + 11.25, 9.5], dict(sides(CHIM_SIDE), up={"uv": CHIM_TOP, "texture": "#t"}))]
    return els
lantern = {"textures": {"t": "minecraft:block/vibe/lantern", "particle": "minecraft:block/vibe/lantern"},
           "elements": lantern_parts(0) + [plane_x([6, 11, 8], [10, 15, 8], BAIL, {"origin": [8, 8, 8], "axis": "y", "angle": 45})]}
hanging = {"textures": {"t": "minecraft:block/vibe/lantern", "particle": "minecraft:block/vibe/lantern"},
           "elements": lantern_parts(1) + [
               plane_x([6, 12, 8], [10, 16, 8], BAIL, {"origin": [8, 8, 8], "axis": "y", "angle": 45}),
               plane_x([6.5, 12.25, 8], [9.5, 16, 8], [7, 1.75, 10, 5.5], {"origin": [8, 8, 8], "axis": "y", "angle": -45})]}
for name, m in (('torch', torch), ('wall_torch', wall), ('lantern', lantern), ('lantern_hanging', hanging)):
    json.dump(m, open(os.path.join(OUT, 'block', name + '.json'), 'w'), indent=1)
# item icons are rendered from these models (see preview); point the item models at them
json.dump({"parent": "minecraft:item/generated", "textures": {"layer0": "minecraft:item/vibe/torch"}}, open(os.path.join(OUT, 'item', 'torch.json'), 'w'), indent=1)
json.dump({"parent": "minecraft:item/generated", "textures": {"layer0": "minecraft:item/vibe/lantern"}}, open(os.path.join(OUT, 'item', 'lantern.json'), 'w'), indent=1)
print('models written')
