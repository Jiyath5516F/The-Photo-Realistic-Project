"""Photoreal plants from real photographed sprites (Poly Haven CC0 atlases with alpha): short grass, tall grass,
carrot crop stages 0-3, carrot item, wildflowers (+stem). labPBR with subsurface scattering. Resolution from VN.
Usage: python3 plants.py OUT [names...]"""
import os, sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scanlib import N, save, finish
OUT = sys.argv[1]; ONLY = set(sys.argv[2:])
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dl', 'plants')
want = lambda n: not ONLY or n in ONLY

def atlas(name, diff='Diffuse'):
    rgba = np.asarray(Image.open(f'{P}/{name}__{diff}.png').convert('RGBA'), np.float32) / 255
    try: a = np.asarray(Image.open(f'{P}/{name}__Alpha.png'), np.float32); a = a / (65535.0 if a.max() > 255 else 255.0)
    except FileNotFoundError: a = rgba[..., 3]
    return rgba[..., :3], a
def sprites(rgb, a, minh=0, region=(0, 0, 1, 1), keep=None):
    H, W = a.shape; lab, n = ndi.label(a > 0.5); out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        if sl is None: continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if (y1 - y0) < minh or (x1 - x0) < 6: continue
        cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
        if not (region[0] <= cx <= region[2] and region[1] <= cy <= region[3]): continue
        m = (lab[sl] == i + 1).astype(np.float32) * a[sl]; c = rgb[sl]
        if keep is not None and not keep(c[m > 0.5].mean(0) if (m > 0.5).any() else np.zeros(3), m): continue
        out.append((c.copy(), m))
    return out

class Comp:
    def __init__(s, w, h):
        s.w, s.h = w, h; s.alb = np.zeros((h, w, 3), np.float32); s.a = np.zeros((h, w), np.float32)
        s.hgt = np.full((h, w), -20.0, np.float32); s.sss = np.zeros((h, w), np.float32); s.r = np.full((h, w), 0.6, np.float32)
    def place(s, sp, x, y, height, ang=0.0, tint=(1, 1, 1), depth=0.0, sss=0.6, rough=0.55, anchor='bottom', flip=False, width_scale=1.0):
        rgb, m = sp; sh, sw = m.shape; k = height / sh
        nw, nh = max(1, int(sw * k * width_scale)), max(1, int(sh * k))
        img = Image.fromarray(np.dstack([(np.clip(rgb, 0, 1) * 255).astype(np.uint8), (m * 255).astype(np.uint8)]), 'RGBA').resize((nw, nh), Image.LANCZOS)
        if flip: img = img.transpose(Image.FLIP_LEFT_RIGHT)
        px, py = nw / 2, (nh if anchor == 'bottom' else nh / 2)             # pivot in sprite coords
        r = img.rotate(ang, Image.BICUBIC, expand=True)
        th = np.deg2rad(ang); cx, cy = nw / 2, nh / 2; dx, dy = px - cx, py - cy
        rx = dx * np.cos(th) + dy * np.sin(th); ry = -dx * np.sin(th) + dy * np.cos(th)     # PIL rotates counter-clockwise
        ox = int(round(x - (r.width / 2 + rx))); oy = int(round(y - (r.height / 2 + ry)))
        A = np.asarray(r, np.float32) / 255; ma = A[..., 3]
        xs0, ys0 = max(ox, 0), max(oy, 0); xs1, ys1 = min(ox + r.width, s.w), min(oy + r.height, s.h)
        if xs1 <= xs0 or ys1 <= ys0: return
        sub = (slice(ys0, ys1), slice(xs0, xs1)); ss = (slice(ys0 - oy, ys1 - oy), slice(xs0 - ox, xs1 - ox))
        mm = ma[ss]; col = A[ss][..., :3] * np.asarray(tint, np.float32)
        dt = ndi.distance_transform_edt(mm > 0.5); dome = np.sqrt(np.clip(dt / max(dt.max(), 1.0), 0, 1))
        s.alb[sub] = s.alb[sub] * (1 - mm[..., None]) + col * mm[..., None]
        s.hgt[sub] = np.where(mm > 0.5, depth + 1.5 * dome, s.hgt[sub])
        s.sss[sub] = np.where(mm > 0.5, sss, s.sss[sub]); s.r[sub] = np.where(mm > 0.5, rough, s.r[sub])
        s.a[sub] = np.maximum(s.a[sub], mm)
    def out(s, name, base_ao=0.45, ao_band=None):
        yf = (np.arange(s.h)[:, None] / s.h) * np.ones((1, s.w))
        ao = 1 - base_ao * np.clip((yf - (ao_band or 0.55)) / (1 - (ao_band or 0.55)), 0, 1) ** 1.5   # self-shadowing towards the base
        under = np.clip((s.hgt.max() - s.hgt) / 25.0, 0, 1)                                              # deeper layers sit in shade
        alb = s.alb * (ao * (1 - 0.35 * under))[..., None]
        m = finish(np.clip(alb, 0, 1), s.hgt * 0.25, s.r, np.ones_like(s.a), f0=10, por=0, sss=s.sss, alpha=s.a)
        save(m, OUT, name)

rng = np.random.default_rng(2026)
def recolor(sp, target, keep_detail=1.0):
    rgb, m = sp; sel = m > 0.5; mean = rgb[sel].mean(0) if sel.any() else np.ones(3)
    lum = rgb.mean(-1, keepdims=True) / max(float(mean.mean()), 1e-3)
    return (np.clip(np.asarray(target) * (1 + keep_detail * (lum - 1)), 0, 1), m)

# ------------------------------------------------------------------ sources
g2, a2 = atlas('grass_medium_02'); g2d, _ = atlas('grass_medium_02', 'dry_diff')
BLADES = sprites(g2, a2, minh=150); DRY = sprites(g2d, a2, minh=150)
g1, a1 = atlas('grass_medium_01')
gb, ab = atlas('grass_bermuda_01')
HEADS = sprites(gb, ab, minh=150, keep=lambda c, m: m.shape[0] > 5 * m.shape[1])   # real seed stalks
fr, fa = atlas('fern_02'); FRONDS = sprites(fr, fa, minh=600)
FLOW = []
for nm, cond in (('celandine_01', lambda c, m: c[0] > 0.5 and c[1] > 0.4 and c[2] < 0.3 and 40 < m.shape[0] < 400),
                 ('flower_empodium', lambda c, m: c[0] > 0.55 and c[2] < 0.55 and 60 < m.shape[0] < 500),
                 ('periwinkle_plant', lambda c, m: c[0] > c[1] + 0.15 and c[2] > c[1] and 60 < m.shape[0] < 500),
                 ('leipoldtia_schultzei', lambda c, m: c[0] > c[1] + 0.15 and c[2] > c[1] and m.shape[0] < 700 and abs(m.shape[0] - m.shape[1]) < 0.4 * m.shape[0])):
    r_, a_ = atlas(nm); FLOW += [(nm, s_) for s_ in sprites(r_, a_, minh=40, keep=cond)]
pw, pa = atlas('periwinkle_plant')
LEAVES = sprites(pw, pa, minh=80, keep=lambda c, m: c[1] > c[0] and c[1] > c[2] and m.shape[0] < 600)
print('sprites: blades', len(BLADES), 'dry', len(DRY), 'heads', len(HEADS), 'fronds', len(FRONDS), 'flowers', len(FLOW),
      {k: sum(1 for n, _ in FLOW if n == k) for k in set(n for n, _ in FLOW)}, 'leaves', len(LEAVES), flush=True)

def grass_field(C, count, hmin, hmax, ybase, dry_frac=0.18, spread=1.0):
    for z in np.sort(rng.random(count)):
        sp = DRY[int(rng.integers(len(DRY)))] if rng.random() < dry_frac else recolor(BLADES[int(rng.integers(len(BLADES)))], np.array([0.30, 0.46, 0.14]) * rng.uniform(0.75, 1.2), 0.8)
        x = rng.uniform(0.06, 0.94) * C.w; hgt = rng.uniform(hmin, hmax) * N
        ang = rng.normal(0, 9) * spread + (x / C.w - 0.5) * -14 * spread
        tint = np.array([1, 1, 1]) * rng.uniform(0.8, 1.15)
        C.place(sp, x, ybase + rng.uniform(-0.01, 0.01) * N, hgt, ang, tint, depth=-12 + 14 * z, sss=0.7, rough=0.5, flip=rng.random() < 0.5,
                width_scale=rng.uniform(0.75, 1.15))

# ------------------------------------------------------------------ short grass (+ old name 'grass')
if want('short_grass'):
    C = Comp(N, N); grass_field(C, 85, 0.35, 0.88, N * 0.995, dry_frac=0.07); C.out('short_grass')
    base = os.path.join(OUT, str(N), 'assets/minecraft/textures/block/')
    for sfx in ('', '_n', '_s'): Image.open(base + 'short_grass' + sfx + '.png').save(base + 'grass' + sfx + '.png')
# ------------------------------------------------------------------ tall grass: one 2-block plant, split into bottom/top
if want('tall_grass'):
    C = Comp(N, 2 * N); grass_field(C, 140, 0.9, 1.8, 2 * N * 0.997, dry_frac=0.12, spread=0.8)
    for z in np.sort(rng.random(7)):
        break                                                        # no seed heads: scaled-up atlas stalks read as wheat
        x = rng.uniform(0.15, 0.85) * N; top = rng.uniform(0.02, 0.2) * N
        C.place(HEADS[int(rng.integers(len(HEADS)))], x, 2 * N * 0.997, 2 * N * 0.997 - top, rng.normal(0, 6), (1, 1, 1), depth=-4 + 8 * z, sss=0.5, rough=0.6)
    full = C
    for name, sl in (('tall_grass_top', slice(0, N)), ('tall_grass_bottom', slice(N, 2 * N))):
        T = Comp(N, N); T.alb, T.a, T.hgt, T.sss, T.r = full.alb[sl].copy(), full.a[sl].copy(), full.hgt[sl].copy(), full.sss[sl].copy(), full.r[sl].copy()
        T.out(name, base_ao=0.45 if 'bottom' in name else 0.0)
# ------------------------------------------------------------------ carrots
CARROT = np.array([0.90, 0.42, 0.08]); LEAFG = np.array([0.30, 0.52, 0.13])
def carrot_shoulder(C, x, y, w):
    yy, xx = np.mgrid[0:C.h, 0:C.w].astype(np.float32)
    d = ((xx - x) / (w / 2)) ** 2 + ((yy - y) / (w * 0.42)) ** 2; m = np.clip((1 - d) * 6, 0, 1) * (yy <= y + w * 0.05)
    shade = 0.62 + 0.38 * np.sqrt(np.clip(1 - d, 0, 1)); ring = 1 - 0.12 * (np.sin((yy - y) / (w * 0.06)) > 0.6)
    col = CARROT * (shade * ring)[..., None]; col = col * (1 - 0.35 * (yy < y - w * 0.28)[..., None]) + np.array([0.25, 0.35, 0.08]) * 0.35 * (yy < y - w * 0.28)[..., None]
    C.alb = C.alb * (1 - m[..., None]) + col * m[..., None]; C.a = np.maximum(C.a, m)
    C.hgt = np.where(m > 0.5, 2 + 3 * np.sqrt(np.clip(1 - d, 0, 1)), C.hgt); C.sss = np.where(m > 0.5, 0.25, C.sss); C.r = np.where(m > 0.5, 0.45, C.r)
for st, (hfrac, nfr) in enumerate(((0.22, 7), (0.42, 11), (0.62, 15), (0.86, 18))):
    name = f'carrots_stage{st}'
    if not want(name): continue
    C = Comp(N, N); plants_x = (0.27, 0.73) if st < 2 else (0.2, 0.5, 0.8)
    if st == 3:
        for px in plants_x: carrot_shoulder(C, px * N, N * 0.985, 0.14 * N)
    for z in np.sort(rng.random(nfr * len(plants_x))):
        px = plants_x[int(rng.integers(len(plants_x)))] * N + rng.normal(0, 0.01) * N
        sp = recolor(FRONDS[int(rng.integers(len(FRONDS)))], LEAFG * rng.uniform(0.85, 1.15))
        ang = rng.uniform(-48, 48); hgt = rng.uniform(0.55, 1.0) * hfrac * N
        C.place(sp, px, N * (0.955 if st == 3 else 0.995), hgt, ang, depth=-10 + 12 * z, sss=0.6, rough=0.5, width_scale=rng.uniform(0.32, 0.5), flip=rng.random() < 0.5)
    C.out(name)
# ------------------------------------------------------------------ carrot item (shaded, with real normals for PBR)
if want('carrot'):
    C = Comp(N, N); yy, xx = (np.mgrid[0:N, 0:N].astype(np.float32) + 0.5) / N
    p0, p1 = np.array([0.16, 0.86]), np.array([0.70, 0.30]); axis = p1 - p0; L = np.linalg.norm(axis); ax = axis / L; nrm = np.array([-ax[1], ax[0]])
    rel = np.stack([xx - p0[0], yy - p0[1]], -1); t = (rel @ ax) / L; v = rel @ nrm
    R = 0.125 * np.clip(t, 0, 1) ** 0.55 * (1 - 0.15 * np.clip((t - 0.9) / 0.1, 0, 1))
    wob = 0.0015 * np.sin(t * 17 + 0.5)
    inside = (np.abs(v + wob) < R) & (t > 0) & (t < 1.0)
    q = np.clip((v + wob) / np.maximum(R, 1e-4), -1, 1); nz = np.sqrt(np.clip(1 - q ** 2, 0, 1))
    tw = t + 0.012 * np.sin(t * 23) + 0.006 * np.sin(t * 71 + 1.3)
    ridge = 0.5 + 0.5 * np.sin(tw * 2 * np.pi * 26 + 0.4 * np.sin(v * 25))
    rings = np.clip((ridge - 0.93) * 14, 0, 1) * (0.4 + 0.6 * (np.sin(tw * 9.7) > -0.2))
    light = 0.55 + 0.45 * np.clip(0.6 * nz - 0.55 * q + 0.2, 0, 1)
    col = CARROT * (1 + 0.06 * np.sin(v * 140))[..., None] * (1 - 0.28 * rings)[..., None] * light[..., None] * (1 - 0.25 * np.clip((0.12 - t) / 0.12, 0, 1))[..., None]
    hair = (np.abs(np.sin(t * 160 + v * 30)) > 0.995) & inside & (np.abs(q) > 0.75)
    col = np.where(hair[..., None], col * 1.15, col)
    C.alb = np.where(inside[..., None], col, 0); C.a = inside.astype(np.float32); C.hgt = np.where(inside, 10 * nz * R / 0.125 - 1.5 * rings, -20)
    C.sss = np.where(inside, 0.25, 0); C.r = np.where(inside, 0.42, 0.6)
    for k in range(4):                                                         # leaf stalks and fronds at the crown
        sp = recolor(FRONDS[int(rng.integers(len(FRONDS)))], LEAFG * rng.uniform(0.9, 1.1))
        C.place(sp, p1[0] * N, p1[1] * N + 0.02 * N, rng.uniform(0.22, 0.3) * N, -45 + rng.normal(0, 18), depth=4, sss=0.6, rough=0.5, width_scale=0.6)
    m = finish(np.clip(C.alb, 0, 1), C.hgt * 0.3, C.r, np.ones_like(C.a), f0=10, por=0, sss=C.sss, alpha=C.a)
    p = os.path.join(OUT, str(N), 'assets/minecraft/textures/item'); os.makedirs(p, exist_ok=True)
    save(m, OUT, '../item/carrot')
# ------------------------------------------------------------------ wildflowers (flowerbed) + stems
if want('wildflowers'):
    C = Comp(N, N)
    for z in np.sort(rng.random(30)):                                         # leaves underneath
        if not LEAVES: break
        C.place(recolor(LEAVES[int(rng.integers(len(LEAVES)))], np.array([0.22, 0.38, 0.12]) * rng.uniform(0.8, 1.2)), rng.uniform(0.05, 0.95) * N, rng.uniform(0.05, 0.95) * N,
                rng.uniform(0.06, 0.1) * N, rng.uniform(0, 360), depth=-8 + 6 * z, sss=0.6, rough=0.5, anchor='center')
    kinds = {}
    for n, s_ in FLOW: kinds.setdefault(n, []).append(s_)
    names = list(kinds)
    for z in np.sort(rng.random(55)):
        n = names[int(rng.integers(len(names)))]; sp = kinds[n][int(rng.integers(len(kinds[n])))]
        size = rng.uniform(0.055, 0.09) * N * (1.25 if n == 'leipoldtia_schultzei' else 1.0)
        C.place(sp, rng.uniform(0.07, 0.93) * N, rng.uniform(0.07, 0.93) * N, size, rng.uniform(0, 360), depth=2 + 6 * z, sss=0.55, rough=0.45, anchor='center')
    C.out('wildflowers', base_ao=0.0)
    S = Comp(N, N)                                                            # stems: light, slightly desaturated (the game tints them with the grass colour)
    for z in np.sort(rng.random(60)):
        sp = BLADES[int(rng.integers(len(BLADES)))]; rgb, m = sp
        lum = rgb.mean(-1, keepdims=True); stem = (np.clip(lum * np.array([0.95, 1.05, 0.85]) * 1.6, 0, 1), m)
        S.place(stem, rng.uniform(0.04, 0.96) * N, N, rng.uniform(0.5, 1.0) * N, rng.normal(0, 6), depth=-6 + 8 * z, sss=0.6, rough=0.5, width_scale=0.5)
    S.out('wildflowers_stem', base_ao=0.2)
