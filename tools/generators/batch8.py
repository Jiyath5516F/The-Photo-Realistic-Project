"""Batch 8: 100 textures. Coral blocks (live and dead), froglights, nether gold and quartz ores, bedrock, soul soil, tuff and
sulfur bricks, reinforced deepslate, cactus, frosted ice, tinted glass, heavy core, spawner; target, note block, jukebox, barrel,
bee nest, beehive, composter; smithing, fletching and cartography tables, loom; smoker, blast furnace, dispenser, dropper,
observer, piston, cauldron. labPBR, seamless where the block tiles. Resolution from VN.
Bases for the machines and workstations are this pack's own 4K textures (sources/repo4k), so they match the blocks around them.
Usage: python3 batch8.py OUT group [names...]   groups: reef rock wood work mech"""
import os, sys, json, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scanlib import *
import common
import batch2 as b2
import batch3 as b3
import batch5 as b5
import batch7 as b7
OUT, GROUP = sys.argv[1], sys.argv[2]; ONLY = set(sys.argv[3:])
want = lambda n: not ONLY or n in ONLY
yy, xx = (np.mgrid[0:N, 0:N].astype(np.float32) + 0.5)
X, Y = xx * MMP, yy * MMP                                                   # mm from the top-left corner
pf, recolor, ridge = b2.pf, b2.recolor, b7.ridge
VC = json.load(open(os.path.join(common.DL, 'vcol.json')))
VAN = os.path.join(common.HERE, '..', 'van', 'assets', 'minecraft', 'textures', 'block')
P = 62.5                                                                    # one vanilla pixel, mm
IRON = (0.24, 0.24, 0.25); DARK_IRON = (0.13, 0.13, 0.14); BRASS = (0.80, 0.64, 0.36)

def vc(n, k=1.0): return np.clip(np.asarray(VC[n], np.float32) * k, 0, 1)
def vmask(n):
    """Cut-out shape of a vanilla texture (the model needs the same holes), scaled up without smoothing."""
    a = np.asarray(Image.open(os.path.join(VAN, n + '.png')).convert('RGBA'))[..., 3]; a = a[:a.shape[1]]
    return np.asarray(Image.fromarray(a).resize((N, N), Image.NEAREST)) > 127

# ------------------------------------------------------------------ material layers
def mat(alb, h=0.0, r=0.8, ao=1.0, f0=10.0, por=0.0, sss=0.0, emis=0.0):
    F = lambda v: np.broadcast_to(np.asarray(v, np.float32), (N, N)).astype(np.float32).copy()
    return dict(alb=np.broadcast_to(np.asarray(alb, np.float32), (N, N, 3)).astype(np.float32).copy(), h=F(h), r=F(r), ao=F(ao),
                f0=F(f0), por=F(por), sss=F(sss), emis=F(emis))
def dec(name, por=0.0):
    D = b5.decode(name); return mat(D['alb'], D['h'], D['r'], D['ao'], np.where(D['f0'] >= 230, D['f0'], 10.0), por)
def over(A, B, m, dh=0.0):
    """B laid over A with coverage m (0..1); B's surface raised by dh mm."""
    m = np.clip(np.asarray(m, np.float32), 0, 1); C = {}
    for k in A:
        b = B[k] + dh if k == 'h' else B[k]
        if k == 'f0': C[k] = np.where(m > 0.5, b, A[k])
        elif k == 'alb': C[k] = A[k] * (1 - m[..., None]) + b * m[..., None]
        else: C[k] = A[k] * (1 - m) + b * m
    return C
def shade(D, k):
    D['alb'] = D['alb'] * np.asarray(k, np.float32)[..., None] if np.ndim(k) == 2 else D['alb'] * k; return D
def emit(D, name, alpha=None, translucent=None):
    em = D['emis'] if D['emis'].max() > 0.02 else None
    m = finish(np.clip(D['alb'], 0, 1), D['h'], np.clip(D['r'], 0.02, 1), D['ao'], f0=D['f0'], por=D['por'], sss=D['sss'], alpha=alpha, emis=em)
    save(m, OUT, name)
    if translucent is not None: b5.save_translucent(name, translucent)
def rot(D, k=1): return {a: np.ascontiguousarray(np.rot90(v, k)) for a, v in D.items()}
def roll(D, dx, dy=0): return {a: np.roll(v, (int(dy / MMP), int(dx / MMP)), (0, 1)) for a, v in D.items()}
def squeeze_x(D):
    """Halve the width and repeat twice (still seamless): narrower boards or staves."""
    return {a: np.ascontiguousarray(np.concatenate([v[:, ::2], v[:, ::2]], 1)) for a, v in D.items()}

# ------------------------------------------------------------------ shapes (signed distances in mm, > 0 inside)
def box(x0, y0, x1, y1): return np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y))
def rbox(x0, y0, x1, y1, rad):
    qx = np.abs(X - (x0 + x1) / 2) - ((x1 - x0) / 2 - rad); qy = np.abs(Y - (y0 + y1) / 2) - ((y1 - y0) / 2 - rad)
    return -(np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rad)
def circ(cx, cy, r): return r - np.hypot(X - cx, Y - cy)
def seg(x0, y0, x1, y1, w):
    dx, dy = x1 - x0, y1 - y0; t = np.clip(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
    return w / 2 - np.hypot(X - x0 - t * dx, Y - y0 - t * dy)
def edge(): return np.minimum(np.minimum(X, 1000 - X), np.minimum(Y, 1000 - Y))
def cov(d, aa=0.5): return sst(-aa, aa, d)
def bev(d, w): return np.sqrt(np.clip(1 - (1 - np.clip(d / w, 0, 1)) ** 2, 0, 1))
def poly(pts):
    im = Image.new('L', (N, N), 0); ImageDraw.Draw(im).polygon([(x / MMP, y / MMP) for x, y in pts], fill=255)
    return np.asarray(im, np.float32) / 255
def sdf(mask):
    m = np.asarray(mask) > 0.5; return ((ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)) * MMP).astype(np.float32)
def wrapd(cx, cy):
    """Toroidal offsets from a point, so features may cross the tile edge and stay seamless."""
    return (X - cx + 500) % 1000 - 500, (Y - cy + 500) % 1000 - 500

# ------------------------------------------------------------------ shared materials
_C = {}
def plate():
    if 'mp' not in _C: _C['mp'] = tile(load('metal_plate_02'), 0, 0, 4096)
    return _C['mp']
def metal(seed, col, rough=0.5, f0=230, pit=0.3, rust=0.0):
    T = np.roll(plate(), ((seed * 977) % N, (seed * 613) % N), (0, 1))
    a = recolor(T[..., :3], col); l = a.mean(-1, keepdims=True); a = l + (a - l) * 0.4
    pits = sst(1.7, 2.5, pf(seed, 1.0)) * pit
    D = mat(a * (1 - 0.35 * pits[..., None]), 0.35 * height_mm(T[..., 4], 1.0, 80) - 0.35 * pits,
            np.clip(rough + 0.12 * (T[..., 3] - T[..., 3].mean()) + 0.25 * pits, 0.08, 1), T[..., 5] * 0.4 + 0.6, f0, 0)
    if rust:
        m = sst(1.1, 2.0, pf(seed + 1, 25) + 0.6 * pf(seed + 2, 4)) * rust
        D = over(D, mat(np.array([0.33, 0.17, 0.08]) * (0.8 + 0.3 * sst(-1, 1, pf(seed + 3, 2)))[..., None], D['h'] + 0.2, 0.85, D['ao'], 10, 25), m)
    return D
def wood(name, vert=False, tint=None, k=1.0, dx=0.0, por=12.0):
    D = dec(name + '_planks', por)
    if vert: D = rot(D)
    if dx: D = roll(D, dx)
    if tint is not None: D['alb'] = recolor(D['alb'], tint)
    if k != 1.0: D['alb'] = b7.contrast(D['alb'], k)
    return D
def rivets(D, pts, r=14.0, col=IRON, rough=0.4, h=3.0, f0=230):
    for cx, cy in pts:
        dx, dy = wrapd(cx, cy); d = r - np.hypot(dx, dy)
        dome = bev(d, r) * cov(d); D = over(D, mat(np.asarray(col) * (0.9 + 0.2 * bev(d, r))[..., None], D['h'] + h * dome, rough, 1, f0), cov(d))
    return D
def boards(n, seed, tint, vertical=False, por=12.0):
    """n continuous boards (no butt joints), each cut from its own place in a seamless oak veneer scan: barrel staves, lids."""
    if 'ven' not in _C: _C['ven'] = tile(load('oak_veneer_01'), 0, 0, 4096)
    V = _C['ven']; rng = np.random.default_rng(seed); w = 1000 / n
    sid = np.minimum((X // w).astype(np.int32), n - 1); ox = rng.integers(0, N, n); oy = rng.integers(0, N, n); tone = rng.uniform(0.86, 1.1, n)
    iy, ix = (yy - 0.5).astype(np.int32), (xx - 0.5).astype(np.int32); T = V[(iy + oy[sid]) % N, (ix + ox[sid]) % N]
    a = recolor(T[..., :3], tint) * tone[sid][..., None]; lx = X - sid * w; dd = np.minimum(lx, w - lx)
    D = mat(a * (1 - 0.45 * sst(2.5, 0, dd))[..., None], height_mm(T[..., 4], 1.2, 40) - 3.0 * (1 - bev(dd, 4.0)),
            np.clip(T[..., 3] * 0.8 + 0.15, 0, 1), T[..., 5], 10, por)
    return D if vertical else rot(D, -1)
def framed(panel, Dh, Dv, w, depth=3.0, seam_mm=3.0):
    """A face of boards: mitred frame of width w (horizontal boards top and bottom, vertical at the sides) round `panel`."""
    e = edge(); horiz = np.minimum(Y, 1000 - Y) <= np.minimum(X, 1000 - X)
    F = over(Dv, Dh, horiz.astype(np.float32)); out = over(F, panel, sst(w - 0.5, w + 0.5, e), -depth)
    mit = (np.abs(np.minimum(Y, 1000 - Y) - np.minimum(X, 1000 - X)) < seam_mm * 0.6) & (e < w)
    seam = np.maximum(sst(seam_mm, 0, np.abs(e - w)), mit.astype(np.float32) * 0.8)
    out['h'] = out['h'] - 2.5 * seam - 3.0 * (1 - bev(e, 5.0)); out['alb'] = out['alb'] * (1 - 0.45 * seam)[..., None]
    return out
def shadow(D, mask_raised, dx=6.0, dy=10.0, soft=8.0, k=0.45):
    """Soft contact shadow cast down-right by a raised part onto what is under it."""
    s = ndi.gaussian_filter(np.roll(mask_raised.astype(np.float32), (int(dy / MMP), int(dx / MMP)), (0, 1)), soft / MMP, mode='wrap')
    D['alb'] = D['alb'] * (1 - k * np.clip(s - mask_raised, 0, 1))[..., None]; return D

# ================================================================== REEF: coral blocks, froglights
CORALS = ['tube', 'brain', 'bubble', 'fire', 'horn']
def coral_detail():
    if 'cd' not in _C:
        T = tile(load('coral_ground_02'), 0, 0, 4096); l = T[..., :3].mean(-1); _C['cd'] = (l / l.mean(), height_mm(T[..., 4], 2.5, 40))
    return _C['cd']
def coral_struct(kind, seed):
    """Height (mm), cavity (0..1, deep and dark) and tips (0..1, exposed and pale) of each coral's growth form."""
    if kind == 'tube':                                           # packed tubes, each an open mouth
        d1, d2, cid, n, rng = b5.voronoi(seed, 22); e = b5.edge_mm(d1, d2); rad = rng.uniform(4.5, 7.5, n)[cid]
        mouth = sst(rad, rad * 0.55, d1); bowl = sst(rad, rad * 0.2, d1)
        h = 3.5 * bev(e, 4.0) - 9.0 * bowl - 2.0 * sst(2.0, 0, e); return h, np.maximum(mouth * 0.9, 0.4 * sst(1.5, 0, e)), sst(0.6, 1.0, bev(e, 4.0)) * (1 - mouth)
    if kind == 'brain':                                          # meandering ridges and valleys
        v = np.sin(pf(seed, 70) * 13.0 + 0.8 * pf(seed + 1, 18)); ridge_ = sst(0.1, 0.9, v); groove = sst(-0.2, -0.9, v)
        sept = sst(0.8, 1.6, pf(seed + 2, 1.2, 1.0, 1.0)) * groove
        return 5.0 * v + 0.8 * sept, groove * 0.8, ridge_
    if kind == 'bubble':                                         # clustered translucent vesicles
        d1, d2, cid, n, rng = b5.voronoi(seed, 24); e = b5.edge_mm(d1, d2); R = rng.uniform(12.0, 17.0, n)[cid]
        dome = np.sqrt(np.clip(1 - (d1 / R) ** 2, 0, 1)) * sst(0, 2.0, e)
        return 7.0 * dome * R / 10, 1 - sst(0, 0.3, dome), sst(0.75, 1.0, dome)
    if kind == 'fire':                                           # upright blades and branches
        f = pf(seed, 16, 0.5, 1.8) + 0.45 * pf(seed + 1, 5, 0.7, 1.4); blade = sst(-0.2, 1.0, f)
        pol = sst(2.0, 2.6, pf(seed + 2, 1.0)); return 4.5 * f - 0.8 * pol, sst(-0.3, -1.2, f) + 0.5 * pol, blade
    f = pf(seed, 14) + 0.55 * pf(seed + 1, 4.5) + 0.25 * pf(seed + 3, 1.5)     # horn: knobbly crust of short stubby branches
    pore = sst(1.9, 2.5, pf(seed + 2, 1.1)); lump = sst(-0.6, 1.4, f)
    return 5.0 * lump - 1.0 * pore, np.clip(sst(-0.2, -1.3, f) + 0.5 * pore, 0, 1), sst(0.9, 1.6, f)
def coral(kind, dead):
    nm = ('dead_' if dead else '') + kind + '_coral_block'; seed = 1100 + 10 * CORALS.index(kind) + (5 if dead else 0)
    l, hd = coral_detail(); h, cav, tip = coral_struct(kind, 1100 + 10 * CORALS.index(kind))
    col = vc(nm)
    if not dead: col = desat(col[None, None], 0.78)[0, 0] * 0.92
    tex = np.clip(l, 0.6, 1.5) ** 0.5
    if dead:
        alb = col * (0.62 + 0.45 * (1 - cav))[..., None] * tex[..., None]
        stain = sst(0.6, 1.8, pf(seed, 60) + 0.5 * pf(seed + 1, 8))               # algae film and silt in the hollows
        alb = alb * (1 - 0.35 * stain[..., None]) + np.array([0.36, 0.34, 0.26]) * 0.35 * stain[..., None]
        D = mat(alb, h * 0.8 + 0.8 * hd, np.clip(0.88 + 0.08 * cav, 0, 1), 1 - 0.45 * cav, 10, 55)
    else:
        alb = col * (0.42 + 0.58 * (1 - cav))[..., None] * tex[..., None]
        alb = alb + (1 - col) * (0.18 * tip)[..., None]                                  # paler growing tips
        D = mat(alb, h + 0.6 * hd, np.clip(0.42 + 0.25 * cav - 0.12 * tip, 0.15, 1), 1 - 0.5 * cav, 10, 0, 0.45)
    emit(D, nm)
def froglight(kind, top):
    nm = f'{kind}_froglight_{"top" if top else "side"}'; seed = 1200 + 10 * ['ochre', 'verdant', 'pearlescent'].index(kind) + top
    col = vc(nm) * 0.9; deep = np.clip(vc(nm) ** 3.2 * 1.05, 0, 1); e = edge()
    rim = sst(110, 8, e); d1, d2, cid, n, rng = b5.voronoi(seed + 5, 45); tissue = sst(1.6, 0, b5.edge_mm(d1, d2)) * 0.35
    if top:
        ang = np.arctan2(Y - 500, X - 500); rr = np.hypot(X - 500, Y - 500)
        vein = sst(0.86, 1.0, np.cos(ang * 9 + 0.6 * pf(seed, 60))) * sst(60, 220, rr) * 0.6
        glow = 0.75 + 0.25 * sst(480, 80, rr) + 0.1 * pf(seed + 1, 70)
    else:
        vein = ridge(seed, 55, 0.25, 3.0, 0.05) * 0.7
        glow = 0.72 + 0.18 * sst(-1, 1.5, pf(seed + 1, 110, 1.0, 0.5)) + 0.1 * sst(450, 120, np.abs(Y - 500))
    k = np.clip(rim * 0.8 + vein * 0.45 + tissue, 0, 1); alb = col * (1 - k)[..., None] + deep * k[..., None]
    spk = sst(2.3, 2.8, pf(seed + 2, 1.4)); alb = alb * (1 - 0.5 * spk[..., None]) + np.minimum(col * 1.08, 1) * 0.5 * spk[..., None]
    h = 1.2 * pf(seed + 3, 45) + 0.4 * pf(seed + 4, 6) - 1.2 * vein - 0.8 * tissue - 7.0 * (1 - bev(e, 45))
    emis = np.clip(glow * (1 - 0.5 * rim) * 0.72, 0, 1)
    emit(mat(alb, h, 0.22 + 0.15 * rim, 1, 10, 0, 1.0, emis), nm)
def reef():
    for dead in (False, True):
        for kd in CORALS:
            if want(('dead_' if dead else '') + kd + '_coral_block'): coral(kd, dead)
    for kd in ('ochre', 'verdant', 'pearlescent'):
        for top in (False, True):
            if want(f'{kd}_froglight_{"top" if top else "side"}'): froglight(kd, top)

# ================================================================== ROCK: ores, bedrock, soil, bricks, glass and ice, cage, cactus
def nether_gold():
    R = b7.netherrack(); D = mat(R['alb'], R['h'], R['r'], R['ao'], 10, 30)
    d1, d2, cid, n, rng = b5.voronoi(1300, 9); e = b5.edge_mm(d1, d2)
    cl = sst(0.9, 1.7, pf(1301, 70) + 0.35 * pf(1302, 15))                                  # nuggets gather in a few pockets
    g = ((rng.random(n)[cid] < 0.75 * cl) & (e > 0.7)).astype(np.float32)
    g = ndi.gaussian_filter(g, 0.6 / MMP, mode='wrap')
    gm = sst(0.35, 0.6, g); dome = bev(sdf(gm), 2.2)
    au = np.array([1.0, 0.76, 0.30]) * rng.uniform(0.8, 1.05, n)[cid][..., None] * (0.85 + 0.15 * dome)[..., None]
    halo = ndi.gaussian_filter(gm, 6 / MMP, mode='wrap') * (1 - gm)
    D['alb'] = D['alb'] * (1 - 0.3 * halo[..., None])
    emit(over(D, mat(au, D['h'] + 1.6 * dome, 0.28 + 0.1 * (1 - dome), 1, 255), gm), 'nether_gold_ore')
def nether_quartz():
    R = b7.netherrack(); D = mat(R['alb'], R['h'], R['r'], R['ao'], 10, 30); rng = np.random.default_rng(1310)
    q = np.full((N, N), -10.0, np.float32)
    for i in range(22):
        cx, cy = rng.uniform(0, 1000, 2); a = rng.uniform(0, np.pi); L = rng.uniform(60, 170); W = rng.uniform(16, 32)
        dx, dy = wrapd(cx, cy); u = dx * np.cos(a) + dy * np.sin(a); v = -dx * np.sin(a) + dy * np.cos(a)
        q = np.maximum(q, 1 - (u / (L / 2)) ** 2 - (v / (W / 2)) ** 2)
    jag = 0.18 * pf(1311, 4); qm = sst(0.0, 0.08, q + jag)
    d1, d2, cid, n, rng2 = b5.voronoi(1312, 9); facet = rng2.uniform(0.86, 1.05, n)[cid]
    col = np.array([0.90, 0.87, 0.83]) * facet[..., None]; dq = sdf(qm)
    halo = ndi.gaussian_filter(qm, 5 / MMP, mode='wrap') * (1 - qm); D['alb'] = D['alb'] * (1 - 0.25 * halo[..., None])
    emit(over(D, mat(col, D['h'] + 2.4 * bev(dq, 3.0) + 0.4 * (facet - 1) * 10, 0.16 + 0.1 * (1 - facet), 1, 12, 0, 0.5), qm), 'nether_quartz_ore')
def bedrock():
    A = b5.rock('dark_rock', (0.17, 0.17, 0.17), 14.0, 150); B = b5.rock('rock_01', (0.48, 0.48, 0.48), 9.0, 80, 2048, 900, 700)
    la = A['alb'].mean(-1); la = (la - la.mean()) / (la.std() + 1e-6)
    m = sst(0.0, 0.7, 0.7 * pf(1320, 16) + 0.45 * pf(1321, 5) + 0.35 * la)
    fis = ridge(1322, 30, 1.0, 1.0, 0.02) * (1 - m) * 0.35
    alb = A['alb'] * (1 - m[..., None]) + B['alb'] * m[..., None]; alb = alb * (1 - 0.6 * fis[..., None])
    h = A['h'] * (1 - m) + (B['h'] + 4.0) * m - 9.0 * fis
    emit(mat(alb, h, np.clip(A['r'] * (1 - m) + B['r'] * m, 0.45, 1), A['ao'] * (1 - m) + B['ao'] * m, 10, 6), 'bedrock')
def soul_soil():
    T = np.roll(tile(load('dense_sand'), 0, 0, 4096), (N // 3, N // 5), (0, 1)); a = recolor(T[..., :3], vc('soul_soil', 0.95))
    clump = sst(0.4, 1.6, pf(1330, 14) + 0.4 * pf(1331, 3)); pock = sst(1.5, 2.3, -pf(1332, 4))
    ash = sst(2.0, 2.6, pf(1333, 0.9)) * sst(-0.5, 1.0, pf(1334, 60))
    a = a * (1 - 0.25 * pock[..., None]) * (0.92 + 0.12 * clump[..., None])
    a = a * (1 - ash[..., None]) + np.array([0.48, 0.45, 0.42]) * ash[..., None]
    emit(mat(a, height_mm(T[..., 4], 5.0, 60) + 3.0 * clump - 3.0 * pock, np.clip(T[..., 3] * 0.3 + 0.7, 0, 1), T[..., 5], 10, 55), 'soul_soil')
def reinforced(face):
    CA = b5.rock('marble_rock_01', (0.70, 0.70, 0.66), 4.0, 80, 2048, 400, 400)            # pale corner blocks
    FR = dec('smooth_basalt', 6); FR['alb'] = FR['alb'] * 0.55                         # dark armour frame
    PD = dec('polished_deepslate', 6); e = edge()
    ex, ey = np.minimum(X, 1000 - X), np.minimum(Y, 1000 - Y)
    corner = ((ex < 3 * P) & (ey < 3 * P)).astype(np.float32); dc = np.minimum(3 * P - ex, 3 * P - ey)
    if face == 'side':
        core = sst(2 * P - 0.5, 2 * P + 0.5, e); D = over(FR, PD, core, -5.0)
        xs = np.maximum(seg(0, 0, 1000, 1000, 70), seg(1000, 0, 0, 1000, 70)); strut = cov(xs) * core
        D = over(D, FR, strut, 2.0 * bev(xs, 18)); D = shadow(D, strut)
    else:
        rr = np.hypot(X - 500, Y - 500); disc = cov(5 * P - rr); D = over(FR, PD, disc, -4.0)
        ring = cov(14 - np.abs(rr - 4 * P)) * disc; D['h'] -= 3.0 * ring; D['alb'] *= (1 - 0.4 * ring)[..., None]
        if face == 'top':
            hub = cov(1.4 * P - rr); D = over(D, FR, hub, 1.0 + 2.0 * bev(1.4 * P - rr, 20))
    D = over(D, mat(CA['alb'], CA['h'] + 3.0 * bev(dc, 10), CA['r'], CA['ao'], 10, 10), corner)
    D['h'] -= 2.5 * (1 - bev(e, 4)); emit(D, 'reinforced_deepslate_' + face)
def bricks(base, name, rows, per_row, mortar, seed, depth=5.0):
    b3.savem(b3.masonry((base['alb'], base['h'], base['r'], base['ao']), rows, per_row, 4.0, 3.5, mortar, seed, depth=depth), name)
def heavy_core():
    M = metal(1340, (0.32, 0.33, 0.37), 0.38, 230, 0.15); q = lambda x0, y0: box(x0, y0, x0 + 500, y0 + 500)
    D = M; D['h'] -= 3.0 * (1 - bev(np.minimum(q(0, 0), np.minimum(q(500, 0), q(0, 500))), 6))
    a = box(2 * P, 2 * P, 6 * P, 6 * P); D['h'] -= 6.0 * cov(a) * bev(a, 10)                              # face: sunk square
    b = box(10 * P, 2 * P, 14 * P, 6 * P); D = over(D, metal(1341, (0.08, 0.08, 0.09), 0.6, 230, 0.4), cov(b), -10.0)   # socket
    s = rbox(3 * P, 9 * P, 5 * P, 15 * P, 20); D = over(D, metal(1342, (0.06, 0.06, 0.07), 0.6, 230, 0.4), cov(s), -12.0)  # slot
    emit(D, 'heavy_core', alpha=vmask('heavy_core'))
def spawner():
    d = np.maximum(sst(45.5, 44.5, edge()) * 2 - 1, -1.0)                                  # frame (>0 inside)
    fr = 45 - edge()
    bars = [seg(0, y, 1000, y, 28) for y in (250, 500, 750)] + [seg(x, 0, x, 1000, 18) for x in np.arange(125, 1000, 125)]
    rod = np.max(np.stack(bars), 0); body = np.maximum(fr, rod)
    m = cov(body); h = np.where(fr > rod, 9.0 * bev(fr, 22), 6.0 * bev(rod, 12))
    D = metal(1350, (0.12, 0.14, 0.18), 0.45, 230, 0.4, 0.15); D['h'] = D['h'] + h
    D = rivets(D, [(x, y) for x in np.arange(125, 1000, 125) for y in (250, 500, 750)], 15, (0.15, 0.17, 0.21), 0.4, 8.0)
    emit(D, 'spawner', alpha=m > 0.5)
def frosted(stage):
    alb, h, white = b5.ice_body(801, (0.58, 0.74, 0.95), 220, 600, 0.6, 0.15)                 # same body as the pack's ice
    rime = np.zeros((N, N), np.float32)
    for s in range(stage + 1):                                                            # crack networks accumulate with age
        d1, d2, cid, n, rng = b5.voronoi(1360 + s, 140 - 25 * s); e = b5.edge_mm(d1, d2)
        crack = sst(1.0 + 0.3 * s, 0, e) * sst(-0.6, 0.4, pf(1365 + s, 50))
        rime = np.maximum(rime, crack); rime = np.maximum(rime, sst(9 + 5 * s, 0, e) * 0.25 * s * sst(-0.5, 0.8, pf(1370 + s, 30)))
    frost = sst(1.6, 2.4, pf(1375, 0.7)) * (0.15 + 0.25 * stage) * sst(-0.8, 0.8, pf(1376, 80))
    w = np.clip(np.maximum(white, rime) + frost, 0, 1)
    alb = alb * (1 - w[..., None]) + np.array([0.90, 0.95, 1.0]) * w[..., None]
    emit(mat(alb, h - 0.8 * rime + 0.3 * frost, 0.04 + 0.25 * w, 1, 5, 0, 0.6), f'frosted_ice_{stage}', translucent=0.60 + 0.35 * w)
def tinted_glass():
    e = edge(); fr = sst(7.0, 5.5, e); smoke = sst(-1.2, 1.6, pf(1380, 55) + 0.4 * pf(1381, 12))
    alb = np.array([0.17, 0.13, 0.20]) * (0.75 + 0.4 * smoke)[..., None] * (1 - 0.4 * fr)[..., None]
    h = -3.0 * (1 - bev(e, 6)) + 0.15 * pf(1382, 30)
    emit(mat(alb, h, 0.04, 1, 10, 0), 'tinted_glass', translucent=np.clip(0.55 + 0.2 * smoke + 0.3 * fr, 0, 0.95))
def cactus(face):
    skin = np.array([0.27, 0.42, 0.15]); rng = np.random.default_rng(1390)
    st = pf(1391, 3, 0.3, 3.0); fleck = sst(1.8, 2.4, pf(1392, 0.6))
    if face == 'side':
        u = (X - P) / (14 * P); rib = 0.5 + 0.5 * np.cos(2 * np.pi * u * 4)                 # four ribs across the face
        body = ((X > P) & (X < 15 * P)).astype(np.float32)
        h = 7.0 * rib - 2.0; areole = np.zeros((N, N), np.float32); spines = np.zeros((N, N), np.float32)
        for k in range(5):                                                              # crests at the edges and between
            cx = P + 14 * P * k / 4; off = rng.uniform(0, 110)
            for j in range(10):
                cy = (off + j * 100 + rng.uniform(-8, 8)) % 1000
                dx, dy = wrapd(cx, cy); areole = np.maximum(areole, cov(9 - np.hypot(dx, dy)))
                for _ in range(rng.integers(3, 6)):
                    a = rng.uniform(0, 2 * np.pi); L = rng.uniform(35, 75)
                    if k in (0, 4): a = (np.pi if k == 0 else 0) + rng.uniform(-0.9, 0.9)        # edge spines stick out sideways
                    ex_, ey_ = L * np.cos(a), L * np.sin(a); t = np.clip((dx * ex_ + dy * ey_) / (L * L), 0, 1)
                    w = 3.2 * (1 - t) + 0.6; spines = np.maximum(spines, cov(w / 2 - np.hypot(dx - t * ex_, dy - t * ey_), 0.4))
        alb = skin * (0.62 + 0.38 * rib)[..., None] * (1 + 0.06 * st)[..., None] * (1 + 0.15 * fleck)[..., None]
        D = mat(alb, h + 0.3 * st, 0.42 - 0.1 * rib, 1, 10, 0, 0.35)
        D = over(D, mat(np.array([0.78, 0.74, 0.60]), h + 2.5, 0.95, 1, 10, 30), areole)
        D = over(D, mat(np.array([0.86, 0.82, 0.66]) * (0.9 + 0.1 * pf(1393, 2))[..., None], h + 5.0, 0.45, 1, 12, 0), spines)
        emit(D, 'cactus_side', alpha=np.maximum(body, spines) > 0.5)
    else:
        inner = ((X > P) & (X < 15 * P) & (Y > P) & (Y < 15 * P))
        rr = np.hypot(X - 500, Y - 500); ang = np.arctan2(Y - 500, X - 500)
        if face == 'top':
            rib = 0.5 + 0.5 * np.cos(ang * 8 + 0.25 * pf(1398, 60)); h = 6.0 * rib * sst(40, 250, rr) - 0.01 * rr + 0.4 * pf(1399, 2)
            tx = pf(1391, 2.5) + 0.5 * pf(1387, 0.8); rib_v = 0.75 + 0.25 * rib * sst(40, 250, rr)
            alb = skin * rib_v[..., None] * (1 + 0.09 * tx)[..., None] * (1 + 0.15 * fleck)[..., None]
            D = mat(alb, h, 0.42 - 0.1 * rib, 1, 10, 0, 0.35); ar = np.zeros((N, N), np.float32)
            for k in range(8):
                a = 2 * np.pi * k / 8
                for r_ in (130, 240, 350, 450):
                    ar = np.maximum(ar, cov(9 - np.hypot(X - 500 - r_ * np.cos(a), Y - 500 - r_ * np.sin(a))))
            wool = cov(70 - rr) * sst(0.2, 1.0, 0.6 + 0.4 * pf(1394, 3))
            D = over(D, mat(np.array([0.82, 0.78, 0.64]), D['h'] + 2.5, 0.95, 1, 10, 30), np.maximum(ar, wool))
        else:
            flesh = vc('cactus_bottom', 0.95); ring = cov(16 - np.abs(rr - 300)) * (0.5 + 0.5 * sst(0.5, 1.5, pf(1395, 3)))
            skin_r = sst(60, 75, edge())
            d1, d2, cid, n, rng_ = b5.voronoi(1396, 3); cell = sst(0.35, 0, b5.edge_mm(d1, d2))
            alb = flesh * (0.95 - 0.06 * cell + 0.03 * pf(1386, 120))[..., None]; alb = alb * (1 - 0.18 * ring[..., None])
            alb = alb * skin_r[..., None] + skin * 0.8 * (1 - skin_r)[..., None]
            D = mat(alb, 0.15 * pf(1397, 3) - 0.2 * cell - 0.8 * ring - 2.0 * (1 - skin_r), 0.35, 1, 10, 0, 0.6)
        emit(D, 'cactus_' + face, alpha=inner)
def rock():
    if want('nether_gold_ore'): nether_gold()
    if want('nether_quartz_ore'): nether_quartz()
    if want('bedrock'): bedrock()
    if want('soul_soil'): soul_soil()
    if want('tuff_bricks'):
        T = b7.tuff_base(); bricks(T, 'tuff_bricks', 2, 2, (0.30, 0.31, 0.29), 1400, 6.0)
    if want('sulfur_bricks'):
        S = b7.sulfur_base(1401, vc('sulfur_bricks', 1.0), 0.5); S['h'] = S['h'] * 0.5
        bricks(S, 'sulfur_bricks', 4, 2, tuple(vc('sulfur_bricks', 0.55)), 1402, 4.0)
    for f in ('side', 'top', 'bottom'):
        if want('reinforced_deepslate_' + f): reinforced(f)
    if want('heavy_core'): heavy_core()
    if want('spawner'): spawner()
    for s in range(4):
        if want(f'frosted_ice_{s}'): frosted(s)
    if want('tinted_glass'): tinted_glass()
    for f in ('side', 'top', 'bottom'):
        if want('cactus_' + f): cactus(f)

# ================================================================== WOOD: target, note block, jukebox, barrel, bee nest, beehive, composter
def paint_target(D, cx, cy, scale, seed):
    """Archery rings painted on straw or wood; the paint soaks in and wears so the material shows through."""
    l = D['alb'].mean(-1); l = l / l.mean(); rr = (np.hypot(X - cx, Y - cy) + 5 * pf(seed, 8)) / scale
    red = np.ones((N, N), np.float32)
    for i, b in enumerate((75, 170, 280, 390, 480)): red += (-1) ** (i + 1) * sst(b - 3, b + 3, rr)
    out = sst(480 * scale + 3, 480 * scale - 3, np.hypot(X - cx, Y - cy)) if scale < 1 else 1.0
    wear = sst(1.2, 2.1, pf(seed + 1, 6) + 0.5 * pf(seed + 2, 1.5)); pc = (0.93 - 0.6 * wear) * out
    paint = np.array([0.60, 0.07, 0.05]) * red[..., None] + np.array([0.86, 0.83, 0.76]) * (1 - red)[..., None]
    D['alb'] = D['alb'] * (1 - pc)[..., None] + paint * (0.55 + 0.45 * l)[..., None] * pc[..., None]
    D['r'] = D['r'] * (1 - pc) + 0.75 * pc; return D
def note_block():
    t = vc('note_block', 1.15); W, Wv = wood('jungle', tint=t), wood('jungle', True, t, dx=130)
    panel = wood('jungle', tint=vc('note_block', 1.0), dx=300); step = 625 / 7
    gx = np.clip(np.round((X - 187.5) / step), 0, 7) * step + 187.5; gy = np.clip(np.round((Y - 187.5) / step), 0, 7) * step + 187.5
    d = 19 - np.hypot(X - gx, Y - gy)
    panel = over(panel, mat(np.array([0.025, 0.018, 0.012]), -16.0, 0.95, 0.25, 10, 0), cov(d))
    panel['h'] -= 2.5 * (cov(d + 6) - cov(d)); emit(framed(panel, W, Wv, 125), 'note_block')
def jukebox(face):
    t = vc('jukebox_side', 1.15); W, Wv = wood('jungle', tint=t, dx=200), wood('jungle', True, t, dx=330)
    panel = wood('jungle', tint=vc('jukebox_side', 1.0), dx=520); pb = box(125, 125, 875, 875)
    if face == 'side': panel['h'] += 7.0 * bev(pb, 70)                                    # raised, fielded panel
    else:
        inl = rbox(380, 150, 620, 850, 30); panel = over(panel, wood('dark_oak', True, (0.16, 0.10, 0.07)), cov(inl), 0.5)
        sl = rbox(455, 200, 545, 800, 12); panel = over(panel, mat(np.array([0.02, 0.015, 0.01]), -40.0, 0.9, 0.2, 10, 0), cov(sl))
        panel['h'] -= 2.0 * (cov(sl + 5) - cov(sl))
    emit(framed(panel, W, Wv, 125), 'jukebox_' + face)
def barrel(face):
    if face == 'side':
        D = boards(8, 1511, vc('barrel_side', 1.12), True)
        hoop = np.maximum(box(-10, 150, 1010, 235), box(-10, 765, 1010, 850))
        IR = metal(1510, DARK_IRON, 0.5, 230, 0.4, 0.35); D = over(D, IR, cov(hoop), 2.0 + 1.5 * bev(hoop, 6)); D = shadow(D, cov(hoop))
        D = rivets(D, [(x, y) for x in np.arange(62.5, 1000, 125) for y in (192.5, 807.5)], 10, DARK_IRON, 0.45, 5.0)
        emit(D, 'barrel_side'); return
    t = vc('barrel_top', 1.08) if face != 'bottom' else vc('barrel_bottom', 1.08)
    Wh, Wv = boards(4, 1512, t), boards(4, 1513, t, True)
    if face == 'top_open':
        cav = mat(np.array([0.06, 0.042, 0.025]) * (0.35 + 0.65 * sst(320, 110, box(110, 110, 890, 890)))[..., None], -60.0, 0.9, 0.3, 10, 12)
        D = framed(cav, Wh, Wv, 110, depth=0)
    else:
        lid = boards(5, 1514 + (face == 'bottom'), t); D = framed(lid, Wh, Wv, 72)
        if face == 'top':
            d = circ(270, 500, 38); D = over(D, wood('oak', tint=(0.30, 0.20, 0.12), dx=90), cov(d), 1.0)
            D['h'] -= 2.0 * (cov(d + 5) - cov(d))
        else: D['alb'] *= 0.92
    emit(D, 'barrel_' + face)
def nest_layers(seed, col, radial=False):
    """Bee nest: layer on layer of chewed wood fibre, each a rounded ridge with a dark seam between."""
    if radial:
        q = 0.55 * np.hypot(X - 500, Y - 500) + 0.45 * np.maximum(np.abs(X - 500), np.abs(Y - 500)) + 10 * pf(seed, 40)
        t = q / 72.0; fib = pf(seed + 1, 1.5, 1.0, 1.0)
    else:
        t = (Y + 9 * pf(seed, 60)[:1, :] + 4 * pf(seed + 2, 25)) / (1000 / 7); fib = pf(seed + 1, 1.5, 5.0, 0.6) + 0.5 * pf(seed + 3, 6, 4.0, 0.5)
    fr = t % 1.0; bid = np.floor(t).astype(np.int32) % 7; tone = np.random.default_rng(seed).uniform(0.86, 1.1, 7)[bid]
    gw = 0.05 + 0.03 * sst(-1, 1, pf(seed + 4, 20)); gap = (sst(gw, 0.0, fr) + sst(1 - gw, 1.0, fr)) * 0.75; prof = np.sin(np.pi * fr) ** 0.5
    alb = np.asarray(col) * tone[..., None] * (0.7 + 0.3 * prof)[..., None] * (1 + 0.08 * fib)[..., None]
    alb = alb * (1 - gap[..., None]) + np.array([0.22, 0.15, 0.07]) * gap[..., None]
    return mat(alb, 5.0 * prof - 3.0 * gap + 0.4 * fib, 0.85 - 0.1 * prof, 1, 10, 25)
HONEY = (0.86, 0.55, 0.08)
def honey_drips(D, pts, seed):
    """Runs of honey: (x, y_start, length, width) each ending in a fat drop."""
    hm = np.zeros((N, N), np.float32)
    for x, y0, L, w in pts:
        hm = np.maximum(hm, seg(x, y0, x, y0 + L, w)); hm = np.maximum(hm, circ(x, y0 + L, w * 0.75))
    m = cov(hm); col = np.array(HONEY) * (0.8 + 0.25 * bev(hm, 8))[..., None]
    return over(D, mat(col, D['h'] + 2.5 * bev(hm, 7), 0.07, 1, 9, 0, 0.6), m)
def bee_nest(face):
    if face in ('top', 'bottom'):
        D = nest_layers(1520 + (face == 'bottom'), vc('bee_nest_' + face, 1.02), radial=True)
        if face == 'bottom':
            st = sst(0.4, 1.6, pf(1523, 45)); D['alb'] *= (1 - 0.25 * st)[..., None]
        emit(D, 'bee_nest_' + face); return
    D = nest_layers(1525, vc('bee_nest_side', 1.0))
    if face != 'side':
        for cx, cy, r in ((350, 450, 72), (720, 770, 38)):
            d = circ(cx, cy, r); rim = cov(d + 14) - cov(d)
            D['h'] += 2.5 * rim; D['alb'] *= (1 - 0.3 * rim)[..., None]
            D = over(D, mat(np.array([0.05, 0.03, 0.012]) * (0.4 + 0.6 * sst(0, r, -d + r))[..., None], -45.0, 0.9, 0.25, 10, 0), cov(d))
        if face == 'front_honey':
            D = honey_drips(D, [(330, 515, 170, 26), (385, 510, 90, 18), (300, 500, 60, 14), (715, 800, 110, 16)], 1526)
            film = (cov(circ(350, 450, 92)) - cov(circ(350, 450, 72))) * (Y > 455)
            D = over(D, mat(np.array(HONEY), D['h'] + 1.0, 0.07, 1, 9, 0, 0.6), film)
    emit(D, 'bee_nest_' + face)
def beehive(face):
    t = vc('beehive_side', 1.12)
    if face == 'end':
        tt = vc('beehive_end', 1.08); emit(framed(wood('oak', tint=tt, dx=250), wood('oak', tint=tt, dx=600), wood('oak', True, tt, dx=50), 90), 'beehive_end'); return
    D = wood('oak', tint=t, dx=120)
    trim = np.maximum(box(-10, -10, 1010, 70), box(-10, 930, 1010, 1010))
    D = over(D, wood('oak', tint=vc('beehive_side', 1.2), dx=640), cov(trim), 3.0 * bev(trim, 6)); D = shadow(D, cov(trim))
    D = rivets(D, [(x, y) for x in (125, 500, 875) for y in (35, 965)], 9, (0.25, 0.24, 0.23), 0.5, 2.0)
    if face != 'side':
        sl = rbox(250, 540, 750, 605, 12); D = over(D, mat(np.array([0.03, 0.02, 0.01]), -40.0, 0.9, 0.25, 10, 0), cov(sl))
        lb = box(220, 605, 780, 650); D = over(D, wood('oak', tint=vc('beehive_side', 1.2), dx=330), cov(lb), 6.0 + 2.0 * bev(lb, 6)); D = shadow(D, cov(lb), 0, 14)
        if face == 'front_honey':
            D = honey_drips(D, [(300, 600, 30, 18), (430, 640, 150, 24), (470, 645, 70, 16), (640, 640, 110, 20)], 1530)
            film = cov(box(260, 598, 740, 618)); D = over(D, mat(np.array(HONEY), D['h'] + 1.0, 0.07, 1, 9, 0, 0.6), film)
    emit(D, 'beehive_' + face)
def composter(face):
    if face in ('compost', 'ready'):
        T = np.roll(tile(load('forest_ground_06'), 0, 0, 4096), (N // 4, N // 3), (0, 1))
        a = recolor(T[..., :3], vc('composter_compost', 0.85)); a = b7.contrast(a, 1.3)
        D = mat(a, height_mm(T[..., 4], 8.0, 60), np.clip(T[..., 3] * 0.6, 0.3, 0.8), T[..., 5], 10, 40)
        if face == 'ready':
            m = sst(0.5, 1.3, pf(1540, 9) + 0.5 * pf(1541, 2)); grit = sst(1.8, 2.4, pf(1542, 0.6))
            D = over(D, mat(np.array([0.88, 0.87, 0.82]) * (0.9 + 0.1 * grit)[..., None], D['h'] + 1.5 + 0.5 * grit, 0.95, 1, 10, 60), np.maximum(m, grit * 0.8))
        emit(D, 'composter_' + face, alpha=vmask('composter_' + face)); return
    t = vc('composter_' + face, 1.1)
    if face == 'side':
        D = wood('oak', tint=t, dx=90); post = 110 - np.minimum(X, 1000 - X)
        D = over(D, wood('oak', True, vc('composter_side', 1.2), dx=260), cov(post), 3.0 * bev(post, 6)); D = shadow(D, cov(post), 8, 0)
        D = rivets(D, [(x, y) for x in (55, 945) for y in (125, 375, 625, 875)], 8, (0.25, 0.24, 0.23), 0.5, 2.0)
        emit(D, 'composter_side')
    elif face == 'top':
        emit(framed(mat(np.zeros(3)), wood('oak', tint=t, dx=200), wood('oak', True, t, dx=500), 125), 'composter_top', alpha=vmask('composter_top'))
    else:
        D = wood('oak', tint=t, dx=350); grime = sst(0.3, 1.5, pf(1545, 50)); D['alb'] *= (1 - 0.25 * grime)[..., None]
        emit(framed(D, wood('oak', tint=t, dx=50), wood('oak', True, t, dx=700), 125, depth=1.0), 'composter_bottom')
def woodgroup():
    if want('target_side'): emit(paint_target(dec('hay_block_side', 30), 500, 500, 1.0, 1500), 'target_side')
    if want('target_top'): emit(paint_target(dec('hay_block_top', 30), 500, 500, 1.0, 1505), 'target_top')
    if want('note_block'): note_block()
    for f in ('side', 'top'):
        if want('jukebox_' + f): jukebox(f)
    for f in ('side', 'top', 'top_open', 'bottom'):
        if want('barrel_' + f): barrel(f)
    for f in ('bottom', 'front', 'front_honey', 'side', 'top'):
        if want('bee_nest_' + f): bee_nest(f)
    for f in ('end', 'front', 'front_honey', 'side'):
        if want('beehive_' + f): beehive(f)
    for f in ('bottom', 'compost', 'ready', 'side', 'top'):
        if want('composter_' + f): composter(f)

# ================================================================== WORK: smithing, fletching and cartography tables, loom
def raised(D, M, d, hh, sh=True, bw=8.0):
    """Lay material M over D where signed distance d > 0, raised hh mm with a rounded edge, casting a soft shadow."""
    m = cov(d); D = over(D, M, m, hh * bev(d, bw))
    return shadow(D, m) if sh else D
def smithing(face):
    DO = lambda dx=0.0, vert=False: wood('dark_oak', vert, vc('smithing_table_side', 1.25), dx=dx)
    if face == 'top':
        D = metal(1600, (0.22, 0.23, 0.26), 0.42, 230, 0.35); d1, d2, cid, n, rng = b5.voronoi(1601, 20)
        D['h'] -= 0.5 * (1 - bev(b5.edge_mm(d1, d2), 7)); scr = sst(2.3, 2.8, pf(1602, 0.5, 0.05, 2.5, 0.7)); D['r'] -= 0.12 * scr
        oil = sst(0.8, 1.8, pf(1603, 70)); D['alb'] *= (1 - 0.3 * oil)[..., None]; D['r'] -= 0.1 * oil
        D['h'] -= 3.0 * (1 - bev(edge(), 8)); D = rivets(D, [(60, 60), (940, 60), (60, 940), (940, 940)], 16, (0.26, 0.26, 0.28), 0.4, 3.0)
        emit(D, 'smithing_table_top'); return
    if face == 'bottom': D = DO(300); D['alb'] *= 0.85; emit(D, 'smithing_table_bottom'); return
    D = DO(140 if face == 'side' else 520)
    band = 125 - Y; D = raised(D, metal(1604, DARK_IRON, 0.5, 230, 0.4, 0.3), band, 3.0)
    strap = np.minimum(45 - np.minimum(X, 1000 - X), Y - 125); D = raised(D, metal(1605, DARK_IRON, 0.5, 230, 0.4, 0.3), strap, 2.5)
    D = rivets(D, [(x, 62.5) for x in (60, 330, 670, 940)] + [(22, y) for y in (300, 600, 900)] + [(978, y) for y in (300, 600, 900)], 10, DARK_IRON, 0.45, 3.0)
    ST = metal(1606, (0.32, 0.32, 0.34), 0.35, 230, 0.2); HW = mat(np.array([0.50, 0.34, 0.20]) * (0.9 + 0.1 * pf(1607, 2, 0.2, 3))[..., None], 0, 0.6, 1, 10, 12)
    if face == 'side':
        D = rivets(D, [(500, 255)], 13, (0.30, 0.30, 0.32), 0.4, 6.0)
        D = raised(D, HW, seg(500, 400, 500, 820, 36), 7.0, bw=18); D = raised(D, ST, rbox(370, 295, 630, 410, 12), 10.0, bw=10)
    else:
        for xa, xb in ((455, 430), (545, 570)):
            D = raised(D, ST, seg(xa + (500 - xa) * 0.0, 250, 500, 470, 26), 6.0, bw=12)
            D = raised(D, ST, seg(500, 470, xb, 850, 22), 6.0, bw=11)
        D = rivets(D, [(500, 470)], 18, (0.30, 0.30, 0.32), 0.35, 9.0)
    emit(D, 'smithing_table_' + face)
def feather(D, cx, cy, ang, L, W, col, seed):
    dx, dy = X - cx, Y - cy; u = dx * np.cos(ang) + dy * np.sin(ang); v = -dx * np.sin(ang) + dy * np.cos(ang)
    t = np.clip(u / L + 0.5, 0, 1); hw = W / 2 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) ** 0.7 * (1 - 0.25 * sst(0.0, 0.3, t))
    hw = hw * (1 + 0.15 * sst(1.0, 2.0, pf(seed, 6)))                                   # ragged split vane
    vane = cov(hw - np.abs(v)) * cov(L / 2 - np.abs(u)); barb = 0.5 + 0.5 * np.sin(2 * np.pi * (u * 0.9 + np.abs(v) * 1.4) / 3.0)
    shaft = cov(2.4 - np.abs(v)) * cov(u + L / 2 + 50) * cov(L / 2 - u)
    c = np.asarray(col) * (0.85 + 0.15 * barb)[..., None] * (1 - 0.35 * sst(0.75, 1.0, t))[..., None]
    D = over(D, mat(c, D['h'] + 1.2 + 0.3 * barb, 0.75, 1, 10, 20), vane); D = shadow(D, vane, 4, 6, 5, 0.35)
    return over(D, mat(np.array([0.86, 0.84, 0.76]), D['h'] + 1.0, 0.4, 1, 12, 0), shaft)
def arrow(D, x0, y0, x1, y1, seed):
    a = np.arctan2(y1 - y0, x1 - x0); ca, sa = np.cos(a), np.sin(a)
    sh = seg(x0, y0, x1, y1, 13); D = raised(D, mat(np.array([0.66, 0.52, 0.34]) * (0.9 + 0.1 * pf(seed, 2, 0.2, 3, a))[..., None], 0, 0.6, 1, 10, 12), sh, 5.0, bw=6.5)
    tip = [(x1 + 55 * ca, y1 + 55 * sa), (x1 - 20 * ca - 24 * sa, y1 - 20 * sa + 24 * ca), (x1 - 20 * ca + 24 * sa, y1 - 20 * sa - 24 * ca)]
    hd = sdf(poly(tip)); D = raised(D, mat(np.array([0.15, 0.15, 0.16]) * (0.9 + 0.2 * sst(-1, 1, pf(seed + 1, 3)))[..., None], 0, 0.28, 1, 12, 0), hd, 6.0, bw=8)
    for s in (-1, 1):
        D = feather(D, x0 + 70 * ca - s * 14 * sa, y0 + 70 * sa + s * 14 * ca, a, 110, 30, (0.90, 0.89, 0.86), seed + 2 + s)
    return D
def fletching(face):
    BI = lambda dx=0.0: wood('birch', tint=vc('fletching_table_' + face, 1.05), dx=dx)
    if face == 'top':
        D = BI(200); D = feather(D, 380, 380, 0.55, 320, 80, (0.92, 0.91, 0.88), 1610); D = feather(D, 640, 610, -0.35, 270, 66, (0.52, 0.50, 0.48), 1611)
        D = arrow(D, 170, 840, 800, 720, 1612)
    elif face == 'front':
        D = BI(560); D = arrow(D, 170, 190, 800, 820, 1613); D = arrow(D, 830, 190, 200, 820, 1614)
    else:
        D = paint_target(BI(330), 500, 480, 0.62, 1615); D = arrow(D, 140, 860, 520, 500, 1616)
    emit(D, 'fletching_table_' + face)
def paper(D, x0, y0, x1, y1, seed, mapd=True, tack=True):
    d = rbox(x0, y0, x1, y1, 6) + 3.0 * pf(seed, 5); pm = cov(d)
    col = np.array([0.84, 0.78, 0.62]) * (0.92 + 0.08 * pf(seed + 1, 40))[..., None]
    st = sst(1.3, 2.1, pf(seed + 2, 25)); col = col * (1 - 0.18 * st[..., None])
    ink = np.zeros((N, N), np.float32); land = None
    if mapd:
        land = pf(seed + 3, 70) + 0.35 * pf(seed + 4, 15)
        coast = sst(0.07, 0.0, np.abs(land)); hatch = (land < 0) * (land > -0.6) * sst(0.75, 0.95, np.sin(Y * 2 * np.pi / 13))
        gl = lambda a, a0: 50 - np.abs(((a - a0) % 100) - 50); grid = cov(1.0 - gl(X, x0)) + cov(1.0 - gl(Y, y0))
        col = np.where((land > 0)[..., None], col * np.array([0.97, 1.0, 0.86]), col)
        ink = np.clip(coast + 0.45 * hatch + 0.25 * np.clip(grid, 0, 1), 0, 1)
    else:
        for k in range(5): ink = np.maximum(ink, cov(1.6 - np.abs(Y - (y0 + 60 + 40 * k))) * cov(box(x0 + 40, 0, x1 - 40 - 60 * (k % 2), 1000)) * sst(-0.5, 0.5, pf(seed + 5, 4)))
    col = col * (1 - 0.7 * ink[..., None]) + np.array([0.25, 0.17, 0.10]) * 0.7 * ink[..., None]
    lift = 2.0 * sst(70, 0, d)
    D = over(D, mat(col, 1.0 + lift - 0.2 * ink, 0.9, 1, 10, 30), pm); D = shadow(D, pm, 5, 8, 6, 0.4)
    if tack: D = rivets(D, [(x0 + 25, y0 + 25), (x1 - 25, y0 + 25), (x0 + 25, y1 - 25), (x1 - 25, y1 - 25)], 11, BRASS, 0.35, 3.5, 255)
    return D
def cartography(face):
    DK = lambda dx=0.0, vert=False: wood('dark_oak', vert, vc('cartography_table_side1', 1.25), dx=dx)
    if face == 'top':
        D = paper(DK(100), 110, 110, 890, 890, 1620); star = []
        for k in range(8):
            a = k * np.pi / 4; r = 80 if k % 2 == 0 else 22; star.append((760 + r * np.sin(a), 250 - r * np.cos(a)))
        sm = poly(star); D['alb'] = D['alb'] * (1 - 0.65 * sm[..., None]) + np.array([0.30, 0.10, 0.07]) * 0.65 * sm[..., None]
    elif face == 'side1': D = paper(paper(DK(260), 90, 90, 470, 430, 1621), 600, 560, 880, 850, 1622, mapd=False)
    elif face == 'side2':
        D = paper(DK(470), 540, 100, 900, 420, 1623); cd = circ(300, 680, 80)
        D = raised(D, mat(np.array(BRASS), 0, 0.3, 1, 255), cd, 6.0, bw=12)
        face_ = circ(300, 680, 62); D = over(D, mat(np.array([0.85, 0.82, 0.74]), D['h'] - 1.0, 0.06, 1, 12, 0), cov(face_))
        D = over(D, mat(np.array([0.70, 0.08, 0.05]), D['h'] + 0.5, 0.3, 1, 10, 0), cov(seg(300, 680, 300, 630, 9)))
        D = over(D, mat(np.array([0.85, 0.85, 0.86]), D['h'] + 0.5, 0.3, 1, 230, 0), cov(seg(300, 680, 300, 730, 9)))
    else: D = framed(DK(640), DK(330), DK(90, True), 90)
    emit(D, 'cartography_table_' + face)
def warp(D, x0, x1, y0, y1, seed, pitch=1000 / 28, w=10.0):
    D = over(D, mat(np.array([0.09, 0.065, 0.045]), -25.0, 0.9, 0.4, 10, 0), cov(box(x0, y0, x1, y1)))
    dxm = ((X + pitch / 2) % pitch) - pitch / 2; th = w / 2 - np.abs(dxm); tm = cov(th) * cov(box(x0 - 1, y0 - 30, x1 + 1, y1 + 30))
    tw = 0.5 + 0.5 * np.sin(2 * np.pi * (Y + dxm * 2.0) / 6.0)
    M = mat(np.array([0.86, 0.82, 0.72]) * (0.82 + 0.18 * tw)[..., None], -6.0 + 3.0 * bev(th, w / 2) + 0.4 * tw, 0.9, 1, 10, 40)
    D = over(D, M, tm); return shadow(D, tm, 6, 0, 4, 0.5)
def loom(face):
    OK = lambda dx=0.0, vert=False: wood('oak', vert, vc('loom_side', 1.05), dx=dx)
    if face == 'bottom': D = framed(OK(310), OK(40), OK(600, True), 90); D['alb'] *= 0.8; emit(D, 'loom_bottom'); return
    if face == 'top':
        D = warp(OK(150), -10, 1010, 190, 810, 1630); D['h'] -= 2.5 * (cov(4 - np.abs(Y - 190)) + cov(4 - np.abs(Y - 810)))
    elif face == 'front':
        D = OK(420); D = warp(D, 90, 910, 150, 560, 1631)
        tw = np.sin(2 * np.pi * (X + Y) / 12); cl = box(90, 540, 910, 700)
        D = over(D, mat(np.array([0.55, 0.13, 0.11]) * (0.85 + 0.15 * tw)[..., None], -3.0 + 0.5 * tw, 0.95, 1, 10, 40), cov(cl))
        D = raised(D, OK(730), box(-10, 700, 1010, 1010), 4.0); D = raised(D, OK(220, True), 90 - np.minimum(X, 1000 - X), 5.0)
    else:
        D = OK(610); c = 85 - np.abs(Y - 500); prof = np.sqrt(np.clip(1 - ((Y - 500) / 85) ** 2, 0, 1))
        lay = 0.5 + 0.5 * np.sin(2 * np.pi * (Y - 500) / 14)
        D = over(D, mat(np.array([0.55, 0.13, 0.11]) * (0.55 + 0.45 * prof)[..., None] * (0.9 + 0.1 * lay)[..., None], 12.0 * prof, 0.95, 1, 10, 40), cov(c))
        D = shadow(D, cov(c), 0, 14, 10, 0.5)
    emit(D, 'loom_' + face)
def work():
    for f in ('bottom', 'front', 'side', 'top'):
        if want('smithing_table_' + f): smithing(f)
    for f in ('front', 'side', 'top'):
        if want('fletching_table_' + f): fletching(f)
    for f in ('side1', 'side2', 'side3', 'top'):
        if want('cartography_table_' + f): cartography(f)
    for f in ('bottom', 'front', 'side', 'top'):
        if want('loom_' + f): loom(f)

# ================================================================== MECH: smoker, blast furnace, dispenser, dropper, observer, piston, cauldron
def mouth(B, slot, seed):
    d = rbox(320, 440, 680, 575, 45) if slot else circ(500, 500, 115)
    B['h'] = B['h'] - 12.0 * sst(-60, 0, d); B['alb'] = B['alb'] * (1 - 0.3 * sst(-110, -20, d) * (d < -20))[..., None]
    B = over(B, metal(seed, DARK_IRON, 0.5, 230, 0.4, 0.3), cov(d + 22), -10.0 + 2.0 * bev(d + 22, 6))
    return over(B, mat(np.array([0.02, 0.02, 0.02]) * (0.4 + 0.6 * sst(0, 60, -d + 60))[..., None], -70.0, 0.9, 0.2, 10, 0), cov(d))
def fire(m, seed, hot=False):
    """Emission and colour of coals and flame seen through openings m."""
    fl = 0.6 + 0.4 * sst(-1.2, 1.2, pf(seed, 12, 1.0, 0.4) + 0.5 * pf(seed + 1, 3))
    col = np.array([1.0, 0.62, 0.22] if hot else [1.0, 0.45, 0.10]) * (0.8 + 0.2 * fl)[..., None]
    return col, np.clip(fl * m, 0, 1)
def smoker(face):
    FS, FT = dec('furnace_side', 15), dec('furnace_top', 15)
    if face == 'bottom': emit(FT, 'smoker_bottom'); return
    if face == 'top':
        D = raised(FT, metal(1700, DARK_IRON, 0.5, 230, 0.4, 0.35), box(190, 190, 810, 810), 3.0)
        rr = np.hypot(X - 500, Y - 500); D['alb'] *= (1 - 0.4 * sst(300, 190, rr))[..., None]
        D = over(D, mat(np.array([0.02, 0.02, 0.02]), -45.0, 0.9, 0.2, 10, 0), cov(190 - rr))
        bar = cov(9 - np.abs(((X - 500 + 30) % 60) - 30)) * cov(190 - rr); D = over(D, metal(1701, DARK_IRON, 0.5, 230, 0.4, 0.3), bar, -4.0)
        emit(D, 'smoker_top'); return
    LG = rot(dec('dark_oak_log', 12)); D = FS
    for c in (95, 905):
        prof = np.sqrt(np.clip(1 - ((Y - c) / 95) ** 2, 0, 1)); L = mat(LG['alb'] * (0.55 + 0.45 * prof)[..., None], LG['h'] + 14 * prof - 6, LG['r'], LG['ao'], 10, 12)
        D = over(D, L, cov(95 - np.abs(Y - c)))
    st = 40 - np.minimum(X, 1000 - X); D = raised(D, metal(1702, DARK_IRON, 0.5, 230, 0.4, 0.35), st, 4.0)
    D = rivets(D, [(x, y) for x in (20, 980) for y in (95, 500, 905)], 9, DARK_IRON, 0.45, 3.0)
    if face != 'side':
        D = raised(D, metal(1703, DARK_IRON, 0.5, 230, 0.4, 0.3), box(220, 250, 780, 750), 3.0)
        slots = np.max(np.stack([rbox(300, y, 700, y + 50, 14) for y in (330, 430, 530)]), 0); sm = cov(slots)
        if face == 'front_on':
            col, e = fire(sm, 1704); D = over(D, mat(col, -20.0, 0.9, 1, 10, 0, 0, e), sm)
        else: D = over(D, mat(np.array([0.02, 0.02, 0.02]), -20.0, 0.9, 0.2, 10, 0), sm)
        D = raised(D, metal(1705, IRON, 0.4, 230, 0.2), seg(600, 680, 720, 680, 22), 5.0, bw=11)
    emit(D, 'smoker_' + face)
def blast(face):
    SM = dec('smooth_stone', 8)
    if face == 'top':
        D = raised(SM, metal(1710, DARK_IRON, 0.5, 230, 0.4, 0.3), 125 - edge(), 3.0)
        g = box(250, 250, 750, 750); D = over(D, mat(np.array([0.02, 0.02, 0.02]), -50.0, 0.9, 0.2, 10, 0), cov(g))
        bar = cov(10 - np.abs(((X - 250) % 62.5) - 31.25)) * cov(g); D = over(D, metal(1711, DARK_IRON, 0.5, 230, 0.4, 0.3), bar, -3.0)
        emit(D, 'blast_furnace_top'); return
    D = raised(SM, metal(1712, DARK_IRON, 0.5, 230, 0.4, 0.3), box(-10, 610, 1010, 700), 4.0)
    D = raised(D, metal(1713, DARK_IRON, 0.5, 230, 0.4, 0.3), box(-10, -10, 1010, 55), 3.0)
    D['h'] -= 2.0 * cov(2 - np.abs(X - 500)) * (Y > 55) * (np.abs(Y - 655) > 50)          # joint between the two stones
    D = rivets(D, [(x, 655) for x in np.arange(62.5, 1000, 125)], 10, DARK_IRON, 0.45, 3.0)
    if face != 'side':
        hole = rbox(250, 220, 750, 580, 20)
        if face == 'front_on': col, e = fire(cov(hole), 1714, hot=True); D = over(D, mat(col, -50.0, 0.9, 1, 10, 0, 0, e), cov(hole))
        else: D = over(D, mat(np.array([0.02, 0.02, 0.02]), -50.0, 0.9, 0.2, 10, 0), cov(hole))
        bars = np.max(np.stack([box(x - 22, 200, x + 22, 600) for x in (375, 500, 625)]), 0)
        D = raised(D, metal(1715, DARK_IRON, 0.5, 230, 0.4, 0.3), bars, 3.0, bw=10)
        D = raised(D, metal(1716, DARK_IRON, 0.5, 230, 0.4, 0.3), np.maximum(box(220, 190, 780, 225), box(220, 575, 780, 610)), 3.0)
    emit(D, 'blast_furnace_' + face)
def observer(face):
    SM = dec('smooth_stone', 8); DI = lambda s: metal(s, DARK_IRON, 0.5, 230, 0.4, 0.2)
    if face == 'side':
        D = shade(SM, 0.72); ch = box(-10, 390, 1010, 610); D = over(D, DI(1720), cov(ch), -6.0)
        D = raised(D, metal(1721, IRON, 0.4, 230, 0.2), seg(-10, 500, 1010, 500, 34), 4.0, bw=12)
        D = rivets(D, [(x, y) for x in (125, 375, 625, 875) for y in (425, 575)], 9, DARK_IRON, 0.45, 2.0)
    elif face == 'top':
        D = shade(SM, 0.92); g = np.maximum(np.maximum(seg(300, 600, 500, 380, 40), seg(700, 600, 500, 380, 40)), seg(500, 380, 500, 840, 40))
        D['h'] -= 5.0 * cov(g) * bev(g, 10); D['alb'] *= (1 - 0.4 * cov(g))[..., None]
    elif face == 'front':
        D = over(SM, DI(1722), cov(box(110, 300, 890, 700)), -8.0)
        for cx in (320, 680):
            rr = np.hypot(X - cx, Y - 500); D = raised(D, metal(1723 + cx, IRON, 0.35, 230, 0.2), 125 - rr, 3.0, bw=10)
            lens = cov(102 - rr); dome = np.sqrt(np.clip(1 - (rr / 102) ** 2, 0, 1))
            D = over(D, mat(np.array([0.02, 0.025, 0.03]) + np.array([0.05, 0.06, 0.07]) * sst(0.6, 1.0, dome)[..., None], -2.0 + 3.0 * dome, 0.04, 1, 14, 0), lens)
    else:
        D = shade(SM, 0.72); D = raised(D, DI(1724), box(250, 250, 750, 750), 2.0)
        D = rivets(D, [(290, 290), (710, 290), (290, 710), (710, 710)], 12, DARK_IRON, 0.45, 3.0)
        rr = np.hypot(X - 500, Y - 500); lens = cov(55 - rr); dome = np.sqrt(np.clip(1 - (rr / 55) ** 2, 0, 1))
        if face == 'back_on':
            glow = np.exp(-np.maximum(rr - 55, 0) / 70.0) * (rr > 55); D['alb'] = D['alb'] + np.array([0.5, 0.05, 0.02]) * (0.5 * glow)[..., None]
            D = over(D, mat(np.array([1.0, 0.20, 0.08]), 2.0 + 3.0 * dome, 0.1, 1, 14, 0, 0.5, 0.95), lens); D['emis'] = np.maximum(D['emis'], 0.25 * glow)
        else: D = over(D, mat(np.array([0.22, 0.03, 0.02]), 2.0 + 3.0 * dome, 0.12, 1, 14, 0, 0.5), lens)
    emit(D, 'observer_' + face)
def piston(face):
    CO = dec('cobblestone', 15); pt = vc('piston_top', 1.0)
    if face == 'side':
        D = over(CO, wood('oak', tint=pt, dx=330), cov(250 - Y), 2.0)
        D = raised(D, metal(1730, IRON, 0.45, 230, 0.3, 0.2), seg(-10, 250, 1010, 250, 40), 3.0, bw=10)
        D = rivets(D, [(x, 250) for x in np.arange(62.5, 1000, 125)], 9, IRON, 0.4, 3.0)
    elif face in ('top', 'top_sticky'):
        D = wood('oak', tint=pt, dx=60); ex, ey = np.minimum(X, 1000 - X), np.minimum(Y, 1000 - Y)
        D = raised(D, metal(1731, IRON, 0.45, 230, 0.3, 0.2), np.minimum(140 - ex, 140 - ey), 2.5)
        D = rivets(D, [(x, y) for x in (70, 930) for y in (70, 930)], 13, IRON, 0.4, 3.0)
        if face == 'top_sticky':
            rr = np.hypot(X - 500, Y - 500); gm = sst(-0.2, 0.6, 0.6 * pf(1732, 90) + 0.4 * pf(1733, 20) + 1.6 * sst(470, 120, rr) - 0.6)
            dg = sdf(gm); thick = 4.0 * bev(dg, 25) + 0.5 * pf(1734, 6); m = cov(dg)
            col = D['alb'] * 0.25 + np.array([0.38, 0.70, 0.30]) * 0.75; bub = sst(2.2, 2.7, pf(1735, 1.2))
            col = col * (1 - 0.3 * bub[..., None]) + np.array([0.7, 0.95, 0.6]) * 0.3 * bub[..., None]
            D = over(D, mat(col, D['h'] + thick, 0.07, 1, 9, 0, 0.8), m)
    elif face == 'bottom':
        D = raised(CO, metal(1736, DARK_IRON, 0.5, 230, 0.4, 0.3), box(375, 375, 625, 625), 2.5)
        D = rivets(D, [(x, y) for x in (405, 595) for y in (405, 595)], 11, DARK_IRON, 0.45, 3.0)
    else:
        D = shade(CO, 0.85); b = box(375, 375, 625, 625); D = raised(D, metal(1737, DARK_IRON, 0.5, 230, 0.4, 0.3), b + 30, 2.0)
        D = over(D, mat(np.array([0.02, 0.02, 0.02]), -60.0, 0.9, 0.2, 10, 0), cov(b))
    emit(D, 'piston_' + face)
def cauldron(face):
    CI = metal(1800 + ['side', 'top', 'bottom', 'inner'].index(face), (0.20, 0.20, 0.22), 0.55, 230, 0.6, 0.12)
    if face == 'side':
        D = raised(CI, metal(1805, (0.22, 0.22, 0.24), 0.45, 230, 0.4, 0.1), box(-10, -10, 1010, 125), 4.0, bw=12)
        D = raised(D, metal(1806, (0.20, 0.20, 0.22), 0.5, 230, 0.4, 0.1), box(-10, 690, 1010, 750), 2.5)
        D['alb'] *= (1 - 0.25 * sst(780, 1000, Y))[..., None]
    elif face == 'top':
        D = CI; D['r'] = np.clip(D['r'] - 0.2, 0.2, 1); D['alb'] *= 1.15; m = vmask('cauldron_top')
        D['h'] -= 3.0 * (1 - bev(sdf(m), 10))
        emit(D, 'cauldron_top', alpha=m); return
    elif face == 'bottom':
        m = vmask('cauldron_bottom'); D = CI; D['alb'] *= 0.85; D['h'] -= 3.0 * (1 - bev(sdf(m), 10)); emit(D, 'cauldron_bottom', alpha=m); return
    else:
        D = metal(1807, (0.17, 0.17, 0.19), 0.42, 230, 0.3); sc = sst(0.8, 1.8, pf(1808, 40) + 0.4 * pf(1809, 6))
        D = over(D, mat(np.array([0.42, 0.41, 0.38]), D['h'] + 0.2, 0.85, 1, 10, 20), sc * 0.15)
    emit(D, 'cauldron_' + face)
def mech():
    for f in ('bottom', 'front', 'front_on', 'side', 'top'):
        if want('smoker_' + f): smoker(f)
    for f in ('front', 'front_on', 'side', 'top'):
        if want('blast_furnace_' + f): blast(f)
    if want('dispenser_front'): emit(mouth(dec('furnace_side', 15), False, 1740), 'dispenser_front')
    if want('dispenser_front_vertical'): emit(mouth(dec('furnace_top', 15), False, 1741), 'dispenser_front_vertical')
    if want('dropper_front'): emit(mouth(dec('furnace_side', 15), True, 1742), 'dropper_front')
    if want('dropper_front_vertical'): emit(mouth(dec('furnace_top', 15), True, 1743), 'dropper_front_vertical')
    for f in ('back', 'back_on', 'front', 'side', 'top'):
        if want('observer_' + f): observer(f)
    for f in ('side', 'top', 'top_sticky', 'bottom', 'inner'):
        if want('piston_' + f): piston(f)
    for f in ('bottom', 'inner', 'side', 'top'):
        if want('cauldron_' + f): cauldron(f)

if __name__ == '__main__':
    {'reef': reef, 'rock': rock, 'wood': woodgroup, 'work': work, 'mech': mech}[GROUP]()
