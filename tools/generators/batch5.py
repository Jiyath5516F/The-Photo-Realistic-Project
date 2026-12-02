"""Batch 5: interesting blocks (labPBR, seamless). Resolution from VN.
Usage: python3 batch5.py OUT group [names...]
groups: copper nether ice crystal pumpkin misc"""
import os, sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scanlib import *
import common
import batch2 as b2
import batch3 as b3
OUT, GROUP = sys.argv[1], sys.argv[2]; ONLY = set(sys.argv[3:])
want = lambda n: not ONLY or n in ONLY
yy, xx = (np.mgrid[0:N, 0:N].astype(np.float32) + 0.5)
pf, recolor, saveit = b2.pf, b2.recolor, b2.saveit
REPO = os.path.join(common.DL, 'repo4k')

def put(alb, h, r, ao, name, f0=10.0, por=0.0, sss=0.0, emis=None, alpha=None):
    m = finish(np.clip(alb, 0, 1), h, np.clip(r, 0.02, 1), ao, f0=f0, por=por, sss=sss, alpha=alpha, emis=emis); save(m, OUT, name)
def decode(name):
    """Read a labPBR texture set from the repo (4K) back into albedo, height (mm), smoothness, f0, ao."""
    a = np.asarray(Image.open(f'{REPO}/{name}.png').convert('RGB'), np.float32) / 255
    n = np.asarray(Image.open(f'{REPO}/{name}_n.png'), np.float32); s = np.asarray(Image.open(f'{REPO}/{name}_s.png'), np.float32)
    h = (n[..., 3] - 255) * (250 / 255) / 2.0; out = dict(alb=a, h=h, r=1 - s[..., 0] / 255, f0=s[..., 1], ao=n[..., 2] / 255)
    if a.shape[0] != N:
        for k, v in list(out.items()): out[k] = resize(v[..., None], N)[..., 0] if v.ndim == 2 else resize(v, N)
    return out
def voronoi(seed, cell_mm, jitter=1.0):
    """Periodic Voronoi: nearest/second distance (mm), cell id."""
    rng = np.random.default_rng(seed); n = max(4, int((1000 / cell_mm) ** 2)); P = rng.random((n, 2)) * N
    T = np.concatenate([P + np.array([dx, dy]) * N for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    d, i = cKDTree(T).query(np.stack([xx.ravel(), yy.ravel()], -1), k=2, workers=4)
    d1, d2 = (d[:, 0] * MMP).reshape(N, N), (d[:, 1] * MMP).reshape(N, N); return d1, d2, (i[:, 0] % n).reshape(N, N), n, rng
def edge_mm(d1, d2): return (d2 - d1) / 2                                      # distance to the cell border
def rock(name, tint, depth=6.0, hp=80, size=4096, ox=0, oy=0):
    T = tile(load(name), ox, oy, size) if size < 4096 else tile(load(name), 0, 0, 4096)
    return dict(alb=recolor(T[..., :3], tint), h=height_mm(T[..., 4], depth, hp), r=T[..., 3].copy(), ao=T[..., 5].copy())

# ================================================================== COPPER: oxidation stages and cut copper
def patina(C, stage, seed):
    """stage 0 bare, 1 exposed, 2 weathered, 3 oxidized. Verdigris grows from the hollows and runs down in streaks."""
    if stage == 0: return C
    cav = sst(0.0, -1.2, C['h'] - ndi.gaussian_filter(C['h'], 6 / MMP, mode='wrap'))
    nz = pf(seed, 40) + 0.6 * pf(seed + 1, 9) + 0.35 * pf(seed + 2, 2.5); drip = pf(seed + 3, 6, 0.15, 4.0)
    th = {1: 1.9, 2: 0.45, 3: -1.4}[stage]
    m = sst(th - 0.25, th + 0.25, nz + 0.9 * cav + 0.45 * drip)
    tarn = {1: 0.55, 2: 0.8, 3: 1.0}[stage]                                      # the bare metal darkens to brown first
    met = C['alb'] * (1 - tarn * np.array([0.30, 0.50, 0.58]))
    tone = pf(seed + 4, 15)[..., None]
    pat = np.array([0.36, 0.60, 0.52]) * (1 + 0.10 * tone) * (1 + 0.08 * pf(seed + 5, 1.2)[..., None] + 0.06 * pf(seed + 7, 6)[..., None])
    pat = pat * (1 - 0.3 * sst(0, 1.5, tone)) + np.array([0.52, 0.72, 0.62]) * 0.3 * sst(0, 1.5, tone)
    out = dict(C); m3 = m[..., None]
    out['alb'] = met * (1 - m3) + pat * m3
    out['h'] = C['h'] + m * (0.3 + 0.12 * pf(seed + 6, 1.0))
    out['r'] = np.clip(C['r'] + tarn * 0.12, 0, 1) * (1 - m) + 0.88 * m
    out['f0'] = np.where(m > 0.5, 10.0, 255.0); out['por'] = np.where(m > 0.5, 20.0, 0.0)
    return out
def cut(C):
    """Four plates (2 x 2) cut from the copper block, with bevelled, recessed seams."""
    alb = np.zeros_like(C['alb']); h = np.zeros_like(C['h']); r = np.zeros_like(C['r']); h2 = N // 2
    for k, (oy, ox) in enumerate(((0, 0), (0, h2), (h2, 0), (h2, h2))):
        sh = (N // 3 * (k + 1), N // 5 * (k + 2)); sl = (slice(oy, oy + h2), slice(ox, ox + h2))
        alb[sl] = np.roll(C['alb'], sh, (0, 1))[sl] * (1 + 0.04 * (k - 1.5)); h[sl] = np.roll(C['h'], sh, (0, 1))[sl]; r[sl] = np.roll(C['r'], sh, (0, 1))[sl]
    d = np.minimum(np.minimum(xx % h2, h2 - xx % h2), np.minimum(yy % h2, h2 - yy % h2)) * MMP
    bev = 1 - np.sqrt(np.clip(1 - (1 - np.clip(d / 5.0, 0, 1)) ** 2, 0, 1))
    return dict(alb=alb * (1 - 0.25 * sst(2.5, 0, d))[..., None], h=0.6 * h - 3.0 * bev - 1.0 * sst(1.5, 0, d), r=np.clip(r + 0.15 * sst(2, 0, d), 0, 1),
                f0=np.full((N, N), 255.0), ao=C['ao'], por=np.zeros((N, N)))
def copper():
    B = decode('copper_block'); B['por'] = np.zeros((N, N))
    for stage, pre in ((1, 'exposed_'), (2, 'weathered_'), (3, 'oxidized_')):
        if want(pre + 'copper'):
            P = patina(B, stage, 500 + stage); put(P['alb'], P['h'], P['r'], P['ao'], pre + 'copper', f0=P['f0'], por=P['por'])
    Cc = cut(B)
    for stage, pre in ((0, ''), (1, 'exposed_'), (2, 'weathered_'), (3, 'oxidized_')):
        if want(pre + 'cut_copper'):
            P = patina(Cc, stage, 600 + stage); put(P['alb'], P['h'], P['r'], P['ao'], pre + 'cut_copper', f0=P['f0'], por=P['por'])

# ================================================================== NETHER
def crystals(seed, cell_mm, base_cols, gap_col, gap_mm=1.2, depth=6.0):
    d1, d2, cid, n, rng = voronoi(seed, cell_mm); e = edge_mm(d1, d2)
    col = np.asarray(base_cols, np.float32)[rng.integers(0, len(base_cols), n)][cid] * rng.uniform(0.8, 1.15, n)[cid][..., None]
    ang = rng.uniform(0, 2 * np.pi, n)[cid]; sl = rng.uniform(0.05, 0.35, n)[cid]
    facet = depth * np.clip(e / (cell_mm * 0.35), 0, 1) ** 0.7 + sl * ((xx * np.cos(ang) + yy * np.sin(ang)) * MMP % 40 - 20) * 0.1
    gap = sst(gap_mm, 0, e) * (0.45 + 0.55 * sst(-1, 1, pf(seed + 50, 10)))
    alb = col * (1 - gap[..., None]) + np.asarray(gap_col) * gap[..., None]
    return alb, facet - 2 * gap, gap, cid, n, rng, e
def nether():
    if want('netherrack'):
        R = rock('rock_05', (0.40, 0.13, 0.12), 7.0); pores = sst(1.6, 2.2, -pf(701, 1.5) + 0.4 * pf(702, 8))
        put(R['alb'] * (1 - 0.6 * pores[..., None]), R['h'] - 2.5 * pores, R['r'], R['ao'], 'netherrack', por=30)
    if want('nether_bricks'):
        R = rock('rock_05', (0.20, 0.08, 0.09), 5.0)
        b3.savem(b3.masonry((R['alb'], R['h'], R['r'], R['ao']), 5, 3, 5.0, 3.0, (0.09, 0.04, 0.045), 703, depth=4.5, tone_var=(0.8, 1.15)), 'nether_bricks')
    if want('magma'):
        T = tile(load('mud_cracked_dry_03'), 0, 0, 4096); hh = height_mm(T[..., 4], 8.0, 120)
        crack = sst(-5.2, -7.5, hh); glow = np.clip(sst(-4.0, -7.5, hh) + 0.25 * sst(0.5, 2.0, pf(704, 30)) * sst(-2.5, -5, hh), 0, 1)
        crust = recolor(T[..., :3], (0.10, 0.065, 0.055)); hot = np.array([1.0, 0.42, 0.08]) * (0.75 + 0.25 * pf(705, 4)[..., None])
        alb = crust * (1 - glow[..., None]) + hot * glow[..., None]; alb = alb + np.array([0.35, 0.06, 0.02]) * sst(-2.5, -5.0, hh)[..., None] * (1 - glow[..., None])
        put(alb, hh, np.where(glow > 0.5, 0.35, 0.85), T[..., 5], 'magma', por=np.where(glow > 0.5, 0, 25), emis=np.clip(glow * 0.95 + 0.25 * crack, 0, 1))
    if want('glowstone'):
        alb, h, gap, cid, n, rng, e = crystals(706, 55, [(1.0, 0.86, 0.50), (0.98, 0.76, 0.36), (1.0, 0.93, 0.68), (0.92, 0.66, 0.28)], (0.22, 0.15, 0.08), 1.6, 9.0)
        alb = alb * (1 + 0.1 * pf(707, 3))[..., None]; em = (1 - gap) * rng.uniform(0.55, 1.0, n)[cid] * (0.7 + 0.3 * sst(0, 8, e))
        put(alb, h + 0.6 * pf(708, 2), np.where(gap > 0.5, 0.9, 0.3), np.ones((N, N)), 'glowstone', f0=11, sss=np.where(gap < 0.5, 0.5, 0), emis=em)
    for nm, seed in (('quartz_block_side', 711), ('quartz_block_top', 712), ('quartz_block_bottom', 713)):
        if want(nm):
            T = tile(load('marble_01'), 300 + 700 * (seed - 711), 300, 1400, m=200); a = T[..., :3]; m_ = a.mean(-1, keepdims=True)
            alb = np.clip(0.90 + (a - m_) * 0.35, 0, 1) * np.array([1.0, 0.985, 0.96])
            b3.polished(dict(alb=alb, h=height_mm(T[..., 4], 2.0), r=T[..., 3], ao=T[..., 5]), nm, seed, contrast=1.0 if nm.endswith('side') else 0.8)
    if want('soul_sand'):
        G = b3.ground_scan('red_sand', 800, 800, 1365, 4.0, recolor_to=(0.30, 0.23, 0.18)); h = G['h'].copy(); alb = G['alb'].copy()
        rng = np.random.default_rng(714)
        for fx, fy, s in ((0.27, 0.30, 1.0), (0.72, 0.62, 0.85), (0.35, 0.80, 0.7)):                 # faint faces pressed into the sand
            s *= 0.11 * N; cx, cy = fx * N, fy * N
            q = lambda ex, ey, rx, ry: np.clip(1 - (((xx - cx - ex * s) / (rx * s)) ** 2 + ((yy - cy - ey * s) / (ry * s)) ** 2), 0, 1)
            face = np.maximum.reduce([q(-0.45, -0.2, 0.28, 0.34), q(0.45, -0.2, 0.28, 0.34), q(0, 0.55, 0.42, 0.22)]) ** 0.5
            face = ndi.gaussian_filter(face, 4 * K) * (0.6 + 0.4 * sst(-1, 1, pf(721, 4))); h -= 3.0 * face; alb = alb * (1 - 0.22 * face[..., None])
        put(alb, h, G['r'], G['ao'], 'soul_sand', por=64)
    if want('basalt_side'):
        R = {k: np.ascontiguousarray(np.rot90(v)) for k, v in rock('dark_rock', (0.27, 0.27, 0.28), 6.0, 150).items()}; g = np.sin(xx / N * 2 * np.pi * 5 + 1.2 * pf(715, 120, 0.1, 1.0)) * 0.5 + 0.5
        put(R['alb'] * (0.85 + 0.15 * g[..., None]), R['h'] * 0.6 + 4.0 * g + 1.5 * pf(716, 3, 0.15, 1.0), R['r'], R['ao'], 'basalt_side', por=10)
    if want('basalt_top'):
        R = rock('dark_rock', (0.25, 0.25, 0.26), 6.0, 150, 2048, 600, 600); ang = np.arctan2(yy - N / 2, xx - N / 2)
        hexr = np.cos(np.pi / 6) / np.cos((ang % (np.pi / 3)) - np.pi / 6) * 0.47 * N; rr = np.hypot(xx - N / 2, yy - N / 2)
        joint = sst(14, 0, np.abs(rr - hexr) * MMP) ; outer = rr > hexr
        alb = R['alb'] * (1 - 0.5 * joint[..., None]) * np.where(outer[..., None], 0.85, 1.0)
        put(alb, R['h'] * 0.8 - 8 * joint - 3 * outer, R['r'], R['ao'], 'basalt_top', por=10)
    if want('crying_obsidian'):
        O = decode('obsidian'); rng = np.random.default_rng(717); tear = np.zeros((N, N))
        for _ in range(26):
            px, py = rng.uniform(0, N, 2); L = rng.uniform(40, 220) / MMP; w = rng.uniform(2.0, 4.5) / MMP
            dx = (xx - px + N / 2) % N - N / 2; dy = (yy - py + N / 2) % N - N / 2
            run = sst(w, 0.3 * w, np.abs(dx + 3 * K * np.sin(dy / (30 * K)))) * (dy > 0) * (dy < L) * np.clip(1 - dy / L, 0, 1) ** 0.4
            bead = np.clip(1 - (dx ** 2 + (dy - L * 0.98) ** 2) / (w * 1.8) ** 2, 0, 1) ** 0.5
            tear = np.maximum(tear, np.maximum(run * 0.85, bead))
        pool = sst(0.8, 1.6, pf(718, 25)) * sst(-0.4, -1.5, O['h'] - ndi.gaussian_filter(O['h'], 4 / MMP, mode='wrap'))
        g = np.maximum(tear, pool); col = np.array([0.55, 0.14, 0.95])
        put(O['alb'] * (1 - g[..., None]) + col * g[..., None], O['h'] + 1.2 * g, O['r'] * (1 - g) + 0.04 * g, O['ao'], 'crying_obsidian', f0=np.where(g > 0.5, 6, 11), emis=g * 0.9)
    if want('shroomlight'):
        R = rock('coral_ground_02', (0.92, 0.50, 0.20), 8.0, 80, 2048, 700, 700)
        spots = sst(1.1, 1.8, pf(719, 14) + 0.5 * pf(720, 3)); alb = R['alb'] * (1 - spots[..., None]) + np.array([1.0, 0.85, 0.45]) * spots[..., None]
        put(alb, R['h'] + 2 * spots, np.clip(R['r'] * 0.9, 0.4, 1), R['ao'], 'shroomlight', sss=0.6, por=40, emis=np.clip(0.3 + 0.7 * spots, 0, 1))

# ================================================================== ICE AND CRYSTALS
def save_translucent(name, alpha):
    """Rewrite <name>.png with a smooth alpha (ice is a translucent block, not a cut-out)."""
    p = os.path.join(OUT, str(N), 'assets/minecraft/textures/block', name + '.png'); C = np.asarray(Image.open(p).convert('RGB'))
    Image.fromarray(np.dstack([C, np.clip(np.round(alpha * 255), 1, 255).astype(np.uint8)]), 'RGBA').save(p)
def ice_body(seed, col, frac_cell, bubbles, frac_strength, cloud):
    d1, d2, cid, n, rng = voronoi(seed, frac_cell); e = edge_mm(d1, d2)
    frac = sst(1.2, 0, e) * rng.uniform(0.2, 1.0, n)[cid] * frac_strength
    d1b, d2b, _, _, _ = voronoi(seed + 1, frac_cell * 0.4); frac = np.maximum(frac, sst(0.8, 0, edge_mm(d1b, d2b)) * 0.35 * frac_strength * sst(0.5, 1.5, pf(seed + 2, 40)))
    bub = np.zeros((N, N)); rr = np.random.default_rng(seed + 3)
    for _ in range(bubbles):
        px, py = rr.uniform(0, N, 2); rad = rr.uniform(0.6, 2.5) / MMP
        if rad < 2: continue
        sl = (slice(max(int(py - rad - 2), 0), min(int(py + rad + 2), N)), slice(max(int(px - rad - 2), 0), min(int(px + rad + 2), N)))
        d = np.hypot(xx[sl] - px, yy[sl] - py) / rad; bub[sl] = np.maximum(bub[sl], sst(1.0, 0.75, d) * (0.4 + 0.6 * sst(0.6, 1.0, d)))
    cl = sst(-0.5, 1.5, pf(seed + 4, 60)) * cloud
    alb = np.asarray(col) * (0.96 + 0.04 * pf(seed + 5, 60))[..., None]
    white = np.clip(np.maximum(frac, bub) + cl * 0.35, 0, 1)
    alb = alb * (1 - white[..., None]) + np.array([0.90, 0.95, 1.0]) * white[..., None]
    h = 0.6 * pf(seed + 6, 80) + 0.25 * pf(seed + 7, 8) - 0.5 * frac
    return alb, h, white
def icecrystal():
    if want('ice'):
        alb, h, w = ice_body(801, (0.58, 0.74, 0.95), 220, 900, 0.8, 0.15)
        put(alb, h, 0.04 + 0.2 * w, np.ones((N, N)), 'ice', f0=5, sss=0.6); save_translucent('ice', 0.62 + 0.33 * w)
    if want('packed_ice'):
        alb, h, w = ice_body(802, (0.62, 0.76, 0.93), 120, 2600, 1.0, 0.7)
        put(alb, h, 0.12 + 0.3 * w, np.ones((N, N)), 'packed_ice', f0=5, sss=0.5)
    if want('blue_ice'):
        alb, h, w = ice_body(803, (0.36, 0.56, 0.92), 300, 300, 0.6, 0.0)
        put(alb, h, 0.03 + 0.15 * w, np.ones((N, N)), 'blue_ice', f0=5, sss=0.6)
    if want('amethyst_block') or want('budding_amethyst'):
        cols = [(0.52, 0.33, 0.74), (0.66, 0.48, 0.86), (0.42, 0.25, 0.62), (0.78, 0.64, 0.93)]
        alb, h, gap, cid, n, rng, e = crystals(804, 38, cols, (0.18, 0.10, 0.24), 0.9, 5.0)
        alb = alb * (1 + 0.08 * pf(805, 2.5))[..., None]
        if want('amethyst_block'): put(alb, h, np.where(gap > 0.5, 0.7, 0.14), np.ones((N, N)), 'amethyst_block', f0=11, sss=0.35)
        if want('budding_amethyst'):
            rr = np.random.default_rng(806); sock = np.zeros((N, N)); bud = np.zeros((N, N))
            for _ in range(7):
                px, py = rr.uniform(0, N, 2); R = rr.uniform(35, 60) / MMP
                dx = (xx - px + N / 2) % N - N / 2; dy = (yy - py + N / 2) % N - N / 2; d = np.hypot(dx, dy) / R
                sock = np.maximum(sock, sst(1.0, 0.8, d)); a_ = np.arctan2(dy, dx)
                bud = np.maximum(bud, sst(0.75, 0.2, d * (1 + 0.35 * np.cos(6 * a_ + rr.uniform(0, 6)))))
            a2 = alb * (1 - 0.7 * sock[..., None]) + np.array([0.90, 0.80, 1.0]) * bud[..., None] * 0.8
            put(a2, h - 6 * sock + 7 * bud, np.where(bud > 0.5, 0.08, np.where(gap > 0.5, 0.7, 0.14)), np.ones((N, N)), 'budding_amethyst', f0=11, sss=0.35)

# ================================================================== PUMPKINS
def pumpkin_side(seed=901):
    ribs = 5; u = xx / N * ribs + 0.04 * pf(seed, 200); f = np.abs((u % 1) - 0.5) * 2          # 0 at rib centre, 1 in the groove
    prof = np.sqrt(np.clip(1 - f ** 2.2, 0, 1)); groove = sst(0.75, 1.0, f)
    tone = 1 + 0.05 * pf(seed + 1, 30) + 0.05 * pf(seed + 2, 1.5, 0.15, 1.0)
    alb = np.array([0.86, 0.43, 0.08]) * tone[..., None] * (0.72 + 0.28 * prof)[..., None]
    alb = alb * (1 - 0.35 * groove[..., None]) + np.array([0.80, 0.58, 0.20]) * 0.35 * groove[..., None]
    speck = sst(2.1, 2.6, pf(seed + 3, 0.8)); alb = alb * (1 - 0.25 * speck[..., None]) + np.array([0.95, 0.75, 0.40]) * 0.25 * speck[..., None]
    h = 18 * prof + 0.3 * pf(seed + 4, 2, 0.2, 1.0)
    return alb, h, 0.42 - 0.08 * prof
def pumpkin():
    if want('pumpkin_side'): a, h, r = pumpkin_side(); put(a, h, r, np.ones((N, N)), 'pumpkin_side', por=8, sss=0.15)
    if want('pumpkin_top'):
        rad = np.hypot(xx - N / 2, yy - N / 2) / N; ang = np.arctan2(yy - N / 2, xx - N / 2)
        f = np.abs(((ang / (2 * np.pi) * 10 + 0.05 * pf(902, 60)) % 1) - 0.5) * 2; prof = np.sqrt(np.clip(1 - f ** 2.2, 0, 1)) * sst(0.02, 0.15, rad)
        alb = np.array([0.84, 0.42, 0.08]) * (0.7 + 0.3 * prof)[..., None] * (1 + 0.08 * pf(903, 25))[..., None]
        stem = rad < 0.055; sf = 1 + 0.15 * np.sin(ang * 14) * 0.5 + 0.08 * pf(904, 1.0)
        alb = np.where(stem[..., None], np.array([0.40, 0.42, 0.22]) * sf[..., None], alb)
        alb = alb * (1 - 0.4 * sst(0.075, 0.055, rad) * (1 - stem))[..., None]
        h = 10 * prof - 14 * sst(0.2, 0.0, rad) + np.where(stem, 30 * np.sqrt(np.clip(1 - (rad / 0.055) ** 2, 0, 1)) + 2 * np.sin(ang * 14), 0)
        put(alb, h, np.where(stem, 0.8, 0.42), np.ones((N, N)), 'pumpkin_top', por=8)
    for nm, lit in (('carved_pumpkin', False), ('jack_o_lantern', True)):
        if not want(nm): continue
        a, h, r = pumpkin_side(905); img = Image.new('L', (N, N), 0); d = ImageDraw.Draw(img); s = N / 16
        d.polygon([(3 * s, 7 * s), (5.2 * s, 3.6 * s), (7 * s, 7 * s)], fill=255); d.polygon([(9 * s, 7 * s), (10.8 * s, 3.6 * s), (13 * s, 7 * s)], fill=255)
        d.polygon([(7.4 * s, 8.6 * s), (8.0 * s, 7.6 * s), (8.6 * s, 8.6 * s)], fill=255)
        mouth = [(2.6 * s, 10 * s), (4.2 * s, 10.9 * s), (5.2 * s, 10 * s), (6.4 * s, 11.2 * s), (8 * s, 10.2 * s), (9.6 * s, 11.2 * s), (10.8 * s, 10 * s), (11.8 * s, 10.9 * s), (13.4 * s, 10 * s),
                 (12.6 * s, 12.4 * s), (11 * s, 13.4 * s), (9.8 * s, 12.6 * s), (8 * s, 13.6 * s), (6.2 * s, 12.6 * s), (5 * s, 13.4 * s), (3.4 * s, 12.4 * s)]
        d.polygon(mouth, fill=255); hole = ndi.gaussian_filter(np.asarray(img, np.float32) / 255, 1.2 * K)
        rim = np.clip(ndi.distance_transform_edt(hole > 0.5) * MMP / 9.0, 0, 1)       # the cut wall: flesh near the edge, dark (or glowing) inside
        flesh = np.array([0.95, 0.72, 0.30]); inner = np.array([1.0, 0.78, 0.30]) if lit else np.array([0.07, 0.035, 0.015])
        cut_col = flesh * (1 - rim[..., None]) + inner * rim[..., None]
        a2 = a * (1 - hole[..., None]) + cut_col * hole[..., None]; h2 = h - 22 * hole * (0.3 + 0.7 * rim)
        em = (hole * (0.4 + 0.6 * rim)) if lit else None
        put(a2, h2, np.where(hole > 0.5, 0.6, r), np.ones((N, N)), nm, por=8, emis=em)

# ================================================================== MISC
def misc():
    if want('bone_block_side'):
        g = pf(1001, 2.0, 0.08, 1.0) + 0.5 * pf(1002, 0.6, 0.12, 1.0); crack = sst(2.2, 2.8, pf(1003, 3, 0.06, 1.0))
        alb = np.array([0.86, 0.82, 0.70]) * (1 + 0.06 * g + 0.025 * pf(1004, 40))[..., None] * (1 - 0.4 * crack[..., None])
        put(alb, 0.6 * g - 1.5 * crack, 0.6 + 0.1 * g, np.ones((N, N)), 'bone_block_side', por=24)
    if want('bone_block_top'):
        R = rock('coral_fort_wall_02', (0.80, 0.76, 0.64), 8.0, 60, 2048, 400, 400); rad = np.hypot(xx - N / 2, yy - N / 2) / N
        cortex = sst(0.36, 0.40, rad) * sst(0.49, 0.46, rad); marrow = sst(0.12, 0.08, rad)
        ring = 1 + 0.04 * np.sin(rad * N * MMP / 1.5)
        alb = R['alb'] * (1 - cortex[..., None]) + np.array([0.90, 0.87, 0.77]) * ring[..., None] * cortex[..., None]
        alb = alb * (1 - marrow[..., None]) + np.array([0.55, 0.42, 0.30]) * marrow[..., None]
        outer = rad > 0.47; alb = np.where(outer[..., None], np.array([0.84, 0.80, 0.69]), alb)
        h = R['h'] * (1 - cortex) - 6 * marrow + 1.5 * cortex - 3 * sst(0.46, 0.48, rad) * sst(0.50, 0.48, rad)
        put(alb, h, np.where(cortex > 0.5, 0.45, R['r']), R['ao'], 'bone_block_top', por=30)
    for nm, wet in (('sponge', False), ('wet_sponge', True)):
        if not want(nm): continue
        rng = np.random.default_rng(1010); pore = np.zeros((N, N)); depth = np.zeros((N, N))
        for _ in range(2200):
            px, py = rng.uniform(0, N, 2); rad = rng.choice([2.0, 3.0, 4.5, 6.5, 9.0], p=[0.35, 0.3, 0.2, 0.1, 0.05]) * rng.uniform(0.8, 1.3) / MMP
            if rad < 1.5: continue
            x0, y0 = int(px - rad - 2), int(py - rad - 2); ys = (y0 + np.arange(int(2 * rad + 5))) % N; xs = (x0 + np.arange(int(2 * rad + 5))) % N
            sub = np.ix_(ys, xs); d = np.hypot(xx[0, xs][None, :] - px if False else (np.arange(len(xs))[None, :] + x0 + 0.5 - px), np.arange(len(ys))[:, None] + y0 + 0.5 - py) / rad
            pore[sub] = np.maximum(pore[sub], sst(1.0, 0.8, d)); depth[sub] = np.maximum(depth[sub], np.sqrt(np.clip(1 - d ** 2, 0, 1)) * rad * MMP)
        fib = pf(1011, 0.5) * 0.5 + pf(1012, 3)
        base = np.array([0.55, 0.50, 0.17]) if wet else np.array([0.82, 0.72, 0.28])
        alb = base * (1 + 0.08 * fib)[..., None] * (1 - 0.6 * pore[..., None]); h = 0.6 * fib - 1.6 * depth
        put(alb, h, np.where(pore > 0.5, 0.2, 0.4) if wet else np.where(pore > 0.5, 0.95, 0.85), np.ones((N, N)), nm, por=0 if wet else 64, sss=0.3)
    if want('end_stone'):
        R = rock('coral_fort_wall_01', (0.86, 0.85, 0.62), 6.0); put(R['alb'], R['h'], R['r'], R['ao'], 'end_stone', por=30)
    for nm in ('tnt_side', 'tnt_top', 'tnt_bottom'):
        if want(nm): tnt(nm)
    for nm, on in (('redstone_lamp', False), ('redstone_lamp_on', True)):
        if want(nm): lamp(nm, on)
def paper(seed):
    return 1 + 0.05 * pf(seed, 0.8) + 0.04 * pf(seed + 1, 6) + 0.03 * pf(seed + 2, 2.5, 1.0, 0.1)
def tnt(nm):
    red = np.array([0.72, 0.10, 0.08])
    if nm == 'tnt_side':
        k = 4; u = (xx / N * k) % 1; cyl = np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1))
        alb = red * paper(1101)[..., None] * (0.55 + 0.45 * cyl)[..., None]; h = 30 * cyl
        band = (yy > 0.34 * N) & (yy < 0.66 * N); bandf = ndi.gaussian_filter(band.astype(np.float32), 1.0 * K)
        wr = 0.5 * pf(1102, 12, 1.0, 0.3)
        bcol = np.array([0.90, 0.88, 0.82]) * paper(1103)[..., None] * (0.80 + 0.20 * cyl)[..., None]
        img = Image.new('L', (N, N), 0); dr = ImageDraw.Draw(img)
        font = ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf', int(0.22 * N))
        bb = dr.textbbox((0, 0), 'TNT', font=font); tw, th = bb[2] - bb[0], bb[3] - bb[1]
        dr.text(((N - tw) / 2 - bb[0], (N - th) / 2 - bb[1]), 'TNT', font=font, fill=255)
        ink = ndi.gaussian_filter(np.asarray(img, np.float32) / 255, 0.6 * K) * (0.85 + 0.15 * sst(-1, 1, pf(1104, 1.5)))
        bcol = bcol * (1 - ink[..., None]) + np.array([0.08, 0.08, 0.09]) * ink[..., None]
        alb = alb * (1 - bandf[..., None]) + bcol * bandf[..., None]; h = h * (1 - bandf) + (31 + 30 * cyl * 0.05 + wr) * bandf
        put(alb, h, np.where(bandf > 0.5, 0.75, 0.6), np.ones((N, N)), 'tnt_side', por=30)
    else:
        k = 4; cx = (np.floor(xx / N * k) + 0.5) * N / k; cy = (np.floor(yy / N * k) + 0.5) * N / k
        rad = np.hypot(xx - cx, yy - cy) / (N / k) * 2                                    # 1 at the tube edge
        core = rad < 0.55; tube = rad < 0.97; rings = 1 + 0.06 * np.sin(rad * 60)
        alb = np.where(tube[..., None], red * rings[..., None] * paper(1105)[..., None], np.array([0.05, 0.03, 0.03]))
        powder = np.array([0.55, 0.50, 0.44]) * (1 + 0.15 * pf(1106, 0.7))[..., None]
        alb = np.where(core[..., None], powder, alb); h = np.where(tube, 2 - 3 * core + 0.4 * pf(1107, 0.7), -12)
        r = np.where(core, 0.9, 0.65)
        if nm == 'tnt_top':                                                              # fuse in the middle
            fr = np.hypot(xx - N / 2, yy - N / 2) * MMP; fuse = fr < 11; twist = 0.5 + 0.5 * np.sin(np.arctan2(yy - N / 2, xx - N / 2) * 3 + fr * 0.8)
            alb = np.where(fuse[..., None], np.array([0.10, 0.09, 0.08]) * (0.7 + 0.6 * twist)[..., None], alb); h = np.where(fuse, 14 * np.sqrt(np.clip(1 - (fr / 11) ** 2, 0, 1)) + 1.5 * twist, h)
        put(alb, h, r, np.ones((N, N)), nm, por=40)
def lamp(nm, on):
    alb, h, gap, cid, n, rng, e = crystals(1201, 45, [(1.0, 0.86, 0.50), (0.98, 0.76, 0.36), (1.0, 0.92, 0.65)], (0.25, 0.16, 0.08), 1.4, 5.0)
    if not on: alb = alb * np.array([0.55, 0.45, 0.35])
    frost = 0.9 + 0.1 * pf(1202, 1.0)
    u, v = (xx / N - 0.5), (yy / N - 0.5); dia = (np.abs(u) + np.abs(v)); diag = np.minimum(np.abs(u - v), np.abs(u + v)) / np.sqrt(2)
    border = np.minimum(np.minimum(xx, N - xx), np.minimum(yy, N - yy)) * MMP
    frame = (border < 55) | (np.abs(dia - 0.5) < 0.03) | (diag < 0.025) | (dia < 0.06)
    frame = ndi.gaussian_filter(frame.astype(np.float32), 1.5 * K)
    fcol = np.array([0.36, 0.22, 0.15]) * (1 + 0.08 * pf(1203, 3))[..., None]
    a2 = (alb * frost[..., None]) * (1 - frame[..., None]) + fcol * frame[..., None]
    hh = h * 0.3 * (1 - frame) - 6 * (1 - frame) + 3 * frame
    em = (1 - frame) * (1 - gap) * (0.75 + 0.25 * rng.uniform(0, 1, n)[cid]) if on else None
    put(a2, hh, np.where(frame > 0.5, 0.45, 0.12), np.ones((N, N)), nm, f0=np.where(frame > 0.5, 255.0, 11.0), sss=np.where(frame > 0.5, 0, 0.4), emis=em)

if __name__ == '__main__':
    {'copper': copper, 'nether': nether, 'ice': icecrystal, 'pumpkin': pumpkin, 'misc': misc}[GROUP]()
