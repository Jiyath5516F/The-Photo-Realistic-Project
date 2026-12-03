"""Batch 7: 100 textures. 16 concrete powders; nether woods, nylium, wart blocks and bricks; prismarine, sea lantern, purpur,
end stone bricks, quartz bricks and pillar; polished basalt, blackstone and tuff, lodestone, cinnabar, sulfur, resin, ancient
debris, netherite; pale oak, poplar and bamboo sets; mushroom blocks, mycelium, pale moss, powder snow, slime, honey, dried
kelp, sculk, snowy grass side. labPBR, seamless. Resolution from VN.
Usage: python3 batch7.py OUT group [names...]   groups: powder nether ocean stone wood misc"""
import os, sys, json, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scanlib import *
import common
import batch2 as b2
import batch3 as b3
import batch5 as b5
OUT, GROUP = sys.argv[1], sys.argv[2]; ONLY = set(sys.argv[3:])
want = lambda n: not ONLY or n in ONLY
yy, xx = (np.mgrid[0:N, 0:N].astype(np.float32) + 0.5)
pf, recolor, saveit = b2.pf, b2.recolor, b2.saveit
VC = json.load(open(os.path.join(common.DL, 'vcol.json')))          # average colour of each vanilla texture: the target hue
DYES = ['white', 'orange', 'magenta', 'light_blue', 'yellow', 'lime', 'pink', 'gray', 'light_gray', 'cyan', 'purple', 'blue', 'brown', 'green', 'red', 'black']
ONE = np.ones((N, N), np.float32)
def put(alb, h, r, ao, name, f0=10.0, por=0.0, sss=0.0, emis=None):
    m = finish(np.clip(alb, 0, 1), h, np.clip(r, 0.02, 1), ao, f0=f0, por=por, sss=sss, emis=emis); save(m, OUT, name)
def vc(name, k=1.0):
    """Vanilla average colour, optionally scaled (vanilla art is often darker or more saturated than the real material)."""
    return tuple(np.clip(np.asarray(VC[name]) * k, 0, 1))
def mix(a, b, m): m = np.asarray(m)[..., None] if np.ndim(m) == 2 else m; return a * (1 - m) + np.asarray(b) * m
def cheb():                                                          # distance to the nearest block edge, mm
    return np.minimum(np.minimum(xx, N - xx), np.minimum(yy, N - yy)) * MMP
def ring_mm(): return np.maximum(np.abs(xx - N / 2), np.abs(yy - N / 2)) * MMP   # square "radius" from the centre, mm
def rk(name, tint, depth, hp=80, ox=0, oy=0, size=4096, k=1.0):
    T = b3.sq_tile(name, ox, oy, size) if size < 4096 else tile(load(name), 0, 0, 4096)
    a = recolor(T[..., :3], tint); lum = a.mean(-1, keepdims=True); a = lum + (a - lum) * k
    return dict(alb=a, h=height_mm(T[..., 4], depth, hp), r=T[..., 3].copy(), ao=T[..., 5].copy())
def tup(D): return (D['alb'], D['h'], D['r'], D['ao'])
def ridge(seed, feat, ax=1.0, ay=1.0, w=0.08):
    """Thin connected lines (veins, cracks): where a noise field crosses zero."""
    return sst(w, 0.0, np.abs(pf(seed, feat, ax, ay)) / 3.0)
def band(D, top, band_mm, name, por_top, sss_top=0.0, seed=1, drip=0.0, wav=0.25):
    """Side of a block whose top layer (nylium, mycelium, snow) wraps over the top edge of the base material D.
    The edge depends on x only, so nothing floats loose below it; `drip` lets narrow tongues hang down."""
    row = lambda a: a[:1, :]
    cap = (band_mm * (1 + wav * row(pf(seed, 30))) + drip * band_mm * row(sst(1.0, 2.2, pf(seed + 1, 8)))) / MMP
    capm = sst(cap + 2 * K, cap - 2 * K, yy); shadow = np.exp(-np.maximum(yy - cap, 0) / (60 * K))
    alb = D['alb'] * (1 - 0.35 * shadow * (yy > cap))[..., None]
    alb = alb * (1 - capm[..., None]) + top['alb'] * capm[..., None]
    h = D['h'] * (1 - capm) + (top['h'] + 4.0) * capm; r = D['r'] * (1 - capm) + top['r'] * capm
    put(alb, h, r, D['ao'], name, por=np.where(capm > 0.5, por_top, D.get('por', 40)), sss=np.where(capm > 0.5, sss_top, 0))
def contrast(c, k):
    l = c.mean(-1, keepdims=True); return np.clip(l.mean() + (l - l.mean()) * k + (c - l), 0, 1)
def translucent(name, alpha): b5.save_translucent(name, alpha)

# ================================================================== CONCRETE POWDER (16 colours)
def powder():
    T = tile(load('dense_sand'), 0, 0, 4096)
    for i, c in enumerate(DYES):
        nm = f'{c}_concrete_powder'
        if not want(nm): continue
        A = np.roll(T, (int(N * 0.29 * i) % N, int(N * 0.53 * i) % N), (0, 1)); lum = A[..., :3].mean(-1); lum = lum / lum.mean()
        k = 0.45 if c not in ('black', 'white') else 0.3
        clump = pf(800 + i, 9) + 0.5 * pf(820 + i, 2.5)                          # soft lumps where the powder has caked
        tgt = srgb2lin(np.asarray(VC[nm], np.float32))
        col = lin2srgb(np.clip(tgt * (1 + k * (lum - 1))[..., None] * (1 + 0.05 * clump)[..., None], 0, 1))
        grit = sst(2.3, 2.8, pf(840 + i, 0.35))                                   # unmixed specks: sand and cement grains
        col = mix(col, np.array([0.80, 0.78, 0.74]) if c not in ('white', 'light_gray') else np.array([0.55, 0.54, 0.52]), 0.45 * grit)
        put(col, height_mm(A[..., 4], 2.2, 60) + 0.6 * clump, np.clip(0.9 + 0.05 * (A[..., 3] - A[..., 3].mean()), 0.8, 1), A[..., 5] * 0.6 + 0.4, nm, por=64)

# ================================================================== NETHER
def fungal_stem(seed, base, vein, vein_k=1.0):
    """Hyphal stem of a huge nether fungus: long fibres, furrows and a raised network of coloured veins."""
    f1 = pf(seed, 4, 0.3, 3.0); f2 = pf(seed + 1, 14, 0.3, 3.0); f3 = pf(seed + 2, 50, 0.6, 2.0)
    v = np.maximum(ridge(seed + 3, 45, 0.35, 3.0, 0.035), 0.6 * ridge(seed + 4, 20, 0.5, 2.0, 0.03)) * (0.55 + 0.45 * sst(-1, 1, pf(seed + 5, 80)))
    v = np.clip(v * vein_k, 0, 1)
    alb = np.asarray(base) * (1 + 0.06 * f1 + 0.10 * f2 + 0.08 * f3)[..., None]
    alb = mix(alb, np.asarray(vein) * (0.85 + 0.15 * pf(seed + 6, 3))[..., None], v)
    h = 0.6 * f1 + 2.2 * f2 + 3.0 * f3 + 1.4 * v
    return dict(alb=alb, h=h, r=np.clip(0.62 - 0.12 * v + 0.05 * f1, 0.3, 0.9), ao=ONE, v=v)
def fungal_flesh(seed, col):
    f1 = pf(seed, 1.5, 0.25, 6.0); f2 = pf(seed + 1, 9, 0.3, 3.0)
    alb = np.asarray(col) * (1 + 0.08 * f1 + 0.10 * f2)[..., None]
    return dict(alb=alb, h=0.35 * f1 + 0.9 * f2, r=np.clip(0.45 + 0.06 * f2, 0.3, 0.7), ao=ONE)
def stem_top(seed, flesh_col, S):
    """Cut end of a stem: flesh rings inside, the stem's own skin around the edge."""
    a, h, r, p = b2.end_grain(seed, 'bark_platanus', flesh_col, False)
    yy_, xx_ = (np.mgrid[0:N, 0:N] + 0.5) / N - 0.5; rho = (np.abs(xx_) ** 4.5 + np.abs(yy_) ** 4.5) ** (1 / 4.5)
    if S is not None:
        bm = sst(0.452, 0.458, rho + 0.004 * pf(seed + 9, 40))
        a = a * (1 - bm[..., None]) + S['alb'] * bm[..., None]
        h = h * (1 - bm) + (2.0 + S['h']) * bm; r = r * (1 - bm) + S['r'] * bm
    return a, h, r, p
def netherrack():
    R = rk('rock_05', (0.40, 0.13, 0.12), 7.0); pores = sst(1.6, 2.2, -pf(701, 1.5) + 0.4 * pf(702, 8))
    return dict(alb=R['alb'] * (1 - 0.6 * pores[..., None]), h=R['h'] - 2.5 * pores, r=R['r'], ao=R['ao'], por=30)
def nylium(seed, col):
    fz = pf(seed + 7, 0.5); fz2 = pf(seed + 8, 2.5); det = np.clip(1 + 0.22 * fz + 0.2 * fz2, 0.5, 1.6)
    fung = np.asarray(col) * (0.85 + 0.3 * sst(-1.5, 1.5, pf(seed, 60)))[..., None] * det[..., None]
    D = netherrack(); cov = sst(-1.3, -0.5, pf(seed + 1, 35) + 0.5 * pf(seed + 2, 7))
    alb = D['alb'] * (1 - cov[..., None]) + fung * cov[..., None]
    h = D['h'] * (1 - cov) + (1.0 * fz2 + 0.4 * fz + 1.5 * pf(seed + 9, 12)) * cov
    return dict(alb=alb, h=h, r=D['r'] * (1 - cov) + 0.85 * cov, ao=D['ao'], cov=cov), D
def wart(seed, col):
    R = rk('coral_ground_02', col, 8.0, 80, 700 + 200 * (seed % 2), 700, 2048)
    lumps = pf(seed, 18) + 0.5 * pf(seed + 1, 5); alb = R['alb'] * (0.9 + 0.12 * sst(-1.5, 1.5, lumps))[..., None]
    return alb, R['h'] + 3.0 * lumps, np.clip(R['r'] * 0.75, 0.35, 0.8), R['ao']
def nether():
    for w, seed, base, vein, flesh, plank in (('crimson', 850, (0.27, 0.10, 0.16), (0.62, 0.09, 0.09), (0.52, 0.20, 0.30), 12),
                                               ('warped', 870, (0.20, 0.13, 0.22), (0.10, 0.52, 0.48), (0.21, 0.50, 0.47), 13)):
        S = None
        if want(f'{w}_stem') or want(f'{w}_stem_top'): S = fungal_stem(seed, base, vein)
        if want(f'{w}_stem'): put(S['alb'], S['h'], S['r'], S['ao'], f'{w}_stem', por=20, sss=0.15)
        if want(f'{w}_stem_top'):
            a, h, r, p = stem_top(seed + 1, flesh, S); put(a, h, r, ONE, f'{w}_stem_top', por=p, sss=0.2)
        if want(f'stripped_{w}_stem'):
            F = fungal_flesh(seed + 2, flesh); put(F['alb'], F['h'], F['r'], F['ao'], f'stripped_{w}_stem', por=10, sss=0.35)
        if want(f'stripped_{w}_stem_top'):
            a, h, r, p = stem_top(seed + 3, flesh, fungal_flesh(seed + 4, tuple(np.asarray(flesh) * 0.8))); put(a, h, r, ONE, f'stripped_{w}_stem_top', por=p, sss=0.3)
        if want(f'{w}_planks'):
            import planks
            t = planks.planks_tile(plank, seed=2000 + plank); t = t if t.shape[0] == N else resize(t, N)
            saveit(contrast(recolor(t[..., :3], vc(f'{w}_planks', 0.95)), 1.8), t[..., 4], t[..., 3], t[..., 5], f'{w}_planks', por=12)
        if want(f'{w}_nylium') or want(f'{w}_nylium_side'):
            T, D = nylium(seed + 5, vc(f'{w}_nylium', 1.05 if w == 'crimson' else 1.0))
            if want(f'{w}_nylium'): put(T['alb'], T['h'], T['r'], T['ao'], f'{w}_nylium', por=np.where(T['cov'] > 0.5, 50, 30), sss=0.2 * T['cov'])
            if want(f'{w}_nylium_side'): band(D, T, 70, f'{w}_nylium_side', 50, 0.2, seed + 6, drip=0.6)
    if want('nether_wart_block'): a, h, r, ao = wart(880, vc('nether_wart_block', 0.95)); put(a, h, r, ao, 'nether_wart_block', por=40, sss=0.5)
    if want('warped_wart_block'): a, h, r, ao = wart(881, vc('warped_wart_block', 0.95)); put(a, h, r, ao, 'warped_wart_block', por=40, sss=0.5)
    if want('red_nether_bricks'):
        R = rk('rock_05', (0.30, 0.04, 0.05), 5.0)
        b3.savem(b3.masonry(tup(R), 5, 3, 5.0, 3.0, (0.10, 0.03, 0.03), 882, depth=4.5, tone_var=(0.8, 1.15)), 'red_nether_bricks')
    if want('cracked_nether_bricks'):                                   # the same layout and seed as nether_bricks, then cracked
        R = b5.rock('rock_05', (0.20, 0.08, 0.09), 5.0)
        M = b3.masonry((R['alb'], R['h'], R['r'], R['ao']), 5, 3, 5.0, 3.0, (0.09, 0.04, 0.045), 703, depth=4.5, tone_var=(0.8, 1.15))
        b3.savem(b3.crack_cells(M, 883, 0.6, 1.3), 'cracked_nether_bricks')

# ================================================================== OCEAN, END, QUARTZ
def prism_base(seed, col, k=1.0):
    R = rk('marble_rock_01', col, 3.0, 120); L = R['alb'].mean(-1, keepdims=True) / R['alb'].mean()   # luminance only: no pink from the marble
    R['alb'] = np.asarray(col) * (1 + 0.6 * (L - 1))
    d1, d2, cid, n, rng = b5.voronoi(seed, 45); e = b5.edge_mm(d1, d2)
    hue = rng.uniform(-1, 1, n)[cid]; shift = np.stack([-0.04 * hue, 0.05 * hue, 0.03 * hue], -1) * k
    alb = R['alb'] * (1 + shift * 4) * rng.uniform(0.88, 1.1, n)[cid][..., None]
    vein = sst(1.0, 0.0, e) * (0.5 + 0.5 * sst(-1, 1, pf(seed + 1, 20)))
    alb = alb * (1 - 0.15 * vein[..., None])
    return dict(alb=alb, h=R['h'] - 0.6 * vein, r=np.clip(R['r'] * 0.8, 0.3, 0.8), ao=R['ao'])
def quartz():
    T = tile(load('marble_01'), 300, 1000, 1400, m=200); a = T[..., :3]; m_ = a.mean(-1, keepdims=True)
    alb = np.clip(0.90 + (a - m_) * 0.35, 0, 1) * np.array([1.0, 0.985, 0.96])
    return dict(alb=alb, h=height_mm(T[..., 4], 2.0), r=np.clip(0.25 + 0.3 * (T[..., 3] - T[..., 3].mean()), 0.12, 0.6), ao=T[..., 5])
def pillar_side(B, n_flutes, seed, depth=5.0):
    u = (xx / N * n_flutes) % 1.0; fl = np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1))      # rounded flutes, sharp arrises
    alb = B['alb'] * (0.86 + 0.14 * fl)[..., None]
    d = cheb(); lip = sst(30, 22, np.minimum(yy, N - yy) * MMP)                        # a plain band at the top and bottom
    h = 0.2 * B['h'] + depth * fl * (1 - lip) + depth * lip
    return dict(alb=alb, h=h, r=B['r'], ao=B['ao'])
def pillar_top(B, rings_mm=(62.5, 125, 250)):
    rr = ring_mm(); h = 0.15 * B['h'].copy(); alb = B['alb'].copy()
    for i, r0 in enumerate(rings_mm):
        g = sst(6, 0, np.abs(rr - (500 - r0))); h -= 3.0 * g; alb *= (1 - 0.18 * g)[..., None]
    h -= 2.0 * sst(30, 0, 500 - rr)
    return dict(alb=alb, h=h, r=B['r'], ao=B['ao'])
def ocean():
    if want('prismarine'): P = prism_base(900, vc('prismarine')); put(P['alb'], P['h'], P['r'], P['ao'], 'prismarine', por=12)
    if want('prismarine_bricks'):
        P = prism_base(901, vc('prismarine_bricks')); P['h'] *= 0.5
        b3.savem(b3.masonry(tup(P), 4, 2, 4.0, 3.0, tuple(np.asarray(VC['prismarine_bricks']) * 0.6), 902, depth=4.0, tone_var=(0.85, 1.12)), 'prismarine_bricks', f0=10)
    if want('dark_prismarine'):
        P = prism_base(903, vc('dark_prismarine', 1.05), 0.6); P['h'] *= 0.4
        b3.savem(b3.masonry(tup(P), 4, 4, 4.0, 3.0, (0.08, 0.14, 0.11), 904, depth=4.0, stagger=False, tone_var=(0.85, 1.12)), 'dark_prismarine', f0=10)
    if want('sea_lantern'):
        alb, h, gap, cid, n, rng, e = b5.crystals(905, 60, [(0.86, 0.95, 0.92), (0.78, 0.92, 0.90), (0.92, 0.97, 0.95)], (0.45, 0.62, 0.60), 1.4, 6.0)
        d = cheb(); fr = sst(66, 58, d); P = prism_base(906, (0.45, 0.62, 0.57))
        alb = alb * (1 - fr[..., None]) + P['alb'] * fr[..., None]
        glow = (1 - fr) * (1 - 0.6 * gap) * (0.75 + 0.25 * sst(0, 8, e)) * (0.85 + 0.15 * sst(250, 60, ring_mm()))
        h = h * (1 - fr) + (P['h'] + 3.0) * fr - 2.0 * sst(66, 60, d) * sst(54, 60, d)
        put(alb, h, np.where(fr > 0.5, 0.6, 0.15), ONE, 'sea_lantern', f0=np.where(fr > 0.5, 10, 11), sss=np.where(fr > 0.5, 0, 0.6), emis=glow * 0.95)
    PU = None
    if any(want(x) for x in ('purpur_block', 'purpur_pillar_side', 'purpur_pillar_top')):
        PU = rk('sandstone_cracks', vc('purpur_block'), 3.0, 80, k=0.8); PU['r'] = np.clip(PU['r'] * 0.9, 0.45, 0.95)
    if want('purpur_block'): b3.savem(b3.masonry(tup(PU), 2, 2, 4.0, 4.0, tuple(np.asarray(VC['purpur_block']) * 0.7), 910, depth=4.0, stagger=False), 'purpur_block')
    if want('purpur_pillar_side'): P = pillar_side(PU, 6, 911); put(P['alb'], P['h'], P['r'], P['ao'], 'purpur_pillar_side', por=16)
    if want('purpur_pillar_top'): P = pillar_top(PU); put(P['alb'], P['h'], P['r'], P['ao'], 'purpur_pillar_top', por=16)
    if want('end_stone_bricks'):
        R = b5.rock('coral_fort_wall_01', (0.86, 0.85, 0.62), 6.0)
        b3.savem(b3.masonry(tup(R), 4, 2, 5.0, 4.0, (0.62, 0.60, 0.44), 912, depth=5.0), 'end_stone_bricks')
    Q = None
    if any(want(x) for x in ('quartz_bricks', 'quartz_pillar_side', 'quartz_pillar_top')): Q = quartz()
    if want('quartz_bricks'): b3.savem(b3.masonry(tup(Q), 4, 2, 2.5, 2.0, (0.78, 0.76, 0.73), 913, depth=2.5, tone_var=(0.96, 1.03)), 'quartz_bricks', f0=12)
    if want('quartz_pillar_side'): P = pillar_side(Q, 5, 914, 4.0); put(P['alb'], P['h'], P['r'], P['ao'], 'quartz_pillar_side', f0=12, por=2)
    if want('quartz_pillar_top'): P = pillar_top(Q); put(P['alb'], P['h'], P['r'], P['ao'], 'quartz_pillar_top', f0=12, por=2)

# ================================================================== STONE AND METAL
def tuff_base():
    T = tile(load('rock_05'), 0, 0, 4096); a = T[..., :3]; m = a.mean(-1, keepdims=True)
    speck = sst(1.8, 2.4, pf(84, 1.2)); a = m * np.array([0.88, 0.90, 0.84]) + (a - m) * 0.15
    a = a * (1 - speck[..., None]) + np.array([0.78, 0.78, 0.74]) * speck[..., None]
    return dict(alb=a, h=height_mm(T[..., 4], 7.0), r=T[..., 3], ao=T[..., 5])
def cinnabar_base(seed):
    R = rk('rock_05', (0.55, 0.20, 0.17), 5.0, k=0.9)
    xtal = sst(1.6, 2.2, pf(seed, 1.2) + 0.6 * pf(seed + 1, 6))                        # vermilion crystals in a darker matrix
    vein = ridge(seed + 2, 40, 1.0, 1.0, 0.06)
    alb = R['alb'] * (1 - xtal[..., None]) + np.array([0.80, 0.16, 0.10]) * xtal[..., None]
    alb = alb * (1 - 0.5 * vein[..., None]) + np.array([0.30, 0.28, 0.27]) * 0.5 * vein[..., None]
    return dict(alb=alb, h=R['h'] + 0.8 * xtal, r=np.clip(R['r'] - 0.3 * xtal, 0.2, 1), ao=R['ao'], xtal=xtal)
def sulfur_base(seed, col, dense=1.0):
    alb, h, gap, cid, n, rng, e = b5.crystals(seed, 9, [col, tuple(np.asarray(col) * [1.05, 1.05, 0.8]), tuple(np.asarray(col) * [0.9, 0.85, 0.7])],
                                              tuple(np.asarray(col) * 0.55), 0.6, 2.5)
    crust = rk('sandstone_cracks', tuple(np.asarray(col) * 0.85), 6.0)
    m = sst(-0.6, 0.4, pf(seed + 1, 25) + 0.5 * pf(seed + 2, 6)) * dense
    vug = sst(1.8, 2.4, -pf(seed + 3, 3))                                               # gas holes in the crust
    a = crust['alb'] * (1 - m[..., None]) + alb * m[..., None]; a = a * (1 - 0.6 * vug[..., None])
    return dict(alb=a, h=crust['h'] * (1 - m) + (h * 0.6 + 1.0) * m - 2.5 * vug, r=crust['r'] * (1 - m) + (0.35 + 0.4 * gap) * m, ao=crust['ao'], m=m)
def resin_base(seed):
    col = np.asarray(VC['resin_block']) * 1.05; d1, d2, cid, n, rng = b5.voronoi(seed, 70); e = b5.edge_mm(d1, d2)
    flow = pf(seed + 1, 30, 1.0, 0.4) + 0.4 * pf(seed + 2, 6)
    alb = col * (0.78 + 0.22 * sst(-1.5, 1.5, flow))[..., None] * rng.uniform(0.85, 1.1, n)[cid][..., None]
    bub = sst(2.4, 2.9, pf(seed + 3, 0.8)); dust = sst(1.5, 0, e) * 0.5
    alb = alb * (1 - dust[..., None]) + np.array([0.30, 0.12, 0.03]) * dust[..., None]; alb = alb * (1 - bub[..., None]) + np.array([1.0, 0.80, 0.45]) * bub[..., None]
    h = 2.5 * np.clip(e / 12, 0, 1) ** 0.5 + 0.4 * flow - 0.6 * bub
    return dict(alb=alb, h=h, r=np.clip(0.08 + 0.4 * dust + 0.05 * pf(seed + 4, 10), 0.04, 0.6), ao=ONE)
def debris(top):
    R = rk('dark_rock', (0.36, 0.25, 0.23), 6.0, 150, k=0.9)
    if top:
        rr = np.hypot(xx - N / 2, yy - N / 2) * MMP + 25 * pf(960, 60) + 6 * pf(961, 12)
        bands = np.sin(rr / 32 * 2 * np.pi)
    else:
        bands = np.sin((yy * MMP + 40 * pf(962, 80, 1.0, 0.3) + 10 * pf(963, 15)) / 34 * 2 * np.pi)
    fib = pf(964 + top, 1.2, 1.0 if top else 0.15, 1.0 if top else 3.0)
    scrap = sst(0.55, 0.85, bands) * sst(-0.5, 0.8, pf(965 + top, 30))                  # netherite scrap seams: dull metal
    alb = R['alb'] * (0.82 + 0.18 * bands)[..., None] * (1 + 0.08 * fib)[..., None]
    alb = alb * (1 - scrap[..., None]) + np.array([0.36, 0.30, 0.30]) * (1 + 0.1 * fib)[..., None] * scrap[..., None]
    put(alb, R['h'] * 0.7 + 2.5 * bands + 0.4 * fib, np.where(scrap > 0.5, 0.45, R['r']), R['ao'], 'ancient_debris_top' if top else 'ancient_debris_side',
        f0=np.where(scrap > 0.5, 255, 10), por=np.where(scrap > 0.5, 0, 15))
def stone():
    if want('polished_basalt_side'):
        R = {k: np.ascontiguousarray(np.rot90(v)) for k, v in b5.rock('dark_rock', (0.30, 0.30, 0.31), 6.0, 150).items()}
        g = np.sin(xx / N * 2 * np.pi * 8 + 1.0 * pf(920, 120, 0.1, 1.0)) * 0.5 + 0.5; sc = pf(921, 4, 0.12, 1.0)
        put(R['alb'] * (0.88 + 0.12 * g[..., None]) * (1 + 0.05 * sc[..., None]), 0.15 * R['h'] + 1.5 * g + 0.3 * sc,
            np.clip(0.28 + 0.2 * (R['r'] - R['r'].mean()) + 0.08 * sst(1.5, 2.5, sc), 0.15, 0.6), R['ao'] * 0.5 + 0.5, 'polished_basalt_side', f0=12, por=4)
    if want('polished_basalt_top'): b3.polished(b5.rock('dark_rock', (0.31, 0.31, 0.32), 6.0, 150, 2048, 600, 600), 'polished_basalt_top', 922)
    BS = lambda: rk('rock_05', (0.17, 0.155, 0.18), 7.0, k=0.8)
    if want('polished_blackstone'): b3.polished(BS(), 'polished_blackstone', 923, contrast=0.7)
    PBB = lambda: b3.masonry(tup(rk('rock_05', (0.19, 0.17, 0.20), 2.5, k=0.7)), 4, 2, 4.0, 3.0, (0.09, 0.08, 0.10), 924, depth=4.0)
    if want('polished_blackstone_bricks'): b3.savem(PBB(), 'polished_blackstone_bricks')
    if want('cracked_polished_blackstone_bricks'): b3.savem(b3.crack_cells(PBB(), 925, 0.6, 1.2), 'cracked_polished_blackstone_bricks')
    if want('gilded_blackstone'):
        R = rk('rock_05', (0.16, 0.145, 0.17), 7.0, k=0.8)
        gold = sst(1.3, 1.7, pf(926, 5) + 0.5 * pf(927, 1.2)) * sst(-0.3, 0.8, pf(928, 40))
        nug = pf(929, 1.5); alb = R['alb'] * (1 - gold[..., None]) + np.array([1.0, 0.76, 0.33]) * (0.85 + 0.15 * nug)[..., None] * gold[..., None]
        put(alb, R['h'] + 1.8 * gold + 0.3 * nug * gold, np.where(gold > 0.5, 0.3 + 0.1 * nug, R['r']), R['ao'], 'gilded_blackstone', f0=np.where(gold > 0.5, 255, 10), por=np.where(gold > 0.5, 0, 10))
    if want('polished_tuff'): b3.polished(tuff_base(), 'polished_tuff', 930, contrast=0.8)
    if want('lodestone_side') or want('lodestone_top'):
        S = b3.stone(); d = cheb(); frame = sst(70, 64, d)
        mag = rk('dark_rock', (0.19, 0.19, 0.20), 9.0, 150, k=0.7)                   # natural magnetite set in a dressed stone frame
        for nm, sd in (('lodestone_side', 931), ('lodestone_top', 932)):
            if not want(nm): continue
            core = sst(64, 70, d) if nm == 'lodestone_side' else sst(392, 380, np.hypot(xx - N / 2, yy - N / 2) * MMP)
            dc = ndi.distance_transform_edt(core > 0.5).astype(np.float32) * MMP; rim = sst(6, 0, dc) * core
            hairs = sst(2.2, 2.8, pf(sd, 0.35, 0.12, 2.5)) if nm == 'lodestone_side' else sst(2.3, 2.8, pf(sd, 0.35))
            fil = hairs * np.clip(sst(40, 5, dc) + 0.6 * sst(1.2, 2.0, pf(sd + 1, 15)), 0, 1) * core   # iron filings clinging to it
            alb = S['alb'] * (1 - core[..., None]) + mag['alb'] * core[..., None]; alb = alb * (1 - 0.4 * rim[..., None])
            alb = alb * (1 - fil[..., None]) + np.array([0.34, 0.34, 0.35]) * fil[..., None]
            h = 0.3 * S['h'] * (1 - core) + (0.8 * mag['h'] - 4.0) * core - 1.5 * rim + 1.2 * fil
            put(alb, h, np.where(fil > 0.5, 0.35, np.where(core > 0.5, 0.6, S['r'])), S['ao'], nm,
                f0=np.where(fil > 0.5, 230, np.where(core > 0.5, 30, 10)), por=np.where(core > 0.5, 2, 15))
    if want('cinnabar'): C = cinnabar_base(940); put(C['alb'], C['h'], C['r'], C['ao'], 'cinnabar', f0=np.where(C['xtal'] > 0.5, 20, 10), por=12)
    if want('polished_cinnabar'): b3.polished(cinnabar_base(941), 'polished_cinnabar', 942, contrast=0.8)
    if want('cinnabar_bricks'):
        C = cinnabar_base(943); C['h'] *= 0.5
        b3.savem(b3.masonry(tup(C), 4, 2, 4.0, 3.0, (0.25, 0.10, 0.09), 944, depth=4.0), 'cinnabar_bricks')
    if want('sulfur'): S_ = sulfur_base(945, vc('sulfur', 1.05)); put(S_['alb'], S_['h'], S_['r'], S_['ao'], 'sulfur', f0=np.where(S_['m'] > 0.5, 12, 10), por=20)
    if want('polished_sulfur'): b3.polished(sulfur_base(946, vc('polished_sulfur', 1.0), 0.6), 'polished_sulfur', 947, contrast=0.7)
    if want('potent_sulfur'):
        S_ = sulfur_base(948, vc('potent_sulfur', 1.08), 1.6)
        put(S_['alb'], S_['h'] * 1.2, np.clip(S_['r'] * 0.8, 0.15, 1), S_['ao'], 'potent_sulfur', f0=np.where(S_['m'] > 0.5, 12, 10), por=10, sss=0.3 * S_['m'])
    if want('resin_block'): Rz = resin_base(950); put(Rz['alb'], Rz['h'], Rz['r'], Rz['ao'], 'resin_block', f0=11, sss=0.8)
    if want('resin_bricks'):
        Rz = resin_base(951); M = b3.masonry(tup(Rz), 4, 2, 4.0, 2.5, (0.32, 0.13, 0.04), 952, depth=3.0, tone_var=(0.9, 1.08))
        put(M['alb'], M['h'], np.where(M['joint'], 0.85, M['r']), M['ao'], 'resin_bricks', f0=np.where(M['joint'], 10, 11), sss=np.where(M['joint'], 0, 0.8), por=np.where(M['joint'], 30, 0))
    if want('ancient_debris_side'): debris(0)
    if want('ancient_debris_top'): debris(1)
    if want('netherite_block'):
        T = tile(load('metal_plate_02'), 0, 0, 4096); a = recolor(T[..., :3], (0.33, 0.31, 0.32)); m = a.mean(-1, keepdims=True); a = m + (a - m) * 0.6
        brush = pf(970, 3, 1.0, 0.04)                                                # brushed along x
        d = cheb(); bev = 1 - np.sqrt(np.clip(1 - (1 - np.clip(d / 5.0, 0, 1)) ** 2, 0, 1)); step = sst(64, 60, d)
        put(a * (1 + 0.04 * brush[..., None]) * (1 - 0.15 * step[..., None]), 0.3 * height_mm(T[..., 4], 1.0, 80) - 3.0 * bev + 1.2 * step + 0.08 * brush,
            np.clip(0.32 + 0.12 * (T[..., 3] - T[..., 3].mean()) + 0.05 * brush, 0.18, 0.6), T[..., 5] * 0.5 + 0.5, 'netherite_block', f0=255)

# ================================================================== WOOD: pale oak, poplar, bamboo
def leaf_mode(mode):
    """Swap the shared leaf scan in batch3 for a recoloured copy (pale grey-green or autumn colours)."""
    b3.leaf_sprites('oak', np.random.default_rng(0)); D, A, RG, lab, objs = b3._leaf_src
    if not hasattr(leaf_mode, 'D0'): leaf_mode.D0 = D
    D0 = leaf_mode.D0
    if mode == 'pale': Dm = desat(D0, 0.3)
    elif mode == 'autumn':
        l = D0.mean(-1, keepdims=True); Dm = np.repeat(l, 3, -1) * (1 + 0.25 * (D0[..., 1:2] - l) / np.maximum(l, 1e-3))
    else: Dm = D0
    b3._leaf_src = (Dm, A, RG, lab, objs); sel = A > 0.5
    return Dm[sel].mean(0)
def leaves(name, mode, shape, scale, n, seed, k=1.0):
    mean = leaf_mode(mode); tone = np.asarray(VC[name]) * k / np.maximum(mean, 1e-3)
    b3.leaves(name, shape, tuple(tone), scale, n, seed)
def bark(name, scan, ox, oy, tint, depth=20.0, desat_k=0.8):
    B = b3.sq_tile(scan, ox, oy, 2048); alb = recolor(desat(B[..., :3], desat_k), tint)
    saveit(alb, height_mm(B[..., 4], depth, 300), B[..., 3], B[..., 5], name, por=28)
def stripped(name, seed, tint):
    T = tile(load('oak_veneer_01'), 200 + 300 * (seed % 5), 500, 2238, m=240)
    nz = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal((N, N)), (220 * K, 18 * K), mode='wrap'); nz /= nz.std()
    facets = 0.6 * np.sin(xx / N * 2 * np.pi * 7 + 0.8 * nz)
    saveit(recolor(T[..., :3], tint) * (1 + 0.03 * facets[..., None]), height_mm(T[..., 4], 1.5, hp=0) + facets, np.clip(T[..., 3] * 0.95, 0.4, 1), ONE, name, por=14)
def culms(seed, n, skin, node_col, stripped_=False):
    """Bamboo poles standing side by side: rounded culms, nodes with a ridge and a waxy ring."""
    rng = np.random.default_rng(seed); w = N / n; ci = (xx // w).astype(int) % n; u = (xx % w) / w * 2 - 1
    tone = rng.uniform(0.85, 1.12, n)[ci]; yel = rng.uniform(0, 0.35, n)[ci]; off = rng.uniform(0, N, n)[ci]; nn = rng.integers(2, 4, n)[ci]
    per = N / nn; ph = (yy - off) % per; dn = np.minimum(ph, per - ph) * MMP; below = ((off - yy) % per) * MMP
    fib = pf(seed + 1, 1.2, 0.15, 6.0); round_ = np.sqrt(np.clip(1 - u ** 2, 0, 1)); gap = sst(0.985, 0.94, np.abs(u))
    col = np.asarray(skin) * tone[..., None] * (1 - yel[..., None]) + np.array([0.80, 0.72, 0.38]) * yel[..., None]
    col = col * (0.7 + 0.3 * round_[..., None]) * (1 + 0.05 * fib[..., None])
    ridge_ = sst(5, 0, dn); wax = sst(40, 4, below) * (0 if stripped_ else 0.5)
    col = col * (1 - 0.45 * ridge_[..., None]) + np.asarray(node_col) * 0.45 * ridge_[..., None]
    col = col * (1 - wax[..., None]) + np.array([0.75, 0.78, 0.66]) * wax[..., None]
    alb = col * gap[..., None] + np.array([0.05, 0.045, 0.03]) * (1 - gap[..., None])
    h = 12 * round_ - 12 + 1.8 * ridge_ + 0.2 * fib - 4 * (1 - gap)
    r = np.where(gap > 0.5, (0.55 if stripped_ else 0.3) + 0.3 * wax, 0.9)
    return alb, h, r
def culm_ends(seed, n, skin, wall_col):
    rng = np.random.default_rng(seed); w = N / n; ci, cj = (xx // w).astype(int) % n, (yy // w).astype(int) % n
    jx = rng.uniform(-0.07, 0.07, (n, n))[cj, ci] * w; jy = rng.uniform(-0.07, 0.07, (n, n))[cj, ci] * w; R = rng.uniform(0.36, 0.47, (n, n))[cj, ci] * w
    r = np.hypot((xx % w) - w / 2 - jx, (yy % w) - w / 2 - jy) / R; wall_in = rng.uniform(0.55, 0.72, (n, n))[cj, ci]
    skin_m = sst(0.90, 0.94, r) * sst(1.0, 0.98, r); hollow = sst(wall_in + 0.02, wall_in - 0.02, r)
    bundles = sst(2.0, 2.6, pf(seed + 1, 0.5)) * (1 - hollow); saw = 0.04 * np.sin((xx + 0.3 * yy) * MMP / 1.2)
    alb = np.asarray(wall_col) * (1 + 0.06 * pf(seed + 2, 3) + saw)[..., None] * (1 - 0.3 * bundles[..., None])
    alb = alb * (1 - skin_m[..., None]) + np.asarray(skin) * skin_m[..., None]
    depth = np.clip(r / wall_in, 0, 1)                                           # looking into the hollow: the node wall far below
    inner = np.array([0.50, 0.42, 0.27]) * (0.18 + 0.5 * depth ** 3)[..., None] * (1 + 0.1 * pf(seed + 3, 4))[..., None]
    alb = alb * (1 - hollow[..., None]) + inner * hollow[..., None]
    gapc = np.array([0.07, 0.06, 0.04]) * (1 + 0.3 * pf(seed + 4, 3))[..., None]
    alb = np.where((r > 1.0)[..., None], gapc, alb)
    h = np.where(r > 1.0, -12.0, -14.0 * hollow * (1 - depth ** 2) - 0.4 * bundles + 0.3 * saw)
    return alb, h, np.where(hollow > 0.5, 0.9, 0.6)
def strips(seed, col, strip_mm=19, board_mm=250):
    """Laminated bamboo boards: narrow strips running along x, glue lines, node knuckles, board end joints."""
    rng = np.random.default_rng(seed); sp = strip_mm / MMP; si = (yy // sp).astype(int); ns = int(np.ceil(N / sp)) + 1
    tone = rng.uniform(0.86, 1.1, ns)[si]; off = rng.uniform(0, N, ns)[si]; per = N / rng.integers(2, 4, ns)[si]
    dn = np.minimum((xx - off) % per, per - (xx - off) % per) * MMP
    knuckle = sst(7, 0, dn) * rng.uniform(0.4, 1.0, ns)[si]
    fib = pf(seed + 1, 1.0, 6.0, 0.15); glue = sst(0.7, 0, np.minimum(yy % sp, sp - yy % sp) * MMP)
    alb = np.asarray(col) * tone[..., None] * (1 + 0.06 * fib[..., None]) * (1 - 0.35 * knuckle[..., None]) * (1 - 0.3 * glue[..., None])
    bh = board_mm / MMP; bi = (yy // bh).astype(int); jx = rng.uniform(0, N, 8)[bi % 8]
    joint = sst(0.8, 0, np.minimum((xx - jx) % N, N - (xx - jx) % N) * MMP); seam = sst(1.0, 0, np.minimum(yy % bh, bh - yy % bh) * MMP)
    cut = np.maximum(joint, seam); alb = alb * (1 - 0.7 * cut[..., None])
    h = 0.15 * fib - 0.4 * glue + 0.6 * knuckle - 1.5 * cut
    return alb, h, np.clip(0.42 + 0.05 * fib + 0.4 * cut, 0.3, 0.9)
def wood():
    import planks
    if want('pale_oak_log'): bark('pale_oak_log', 'jolcham_oak_bark_01', 300, 300, vc('pale_oak_log', 1.05), 18.0, 0.5)
    if want('pale_oak_log_top'):
        a, h, r, p = b2.end_grain(912, 'jolcham_oak_bark_01', vc('stripped_pale_oak_log', 0.95), True, (0.95, 0.92, 0.88)); saveit(a, h, r, ONE, 'pale_oak_log_top', por=p)
    if want('stripped_pale_oak_log'): stripped('stripped_pale_oak_log', 12, vc('stripped_pale_oak_log', 0.97))
    if want('stripped_pale_oak_log_top'):
        a, h, r, p = b2.end_grain(962, 'jolcham_oak_bark_01', vc('stripped_pale_oak_log', 0.95), False); saveit(a, h, r, ONE, 'stripped_pale_oak_log_top', por=p)
    if want('pale_oak_planks'):
        t = planks.planks_tile(10, seed=2010); t = t if t.shape[0] == N else resize(t, N)
        saveit(recolor(t[..., :3], vc('pale_oak_planks')), t[..., 4], t[..., 3], t[..., 5], 'pale_oak_planks', por=12)
    if want('pale_oak_leaves'): leaves('pale_oak_leaves', 'pale', 'oak', 0.5, 430, 312)
    if want('poplar_log'): bark('poplar_log', 'jolcham_oak_bark_01', 1500, 900, vc('poplar_log', 1.1), 22.0, 0.8)
    if want('poplar_log_top'):
        a, h, r, p = b2.end_grain(913, 'jolcham_oak_bark_01', vc('poplar_planks', 1.0), True, (0.55, 0.45, 0.38)); saveit(a, h, r, ONE, 'poplar_log_top', por=p)
    if want('poplar_planks'):
        t = planks.planks_tile(11, seed=2011); t = t if t.shape[0] == N else resize(t, N)
        saveit(recolor(t[..., :3], vc('poplar_planks')), t[..., 4], t[..., 3], t[..., 5], 'poplar_planks', por=12)
    for c, seed in (('orange', 313), ('red', 314), ('yellow', 315)):
        if want(f'{c}_poplar_leaves'): leaves(f'{c}_poplar_leaves', 'autumn', 'small', 0.42, 640, seed, 1.05)
    if want('bamboo_block'): a, h, r = culms(980, 4, vc('bamboo_block', 1.0), (0.30, 0.36, 0.12)); put(a, h, r, ONE, 'bamboo_block', f0=11, por=4)
    if want('stripped_bamboo_block'): a, h, r = culms(981, 4, vc('stripped_bamboo_block', 1.0), (0.55, 0.48, 0.22), True); put(a, h, r, ONE, 'stripped_bamboo_block', por=14)
    if want('bamboo_block_top'): a, h, r = culm_ends(982, 4, vc('bamboo_block', 0.9), (0.80, 0.76, 0.52)); put(a, h, r, ONE, 'bamboo_block_top', por=20)
    if want('stripped_bamboo_block_top'): a, h, r = culm_ends(983, 4, vc('stripped_bamboo_block', 0.95), (0.84, 0.78, 0.52)); put(a, h, r, ONE, 'stripped_bamboo_block_top', por=20)
    if want('bamboo_planks'): a, h, r = strips(984, vc('bamboo_planks', 1.0)); put(a, h, r, ONE, 'bamboo_planks', por=10)
    if want('bamboo_mosaic'):
        a0, h0, r0 = strips(985, vc('bamboo_mosaic', 1.0), 250 / 3, 4000); q = N // 4
        sw = lambda v: np.ascontiguousarray(np.swapaxes(v, 0, 1)); a1, h1, r1 = sw(a0), sw(h0), sw(r0)
        o = ((xx // q).astype(int) + (yy // q).astype(int)) % 2 == 1
        a = np.where(o[..., None], a1, a0); h = np.where(o, h1, h0); r = np.where(o, r1, r0)
        gr = sst(1.2, 0, np.minimum(np.minimum(xx % q, q - xx % q), np.minimum(yy % q, q - yy % q)) * MMP)
        put(a * (1 - 0.7 * gr[..., None]), h - 1.5 * gr, np.maximum(r, 0.8 * gr), ONE, 'bamboo_mosaic', por=10)

# ================================================================== MISC
def kelp(seed, vertical):
    ax, ay = (0.3, 2.5) if vertical else (1.0, 1.0)
    big = pf(seed, 25, ax, ay); mid = pf(seed + 1, 8, ax, ay)
    crease = ndi.gaussian_filter(np.maximum(ridge(seed + 4, 18, ax, ay, 0.08), 0.7 * ridge(seed + 5, 7, ax, ay, 0.06)), 1.5 * K, mode='wrap')
    sheet = 0.5 + 0.5 * np.tanh(big + 0.5 * mid); salt = sst(2.4, 2.9, pf(seed + 2, 0.4)) * sst(-0.5, 1, pf(seed + 3, 30))
    base = np.asarray(VC['dried_kelp_side']) * 1.15; brown = np.array([0.20, 0.17, 0.08])
    alb = base * (0.6 + 0.55 * sheet)[..., None]; alb = mix(alb, brown, 0.5 * sst(-0.5, 1.5, pf(seed + 6, 40)))
    alb = alb * (1 - 0.35 * crease[..., None]); alb = alb * (1 - 0.6 * salt[..., None]) + np.array([0.80, 0.80, 0.74]) * 0.6 * salt[..., None]
    h = 4 * big + 1.5 * mid - 2.0 * crease + 0.2 * pf(seed + 7, 0.8)
    return alb, h, np.clip(0.45 - 0.15 * sheet + 0.4 * crease + 0.3 * salt, 0.2, 0.95)
def twine(mask_axis, centre, width_mm=30):
    """Twisted string: a band with diagonal plies."""
    d = np.abs(mask_axis - centre) * MMP; band_ = sst(width_mm / 2, width_mm / 2 - 2, d)
    t = (xx + yy) * MMP; ply = 0.5 + 0.5 * np.sin(t / 7 * 2 * np.pi)
    prof = np.sqrt(np.clip(1 - (d / (width_mm / 2)) ** 2, 0, 1))
    return band_, ply, prof
def kelp_face(name, cross):
    a, h, r = kelp(990 + len(name), not cross)
    lines = [(xx, N / 2)] + ([(yy, N / 2)] if cross else [])
    for ax_, c in lines:
        b, ply, prof = twine(ax_, c); a = a * (1 - b[..., None]) + np.array([0.66, 0.56, 0.38]) * (0.8 + 0.25 * ply)[..., None] * b[..., None]
        h = h * (1 - b) + (4.0 + 3.0 * prof + 0.6 * ply) * b; r = r * (1 - b) + 0.9 * b
    put(a, h, r, ONE, name, por=30)
def gel(name, col, seed, alpha_in, f0, rim_mm=60):
    d = cheb(); rim = sst(8, 0, np.abs(d - rim_mm)); edge = sst(rim_mm, rim_mm - 8, d)
    flow = pf(seed, 120) + 0.3 * pf(seed + 1, 20)
    alb = np.asarray(col) * (0.94 + 0.06 * sst(-1.5, 1.5, flow))[..., None]
    rr = np.random.default_rng(seed + 2); bub = np.zeros((N, N))
    for _ in range(160):
        px, py = rr.uniform(0, N, 2); rad = rr.uniform(1.0, 5.0) / MMP
        sl = (slice(max(int(py - rad - 2), 0), min(int(py + rad + 2), N)), slice(max(int(px - rad - 2), 0), min(int(px + rad + 2), N)))
        q = np.hypot(xx[sl] - px, yy[sl] - py) / rad; bub[sl] = np.maximum(bub[sl], sst(1.0, 0.8, q) * (0.35 + 0.65 * sst(0.5, 1.0, q)))
    alb = alb * (1 - 0.5 * bub[..., None]) + np.array([1.0, 1.0, 0.95]) * 0.5 * bub[..., None]
    alb = alb * (1 - 0.15 * np.maximum(rim, edge)[..., None])
    h = 0.6 * flow + 1.0 * bub - 1.5 * rim
    put(alb, h, np.full((N, N), 0.05) + 0.1 * rim, ONE, name, f0=f0, sss=0.9)
    translucent(name, np.clip(alpha_in + 0.25 * edge + 0.3 * rim + 0.2 * bub, 0, 0.97))
def misc():
    if want('red_mushroom_block'):
        col = np.asarray(VC['red_mushroom_block']) * np.array([1.05, 0.95, 0.95]); f = pf(1000, 3, 1.0, 0.3, 0.6)
        wart_ = sst(1.9, 2.3, pf(1001, 8) + 0.4 * pf(1002, 2)); fluff = pf(1003, 0.6)
        a = col * (0.9 + 0.08 * f + 0.06 * pf(1004, 40))[..., None]; a = a * (1 - wart_[..., None]) + np.array([0.92, 0.88, 0.78]) * (0.88 + 0.12 * fluff)[..., None] * wart_[..., None]
        put(a, 0.3 * f + 0.8 * pf(1005, 30) + (2.5 + 0.5 * fluff) * wart_, np.where(wart_ > 0.5, 0.85, 0.32), ONE, 'red_mushroom_block', por=np.where(wart_ > 0.5, 40, 10), sss=0.35)
    if want('brown_mushroom_block'):
        d1, d2, cid, n, rng = b5.voronoi(1010, 16); e = b5.edge_mm(d1, d2); crack = sst(0.9, 0.2, e) * sst(-0.6, 0.6, pf(1011, 35))
        col = np.asarray(VC['brown_mushroom_block']) * rng.uniform(0.9, 1.08, n)[cid][..., None] * (1 + 0.05 * pf(1012, 1.0))[..., None]
        a = col * (1 - crack[..., None]) + np.array([0.80, 0.70, 0.56]) * crack[..., None]
        put(a, 1.2 * np.clip(e / 6, 0, 1) ** 0.5 - 1.0 * crack + 0.15 * pf(1013, 0.8), np.where(crack > 0.5, 0.8, 0.7), ONE, 'brown_mushroom_block', por=30, sss=0.2)
    if want('mushroom_stem'):
        f1 = pf(1020, 1.5, 0.2, 5.0); f2 = pf(1021, 10, 0.3, 3.0); shred = sst(1.8, 2.4, pf(1022, 3, 0.3, 2.0))
        a = np.asarray(VC['mushroom_stem']) * 1.02 * (0.94 + 0.05 * f1 + 0.04 * f2)[..., None] * (1 - 0.1 * shred[..., None])
        put(a, 0.4 * f1 + 1.2 * f2 + 0.8 * shred, 0.7 + 0.1 * shred, ONE, 'mushroom_stem', por=20, sss=0.5)
    if want('mushroom_block_inside'):
        pores = sst(1.6, 2.3, -pf(1030, 0.7)); f = pf(1031, 8) + 0.4 * pf(1032, 2)
        a = np.asarray(VC['mushroom_block_inside']) * 1.05 * (0.94 + 0.06 * f)[..., None] * (1 - 0.25 * pores[..., None])
        put(a, 0.6 * f - 0.8 * pores, np.full((N, N), 0.72), ONE, 'mushroom_block_inside', por=45, sss=0.6)
    MY = None
    if want('mycelium_top') or want('mycelium_side'):
        D = b3.dirt(); fuzz = pf(1040, 0.5) + 0.5 * pf(1041, 2.5); cov = sst(-1.9, -1.1, pf(1042, 40) + 0.4 * pf(1043, 8))
        col = np.asarray(VC['mycelium_top']) * (0.86 + 0.16 * sst(-1.5, 1.5, fuzz))[..., None] * (1 + 0.06 * pf(1044, 30))[..., None]
        MY = dict(alb=D['alb'] * (1 - cov[..., None]) + col * cov[..., None], h=D['h'] * (1 - cov) + (1.5 + 0.6 * fuzz) * cov, r=D['r'] * (1 - cov) + 0.95 * cov, ao=D['ao'])
    if want('mycelium_top'): put(MY['alb'], MY['h'], MY['r'], MY['ao'], 'mycelium_top', por=50, sss=0.1)
    if want('mycelium_side'): D = b3.dirt(); D['por'] = 52; band(D, MY, 80, 'mycelium_side', 50, 0.1, 13, wav=0.15)
    SN = None
    if want('powder_snow') or want('grass_block_snow'):
        G = b3.ground_scan('snow_02', 300, 300, 2048, 3.0); a = np.clip(G['alb'] * 1.05, 0, 0.96)
        SN = dict(alb=np.clip(np.asarray(VC['powder_snow']) * (a / np.maximum(a.mean((0, 1)), 1e-3)) ** 0.6, 0, 0.97), h=G['h'], r=np.clip(G['r'], 0.6, 1), ao=G['ao'])
    if want('powder_snow'):
        glint = sst(2.6, 3.0, pf(1050, 0.35))
        put(SN['alb'], SN['h'] * 0.8, np.where(glint > 0.5, 0.15, SN['r']), SN['ao'], 'powder_snow', f0=np.where(glint > 0.5, 25, 5), sss=0.7)
    if want('grass_block_snow'): D = b3.dirt(); D['por'] = 52; band(D, SN, 120, 'grass_block_snow', 0, 0.7, 14, drip=0.25, wav=0.1)
    if want('pale_moss_block'):
        MS = tile(load('moss_wood'), 640, 900, 1700, m=200)                       # between the scan's two plank gaps
        sz = (1, int(28 * K) | 1)                                              # wipe out the narrow plank gaps of the scan (vertical lines)
        lum = ndi.median_filter(MS[..., :3].mean(-1), size=sz, mode='wrap'); hm = ndi.median_filter(MS[..., 4], size=sz, mode='wrap')
        det = lum / np.maximum(ndi.gaussian_filter(lum, 8 * K, mode='wrap'), 1e-3); tone = pf(1060, 70)
        c0 = np.asarray(VC['pale_moss_block']); a = (c0 * 0.85 * (1 - sst(-1, 1.5, tone))[..., None] + c0 * 1.12 * sst(-1, 1.5, tone)[..., None]) * np.clip(det, 0.55, 1.5)[..., None] ** 1.2
        cushions = pf(1061, 35) + 0.5 * pf(1062, 10)
        saveit(a, 3.0 * cushions + 2.0 * hm, np.full((N, N), 0.93), 0.8 + 0.2 * sst(-1, 1, cushions), 'pale_moss_block', por=60, sss=0.3)
    if want('slime_block'): gel('slime_block', np.asarray(VC['slime_block']) * 1.05, 1070, 0.55, 5)
    for nm, seed in (('honey_block_top', 1080), ('honey_block_side', 1081), ('honey_block_bottom', 1082)):
        if want(nm): gel(nm, np.asarray(VC[nm]) * 1.0, seed, 0.72, 9, 40)
    if want('dried_kelp_top'): kelp_face('dried_kelp_top', True)
    if want('dried_kelp_bottom'): kelp_face('dried_kelp_bottom', True)
    if want('dried_kelp_side'): kelp_face('dried_kelp_side', False)
    if want('sculk'):
        d1, d2, cid, n, rng = b5.voronoi(1090, 25); e = b5.edge_mm(d1, d2); mem = sst(1.2, 0.1, e)
        base = np.array([0.05, 0.11, 0.14]) * rng.uniform(0.75, 1.2, n)[cid][..., None] * (1 + 0.1 * pf(1091, 2))[..., None]
        a = base * (1 - mem[..., None]) + np.array([0.09, 0.26, 0.29]) * mem[..., None]
        spark = sst(2.1, 2.6, pf(1092, 0.8)) * sst(-0.5, 1.0, pf(1093, 25))
        a = a * (1 - spark[..., None]) + np.array([0.30, 0.90, 0.92]) * spark[..., None]
        put(a, 1.5 * np.clip(e / 5, 0, 1) ** 0.5 + 0.3 * pf(1094, 1) + 0.4 * spark, np.clip(0.3 + 0.2 * mem, 0.2, 0.6), ONE, 'sculk', por=0, sss=0.4, emis=spark * 0.8)

if __name__ == '__main__':
    {'powder': powder, 'nether': nether, 'ocean': ocean, 'stone': stone, 'wood': wood, 'misc': misc}[GROUP]()
