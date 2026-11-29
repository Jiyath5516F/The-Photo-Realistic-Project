"""Common survival blocks, photoreal labPBR 1K (built at 2048 = 1 block)."""
import os, sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scanlib import *
OUT = sys.argv[1]; group = sys.argv[2]
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
STEEL = np.array([197, 198, 200]) / 255; GOLD = np.array([255, 226, 157]) / 255; COPPER = np.array([250, 208, 192]) / 255

def save_e(m, name, emis=None):
    m['emis'] = emis; save(m, OUT, name)

def natural(src, depth, por, f0=10.0, hp=80, crop=None, post=None, sss=0.0, name=None):
    T = tile(load(src), *(crop or (0, 0, 4096)))
    alb, h, r, ao = T[..., :3], height_mm(T[..., 4], depth, hp), T[..., 3], T[..., 5]
    if post: alb, h, r = post(alb, h, r, T)
    save_e(finish(alb, h, r, ao, f0=f0, por=por, sss=sss), name or src)
    return alb, h, r, ao

def stone_base():
    T = tile(load('rock_01'), 0, 0, 4096)
    return desat(T[..., :3], 0.35) * 1.05, height_mm(T[..., 4], 6.0), T[..., 3], T[..., 5]
def deepslate_base(src='dark_rock'):
    T = tile(load(src), 0, 0, 4096)
    return desat(T[..., :3], 0.25) * np.array([0.95, 0.98, 1.04]) * 1.15, height_mm(T[..., 4], 10.0, 150), T[..., 3], T[..., 5]

def voronoi(cell, seed):
    cell = cell * K; rng = np.random.default_rng(seed); k = int((N / cell) ** 2)
    pts = rng.random((k, 2)) * N; tiles = np.concatenate([pts + np.array([dx, dy]) * N for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    d, i = cKDTree(tiles).query(np.stack([xx.ravel(), yy.ravel()], -1), k=2)
    lab = (i[:, 0] % k).reshape(N, N); edge = (d[:, 1] - d[:, 0]).reshape(N, N)
    return lab, edge, pts, tiles[i[:, 0]].reshape(N, N, 2)

# mineral definitions: (grain px, colour list, rough, f0 code, emission, facet mm)
ORES = {
    'coal':     dict(cell=46, cols=[(0.035, 0.035, 0.04), (0.06, 0.06, 0.065)], rough=0.32, f0=12, rise=2.2),
    'iron':     dict(cell=40, cols=[(0.72, 0.47, 0.30), (0.62, 0.36, 0.22), (0.80, 0.60, 0.42)], rough=0.72, f0=11, rise=1.8),
    'copper':   dict(cell=40, cols=[(0.20, 0.55, 0.38), (0.15, 0.45, 0.33)], rough=0.6, f0=10, rise=1.8, metal=(COPPER, 0.5, 0.3)),
    'gold':     dict(cell=28, cols=[(0.90, 0.88, 0.84), (0.82, 0.80, 0.76)], rough=0.35, f0=12, rise=1.6, metal=(GOLD, 0.55, 0.22)),
    'redstone': dict(cell=36, cols=[(0.78, 0.07, 0.04), (0.6, 0.03, 0.02), (0.9, 0.18, 0.08)], rough=0.28, f0=14, rise=2.0, emis=0.16),
    'lapis':    dict(cell=42, cols=[(0.09, 0.19, 0.62), (0.13, 0.27, 0.72), (0.06, 0.13, 0.48)], rough=0.5, f0=11, rise=1.8, metal=(np.array([0.86, 0.76, 0.45]), 0.12, 0.25)),
    'diamond':  dict(cell=60, cols=[(0.62, 0.96, 0.95), (0.48, 0.90, 0.92)], rough=0.05, f0=44, rise=3.0),
    'emerald':  dict(cell=55, cols=[(0.10, 0.72, 0.36), (0.06, 0.58, 0.28)], rough=0.08, f0=13, rise=3.0),
}
def ore(base, kind, name, seed):
    alb, h, r, ao = [x.copy() for x in base]; O = ORES[kind]; rng = np.random.default_rng(seed)
    lab, edge, pts, owner = voronoi(O['cell'], seed)
    # clusters of grains: cells whose seed falls inside a few lumpy cluster discs
    cl = np.zeros(len(pts), bool)
    for _ in range(int(rng.integers(3, 6))):
        c = rng.random(2) * N; rad = rng.uniform(0.07, 0.13) * N
        dd = np.hypot(*(((pts - c + N / 2) % N - N / 2).T)); cl |= dd < rad * (0.7 + 0.6 * rng.random(len(pts)))
    cl |= rng.random(len(pts)) < 0.003
    m = cl[lab] & (edge > 1.6 * K)
    # facets: every grain is a tilted plane
    tilt = rng.normal(0, 0.03, (len(pts), 2)) * (1000 / 2048) * 30
    dx, dy = xx - owner[..., 0], yy - owner[..., 1]
    facet = O['rise'] + tilt[lab, 0] * dx * MMP + tilt[lab, 1] * dy * MMP
    bev = np.clip(ndi.distance_transform_edt(m) * MMP / 1.2, 0, 1)
    hm = h + np.maximum(facet * 0.55, 0.3) * bev                          # set almost flush in the rock
    ci = rng.integers(0, len(O['cols']), len(pts)); cols = np.array(O['cols'])[ci] * rng.uniform(0.85, 1.12, (len(pts), 1))
    f0 = np.full((N, N), 11.0); por = np.full((N, N), 8.0); emis = np.zeros((N, N), np.float32)
    det = alb.mean(-1, keepdims=True) / np.maximum(ndi.gaussian_filter(alb.mean(-1), 6 * K)[..., None], 1e-3)   # rock texture carries into the mineral
    alb = np.where(m[..., None], cols[lab] * np.clip(det, 0.6, 1.4) ** 0.6, alb); r = np.where(m, O['rough'] + 0.05 * rng.standard_normal(len(pts))[lab], r)
    f0 = np.where(m, O['f0'], f0); por = np.where(m, 0, por); h = np.where(m, hm, h)
    if 'metal' in O:                                                     # native metal grains (copper / gold / pyrite)
        mc, frac, mr = O['metal']; mm = m & (rng.random(len(pts)) < frac)[lab]
        alb = np.where(mm[..., None], mc * rng.uniform(0.85, 1.0, (len(pts), 1))[lab], alb); r = np.where(mm, mr, r); f0 = np.where(mm, 255, f0)
    if 'emis' in O: emis = np.where(m, O['emis'] * (0.7 + 0.3 * bev), 0)
    # host rock darkens slightly round the vein (alteration halo)
    halo = ndi.gaussian_filter(m.astype(np.float32), 12 * K) * (~m)
    alb = alb * (1 - 0.25 * halo[..., None])
    save_e(finish(alb, h, r, ao, f0=f0, por=por), name, emis if 'emis' in O else None)

def bricks_from(base, rows, per_row, mortar_mm, bev_mm, name, mortar_col=(0.46, 0.45, 0.43), seed=3, depth=6.0):
    alb0, h0, r0, ao0 = base; rng = np.random.default_rng(seed)
    alb = np.zeros_like(alb0); h = np.zeros_like(h0); r = np.zeros_like(r0); ao = np.ones_like(ao0)
    dist = np.zeros((N, N), np.float32); rh = N / rows; bw = N / per_row
    for k in range(rows):
        ys = slice(int(k * rh), int((k + 1) * rh)); off = (bw / 2) * (k % 2)
        yloc = yy[ys] - k * rh
        for j in range(per_row + 1):
            x0 = (j * bw + off) % N
            xloc = (xx[ys] - x0) % N
            inb = xloc < bw
            sx, sy = rng.integers(0, N, 2)
            src = lambda a: np.roll(np.roll(a, -int(sy), 0), -int(sx), 1)[ys]
            tone = rng.uniform(0.9, 1.08)
            alb[ys] = np.where(inb[..., None], src(alb0) * tone, alb[ys]); h[ys] = np.where(inb, src(h0), h[ys])
            r[ys] = np.where(inb, src(r0), r[ys]); ao[ys] = np.where(inb, src(ao0), ao[ys])
            d = np.minimum(np.minimum(xloc, bw - xloc), np.minimum(yloc, rh - yloc)) * MMP
            dist[ys] = np.where(inb, d, dist[ys])
    chip = ndi.gaussian_filter(np.random.default_rng(seed + 1).standard_normal((N, N)), 6 * K, mode='wrap') * 2.2
    de = dist - mortar_mm / 2 + chip * (dist < 8)
    joint = de <= 0
    edge = np.clip(de / bev_mm, 0, 1)
    h = np.where(joint, -depth - 0.8 + 0.5 * h0, h - depth * (1 - np.sqrt(1 - (1 - edge) ** 2)))
    mc = np.array(mortar_col) * (0.9 + 0.2 * ndi.gaussian_filter(np.random.default_rng(seed + 2).random((N, N)), 2 * K, mode='wrap'))[..., None]
    alb = np.where(joint[..., None], mc, alb); r = np.where(joint, 0.95, r)
    save_e(finish(alb, h, r, ao, f0=11, por=np.where(joint, 36, 10)), name)

def panel_metal(col, rough0, name, seed):
    rng = np.random.default_rng(seed)
    br = ndi.gaussian_filter(rng.standard_normal((N, N)), (0.6 * K, 40 * K), mode='wrap'); br /= br.std()
    sm = ndi.gaussian_filter(rng.standard_normal((N, N)), 50 * K, mode='wrap'); sm /= sm.std()
    b = 0.0625 * N; d = np.minimum(np.minimum(xx, N - 1 - xx), np.minimum(yy, N - 1 - yy))
    frame = d < b; ch = np.clip((d - b) / (18 * K), 0, 1); outer = np.clip(d / (14 * K), 0, 1)
    h = np.where(frame, 2.0 * np.sqrt(1 - (1 - outer) ** 2), -0.6 + 0.6 * ch) + 0.05 * br
    alb = col * (1 + 0.015 * br[..., None] + 0.02 * sm[..., None]); r = rough0 + 0.04 * br + 0.05 * np.clip(sm, 0, None)
    r = np.where(frame, rough0 + 0.08, r)
    for (cx, cy) in [(b / 2, b / 2), (N - b / 2, b / 2), (b / 2, N - b / 2), (N - b / 2, N - b / 2)]:
        rr = np.hypot(xx - cx, yy - cy); rv = rr < 22 * K; h = np.where(rv, 2.0 + 2.2 * np.sqrt(np.clip(1 - (rr / (22 * K)) ** 2, 0, 1)), h)
    save_e(finish(alb, h, np.clip(r, 0.08, 1), np.ones((N, N)), f0=255, por=0), name)

def furnace_front(on):
    C = tile(load('cobblestone_floor_06'), 300, 500, 2048, m=260)
    alb, h = desat(C[..., :3], 0.55) * 1.35, height_mm(C[..., 4], 28.0, hp=200); r, ao = C[..., 3].copy(), C[..., 5].copy()
    u, v = xx / N, yy / N
    open_ = (u > 0.25) & (u < 0.75) & (v > 0.5) & (v < 0.84)
    fr = (u > 0.2) & (u < 0.8) & (v > 0.45) & (v < 0.89) & ~open_
    bars = open_ & (np.abs(((u - 0.25) / 0.5 * 5) % 1 - 0.5) < 0.09)
    rng = np.random.default_rng(9); nz = ndi.gaussian_filter(rng.standard_normal((N, N)), 4 * K, mode='wrap')
    iron = np.array([0.11, 0.10, 0.095]) * (1 + 0.2 * nz[..., None])
    f0 = np.where(fr | bars, 10.0, 11.0); por = np.where(fr | bars, 0, 20.0); emis = np.zeros((N, N), np.float32)
    alb = np.where((fr | bars)[..., None], iron, alb); r = np.where(fr | bars, 0.55 + 0.1 * nz, r)
    h = np.where(fr, 4.0, h); h = np.where(bars, 2.0, h)
    inside = open_ & ~bars
    soot = np.array([0.03, 0.028, 0.026]); alb = np.where(inside[..., None], soot, alb); h = np.where(inside, -60.0, h); r = np.where(inside, 0.9, r)
    if on:
        lab, edge, pts, owner = voronoi(26, 17)
        heat = np.clip(1 - (0.84 - v) / 0.16, 0, 1)                           # coals at the bottom of the firebox
        coal = inside & (v > 0.74)
        glow_c = np.random.default_rng(5).random(len(pts))[lab]
        e = np.where(coal, (0.35 + 0.65 * glow_c) * np.clip(edge / (6 * K), 0, 1) ** 0.5, 0)
        flame = inside & ~coal
        fl = np.exp(-((v - 0.84) / 0.2) ** 2) * (0.6 + 0.4 * np.sin(u * 60 + nz * 3))
        e = np.maximum(e, np.where(flame, np.clip(fl, 0, 1) * 0.85, 0))
        col = np.array([1.0, 0.45, 0.08]) * (1 - e[..., None] * 0.3) + np.array([1.0, 0.85, 0.5]) * (e[..., None] * 0.3)
        alb = np.where((inside & (e > 0.05))[..., None], col, alb); emis = e.astype(np.float32)
        alb = np.where(fr[..., None], alb * (1 + 0.3 * np.exp(-((v - 0.9) / 0.05) ** 2))[..., None], alb)
    save_e(finish(alb, h, r, ao, f0=f0, por=por), 'furnace_front_on' if on else 'furnace_front', emis if on else None)

if group == 'natural':
    natural('dense_sand', 4.0, 64, name='sand', post=lambda a, h, r, T: (a * 1.08, h, r))
    natural('gravel_stones', 12.0, 30, name='gravel', post=lambda a, h, r, T: (desat(a, 0.6) * 1.15, h, r))
    natural('grey_plaster_03', 2.5, 50, name='clay', post=lambda a, h, r, T: (desat(a, 0.12) * np.array([0.93, 0.98, 1.08]) * 1.05, h, r))
    natural('snow_02', 6.0, 0, f0=5, sss=0.55, name='snow', post=lambda a, h, r, T: (np.clip(a * 1.04, 0, 0.95), h, np.clip(r * 0.9, 0.35, 1)))
    natural('farm_furrows', 30.0, 64, hp=0, name='farmland', post=lambda a, h, r, T: (a * 1.05, h, r))
    natural('farm_furrows', 30.0, 64, hp=0, name='farmland_moist', post=lambda a, h, r, T: (a * np.array([0.52, 0.5, 0.5]), h, np.clip(r * 0.55, 0.15, 1)))
    natural('rock_surface', 6.0, 10, name='andesite', post=lambda a, h, r, T: (desat(a, 0.2) * 1.1, h, r))
    natural('marble_rock_01', 6.0, 6, name='diorite', post=lambda a, h, r, T: (desat(a, 0.45) * 1.02, h, r))
    natural('rock_05', 6.0, 8, name='granite', post=lambda a, h, r, T: (np.clip(a.mean(-1, keepdims=True) * np.array([1.32, 0.95, 0.85]) * 1.05 + (a - a.mean(-1, keepdims=True)) * 0.5, 0, 1), h, r))
    natural('worn_rock_natural_01', 7.0, 40, name='sandstone',
            post=lambda a, h, r, T: (a * (1 + 0.06 * np.sin(yy / N * 2 * np.pi * 7 + ndi.gaussian_filter(np.random.default_rng(1).standard_normal((N, N)), (4 * K, 120 * K), mode='wrap') * 8))[..., None], h, r))
    natural('sandstone_cracks', 3.0, 40, name='sandstone_top')
    natural('sandstone_cracks', 3.0, 40, crop=(1100, 900, 2048), name='sandstone_bottom', post=lambda a, h, r, T: (a * 0.92, h, r))
elif group == 'stone':
    a, h, r, ao = deepslate_base(); save_e(finish(a, h, r, ao, f0=11, por=6), 'deepslate')
    a, h, r, ao = deepslate_base('dark_rock_02'); save_e(finish(a, h, r, ao, f0=11, por=6), 'deepslate_top')
    C = tile(load('cobblestone_floor_06'), 300, 500, 2048, m=260); hc = height_mm(C[..., 4], 28.0, hp=200); jn = 1 - sst(-22, -12, hc)
    save_e(finish(desat(C[..., :3], 0.25) * 0.85, hc, C[..., 3], C[..., 5], f0=11, por=6 + 30 * jn), 'cobbled_deepslate')
    D = tile(load('dark_rock_02'), 0, 0, 4096); dh = height_mm(D[..., 4], 9.0, 150)
    sheen = ndi.gaussian_filter(np.random.default_rng(4).standard_normal((N, N)), 90 * K, mode='wrap'); sheen = sst(0.5, 2.0, sheen / sheen.std())
    oa = np.array([0.028, 0.024, 0.036]) * (1 + 0.4 * D[..., :3].mean(-1, keepdims=True)) + np.array([0.04, 0.012, 0.07]) * sheen[..., None]
    save_e(finish(oa, dh, np.full((N, N), 0.12) + 0.08 * (1 - D[..., 5]), D[..., 5], f0=12, por=0), 'obsidian')
    sb = stone_base()
    bricks_from(sb, 4, 2, 7.0, 7.0, 'stone_bricks')
    a, h, r, ao = sb; u = np.minimum(np.minimum(xx, N - 1 - xx), np.minimum(yy, N - 1 - yy))
    g = np.exp(-((u - 0.06 * N) / (5 * K)) ** 2)
    hs = h * 0.25 - 1.5 * g; As = a * 1.06 * (1 - 0.18 * g[..., None]); rs = np.clip(r * 0.85, 0.3, 1)
    save_e(finish(As, hs, rs, ao, f0=11, por=6), 'smooth_stone')
    gm = np.exp(-((yy - N / 2) / (5 * K)) ** 2)
    save_e(finish(As * (1 - 0.18 * gm[..., None]), hs - 1.5 * gm, rs, ao, f0=11, por=6), 'smooth_stone_slab_side')
    T = tile(load('large_red_bricks'), 0, 0, 4096); hb = height_mm(T[..., 4], 9.0, 200); jb = 1 - sst(-7, -4, hb)
    save_e(finish(T[..., :3], hb, T[..., 3], T[..., 5], f0=11, por=20 + 16 * jb), 'bricks')
elif group == 'ores':
    sb = stone_base(); db = deepslate_base()
    for k, kind in enumerate(ORES):
        ore(sb, kind, f'{kind}_ore', 100 + k)
        ore(db, kind, f'deepslate_{kind}_ore', 200 + k)
elif group == 'metal':
    panel_metal(STEEL, 0.3, 'iron_block', 1)
    panel_metal(GOLD, 0.2, 'gold_block', 2)
    # diamond block: faceted gem tiles set in white metal
    lab, edge, pts, owner = voronoi(95, 31); rng = np.random.default_rng(31)
    tilt = rng.normal(0, 0.05, (len(pts), 2)) / K
    cell_h = 2.5 + (tilt[lab, 0] * (xx - owner[..., 0]) + tilt[lab, 1] * (yy - owner[..., 1])) * MMP * K
    seam = edge < 3.0 * K
    gem = np.array([0.6, 0.95, 0.95]) * rng.uniform(0.85, 1.05, (len(pts), 1))[lab]
    alb = np.where(seam[..., None], np.array([0.93, 0.92, 0.88]), gem); h = np.where(seam, 0.6, np.maximum(cell_h, 0.8))
    f0 = np.where(seam, 255, 44); r = np.where(seam, 0.3, 0.04)
    save_e(finish(alb, h, r, np.ones((N, N)), f0=f0, por=0), 'diamond_block')
    # coal block: compressed coal - real fractured rock relief, black with a vitreous lustre on the fracture faces
    D = tile(load('dark_rock_02'), 900, 600, 2800, m=300); ch = height_mm(D[..., 4], 7.0, 60)
    lab, edge, pts, owner = voronoi(110, 41); crack = edge < 2.5 * K
    lum = D[..., :3].mean(-1); gl = np.random.default_rng(41).random(len(pts))[lab]
    calb = (0.025 + 0.03 * (lum / lum.mean())[..., None]) * np.array([1.0, 1.0, 1.08])
    save_e(finish(np.where(crack[..., None], 0.012, calb), np.where(crack, ch - 2.5, ch), np.where(crack, 0.9, 0.22 + 0.25 * gl), D[..., 5], f0=12, por=np.where(crack, 10, 0)), 'coal_block')
elif group == 'furnace':
    furnace_front(False); furnace_front(True)
    C = tile(load('cobblestone_floor_06'), 300, 500, 2048, m=260)
    save_e(finish(desat(C[..., :3], 0.55) * 1.35, height_mm(C[..., 4], 28.0, hp=200), C[..., 3], C[..., 5], f0=11, por=20), 'furnace_side')
    a, h, r, ao = stone_base(); u = np.minimum(np.minimum(xx, N - 1 - xx), np.minimum(yy, N - 1 - yy)); g = np.exp(-((u - 0.06 * N) / (5 * K)) ** 2)
    save_e(finish(a * 0.98 * (1 - 0.2 * g[..., None]), h * 0.3 - 1.5 * g, np.clip(r * 0.9, 0.3, 1), ao, f0=11, por=8), 'furnace_top')
