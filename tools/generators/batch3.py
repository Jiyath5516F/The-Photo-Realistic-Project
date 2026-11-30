"""Batch 3: 50 more photoreal labPBR blocks (seamless). Resolution from VN.
Usage: python3 batch3.py OUT group [names...]   groups: wood stonework ground sandstones misc"""
import os, sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scanlib import *
import common
import batch2 as b2                                    # pf, recolor, end_grain, saveit, scan_tiled (import does not build anything)
OUT, GROUP = sys.argv[1], sys.argv[2]; ONLY = set(sys.argv[3:])
want = lambda n: not ONLY or n in ONLY
yy, xx = (np.mgrid[0:N, 0:N].astype(np.float32) + 0.5)
pf, recolor, saveit = b2.pf, b2.recolor, b2.saveit

def sq_tile(name, ox, oy, size_px, m=260):
    """Seamless crop of size_px (in 4K-scan pixels); clamps to the scan's real size (non-square scans)."""
    T = load(name); H, W = T.shape[:2]; size_px = min(size_px, H - m - oy, W - m - ox)
    return tile(T, ox, oy, size_px, m=m)

# ------------------------------------------------------------------ brick / tile layouts (return arrays, nothing saved)
def masonry(base, rows, per_row, mortar_mm, bev_mm, mortar_col, seed, depth=6.0, stagger=True, tone_var=(0.9, 1.08)):
    alb0, h0, r0, ao0 = base; rng = np.random.default_rng(seed)
    alb = np.zeros_like(alb0); h = np.zeros_like(h0); r = np.zeros_like(r0); ao = np.ones_like(ao0)
    dist = np.zeros((N, N), np.float32); cell = np.zeros((N, N), np.int32); rh = N / rows; bw = N / per_row; cid = 0
    for k in range(rows):
        ys = slice(int(round(k * rh)), int(round((k + 1) * rh))); off = (bw / 2) * (k % 2) if stagger else 0.0
        yloc = yy[ys] - k * rh
        for j in range(per_row + 1):
            x0 = (j * bw + off) % N; xloc = (xx[ys] - x0) % N; inb = xloc < bw
            sx, sy = rng.integers(0, N, 2); src = lambda a: np.roll(np.roll(a, -int(sy), 0), -int(sx), 1)[ys]
            tone = rng.uniform(*tone_var)
            alb[ys] = np.where(inb[..., None], src(alb0) * tone, alb[ys]); h[ys] = np.where(inb, src(h0), h[ys])
            r[ys] = np.where(inb, src(r0), r[ys]); ao[ys] = np.where(inb, src(ao0), ao[ys])
            d = np.minimum(np.minimum(xloc, bw - xloc), np.minimum(yloc, rh - yloc)) * MMP
            dist[ys] = np.where(inb, d, dist[ys]); cell[ys] = np.where(inb, cid, cell[ys]); cid += 1
    chip = ndi.gaussian_filter(np.random.default_rng(seed + 1).standard_normal((N, N)), 6 * K, mode='wrap') * 2.2
    de = dist - mortar_mm / 2 + chip * (dist < 8); joint = de <= 0; edge = np.clip(de / bev_mm, 0, 1)
    h = np.where(joint, -depth - 0.8 + 0.5 * h0, h - depth * (1 - np.sqrt(1 - (1 - edge) ** 2)))
    mc = np.array(mortar_col) * (0.9 + 0.2 * ndi.gaussian_filter(np.random.default_rng(seed + 2).random((N, N)), 2 * K, mode='wrap'))[..., None]
    alb = np.where(joint[..., None], mc, alb); r = np.where(joint, 0.95, r)
    return dict(alb=alb, h=h, r=r, ao=ao, joint=joint, dist=dist, cell=cell, por=np.where(joint, 36.0, 8.0))
def crack_cells(M, seed, frac=0.45, width_mm=1.5):
    """Real-looking fractures through a fraction of the bricks: wandering lines that start and end at brick edges."""
    rng = np.random.default_rng(seed); cells = np.unique(M['cell']); pick = rng.choice(cells, max(1, int(len(cells) * frac)), replace=False)
    w = pf(seed + 1, 3) * 0.25
    crack = np.zeros((N, N), np.float32)
    for c in pick:
        m = (M['cell'] == c) & ~M['joint']
        if not m.any(): continue
        ys_, xs_ = np.nonzero(m); cy, cx = ys_.mean(), xs_.mean(); ang = rng.uniform(0, np.pi)
        d = (xx - cx) * np.sin(ang) - (yy - cy) * np.cos(ang) + 12 * K * np.sin(((xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)) / (40 * K) + rng.uniform(0, 6)) + 20 * K * w
        crack = np.maximum(crack, sst(width_mm / MMP, 0, np.abs(d)) * m)
        br = sst(width_mm * 0.6 / MMP, 0, np.abs(d + 60 * K * np.sin((xx + yy) / (90 * K)))) * m * (rng.random() < 0.5)   # branch
        crack = np.maximum(crack, br * sst(0.0, 0.6, pf(seed + int(c) + 7, 30)))
    M['alb'] = M['alb'] * (1 - 0.85 * crack[..., None]); M['h'] = M['h'] - 4.0 * crack; M['r'] = np.maximum(M['r'], 0.9 * crack)
    return M
def moss_over(M, seed, amount=1.0):
    """Real moss (moss_wood scan) growing from mortar joints over brick edges."""
    MS = tile(load('moss_wood'), 600, 900, 2048, m=260)
    g = MS[..., :3]; lum = g.mean(-1, keepdims=True); det = lum / np.maximum(ndi.gaussian_filter(lum[..., 0], 8 * K, mode='wrap')[..., None], 1e-3)
    tone = pf(seed, 90); mcol = (np.array([0.13, 0.17, 0.06]) * (1 - sst(-1, 1.5, tone))[..., None] + np.array([0.24, 0.27, 0.10]) * sst(-1, 1.5, tone)[..., None]) * np.clip(det, 0.45, 1.7) ** 1.5
    dj = ndi.distance_transform_edt(~M['joint']).astype(np.float32) * MMP
    p1, p2 = pf(seed + 1, 40), pf(seed + 2, 8)
    reach = (3 + 14 * sst(-0.5, 1.8, p1)) * amount
    grow = np.maximum(M['joint'] * sst(-1.4, -0.3, p1), sst(reach, reach * 0.3, dj) * sst(-0.9, 0.6, p1))
    grow = np.maximum(grow, 0.9 * sst(1.6, 2.4, p1))
    cov = sst(0.35, 0.8, grow + 0.3 * p2 + 0.25 * (MS[..., 4] - 0.5)) * (0.75 + 0.25 * sst(-1, 1, p2))
    M['alb'] = M['alb'] * (1 - cov[..., None]) + mcol * cov[..., None]
    M['h'] = np.maximum(M['h'], M['h'] + cov * (1.2 + 2.5 * MS[..., 4])); M['r'] = M['r'] * (1 - cov) + 0.92 * cov
    M['por'] = np.where(cov > 0.5, 58, M['por']); M['sss'] = np.where(cov > 0.6, 0.3, 0.0)
    return M
def carve(M, depth_mm, mask, dark=0.18):
    """Chisel a relief into a block: mask 1 = cut away (soft-edged)."""
    m = ndi.gaussian_filter(mask.astype(np.float32), 1.2 * K, mode='wrap')
    M['h'] = M['h'] - depth_mm * m; M['alb'] = M['alb'] * (1 - dark * m[..., None]); M['ao'] = M['ao'] * (1 - 0.15 * m)
    return M
def frame(width_frac): u = np.minimum(np.minimum(xx, N - xx), np.minimum(yy, N - yy)) / N; return u
def savem(M, name, f0=11):
    saveit(np.clip(M['alb'], 0, 1), M['h'], M['r'], M['ao'], name, f0=f0, por=M.get('por', 8.0), sss=M.get('sss', 0.0))

# ------------------------------------------------------------------ rock bases (same scans and grades as the survival set)
def rock(name, desat_k, gain, depth=6.0, hp=80, tint=(1, 1, 1)):
    T = tile(load(name), 0, 0, 4096)
    return dict(alb=desat(T[..., :3], desat_k) * gain * np.asarray(tint), h=height_mm(T[..., 4], depth, hp), r=T[..., 3].copy(), ao=T[..., 5].copy())
def stone(): return rock('rock_01', 0.35, 1.05)
def deep(): return rock('dark_rock', 0.25, 1.15, 10.0, 150, (0.95, 0.98, 1.04))
def tup(D): return (D['alb'], D['h'], D['r'], D['ao'])

# ================================================================== WOOD: dark oak, jungle, acacia
WOODS = {'dark_oak': dict(plank=(0.25, 0.16, 0.08), strip=(0.36, 0.25, 0.14), top=(0.30, 0.20, 0.11), bark='jolcham_oak_bark_01', bark_tint=(0.62, 0.58, 0.52),
                          bark_desat=0.8, leaf=dict(shape='oak', tone=(0.62, 0.86, 0.50), scale=0.5, n=430), planks_seed=4),
         'jungle': dict(plank=(0.58, 0.40, 0.29), strip=(0.66, 0.46, 0.32), top=(0.62, 0.44, 0.30), bark='japanese_hackberry_bark', bark_tint=(0.82, 0.72, 0.58),
                        bark_desat=0.85, leaf=dict(shape='broad', tone=(0.70, 1.0, 0.52), scale=0.72, n=260), planks_seed=5),
         'acacia': dict(plank=(0.66, 0.35, 0.18), strip=(0.74, 0.40, 0.21), top=(0.70, 0.38, 0.20), bark='eucalyptus_bark', bark_tint=(0.62, 0.60, 0.56),
                        bark_desat=0.5, leaf=dict(shape='small', tone=(0.70, 0.86, 0.46), scale=0.32, n=900), planks_seed=6)}
_leaf_src = None
def leaf_sprites(shape, rng):
    global _leaf_src
    if _leaf_src is None:
        D = ld('island_leaves_leaves_diff_4k.png'); A = ld('island_leaves_leaves_alpha_4k.png'); A = A.mean(-1) if A.ndim == 3 else A
        RG = ld('island_leaves_leaves_rough_4k.png'); RG = RG.mean(-1) if RG.ndim == 3 else RG
        lab, n = ndi.label(A > 0.5); _leaf_src = (D, A, RG, lab, ndi.find_objects(lab))
    D, A, RG, lab, objs = _leaf_src; out = []
    for i, sl in enumerate(objs):
        if sl is None or sl[0].stop - sl[0].start < 300: continue
        rgb = D[sl]; a = (lab[sl] == i + 1).astype(np.float32) * A[sl]; rg = RG[sl]
        L = int(520 * K); Wd = int((300 if shape != 'broad' else 330) * K)
        rgb = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(rgb[..., c])).resize((Wd, L), Image.LANCZOS)) for c in range(3)], -1)
        a = np.asarray(Image.fromarray(a).resize((Wd, L), Image.LANCZOS)); rg = np.asarray(Image.fromarray(np.ascontiguousarray(rg)).resize((Wd, L), Image.LANCZOS))
        vv, uu = np.mgrid[0:L, 0:Wd] / np.array([L, Wd / 2])[:, None, None]; uu = uu - 1; vt = 1 - vv
        if shape == 'oak':
            env = np.sin(np.pi * np.clip(vt, 0, 1) ** 0.75) ** 0.6 * (0.45 + 0.55 * vt)
            env = env * (0.62 + 0.38 * np.abs(np.cos(np.pi * (4.5 * vt + rng.uniform(0, 0.4)))) ** 0.55) * 1.05
        elif shape == 'broad':                                   # glossy elliptical jungle leaf with a drip tip
            env = np.sin(np.pi * np.clip(vt, 0, 1) ** 0.85) ** 0.7 * (1 - 0.6 * sst(0.85, 1.0, vt))
        else:                                                    # small oval acacia leaflets
            env = 0.8 * np.sin(np.pi * np.clip(vt, 0, 1)) ** 0.9
        a = np.minimum(a, ndi.gaussian_filter((np.abs(uu) < env).astype(np.float32), 1.2 * K))
        out.append((rgb, a, rg))
    return out
def leaves(name, shape, tone, scale, n, seed):
    rng = np.random.default_rng(seed); sprites = leaf_sprites(shape, rng)
    alb = np.zeros((N, N, 3), np.float32) + np.array([0.035, 0.06, 0.025]); cov = np.zeros((N, N), np.float32)
    h = np.full((N, N), -40.0, np.float32); rough = np.full((N, N), 0.6, np.float32); ao = np.full((N, N), 0.5, np.float32)
    for z in np.sort(rng.random(n)):
        rgb, a, rg = sprites[int(rng.integers(0, len(sprites)))]
        sc = scale * rng.uniform(0.8, 1.2); ang = rng.uniform(0, 360)
        tn = np.asarray(tone) * rng.uniform(0.75, 1.1) if rng.random() < 0.88 else np.asarray(tone) * np.array([1.25, 1.0, 0.9])
        Lh, Lw = max(4, int(a.shape[0] * sc)), max(4, int(a.shape[1] * sc))
        C_ = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(rgb[..., c])).resize((Lw, Lh), Image.LANCZOS).rotate(ang, Image.BICUBIC, expand=True)) for c in range(3)], -1) * tn
        A_ = np.asarray(Image.fromarray(a).resize((Lw, Lh), Image.LANCZOS).rotate(ang, Image.BICUBIC, expand=True))
        R_ = np.asarray(Image.fromarray(np.ascontiguousarray(rg)).resize((Lw, Lh), Image.LANCZOS).rotate(ang, Image.BICUBIC, expand=True))
        hh, ww = A_.shape; lum = C_.mean(-1); det = lum - ndi.gaussian_filter(lum, 3 * K)
        ty, tx = np.mgrid[0:hh, 0:ww] - np.array([hh / 2, ww / 2])[:, None, None]
        lh = -35 * (1 - z) + (rng.uniform(-1, 1) * tx + rng.uniform(-1, 1) * ty) / max(hh, ww) * 8 + 18 * det
        x0, y0 = int(rng.integers(0, N)), int(rng.integers(0, N)); sub = np.ix_((y0 + np.arange(hh)) % N, (x0 + np.arange(ww)) % N); a_ = np.clip(A_, 0, 1)
        alb[sub] = alb[sub] * (1 - a_[..., None]) + C_ * a_[..., None]; h[sub] = h[sub] * (1 - a_) + lh * a_
        rough[sub] = rough[sub] * (1 - a_) + np.clip(R_ * (0.6 if shape == 'broad' else 0.85), 0.25, 0.9) * a_
        ao[sub] = ao[sub] * (1 - a_) + (0.45 + 0.55 * z) * a_; cov[sub] = np.maximum(cov[sub], a_)
    print(name, 'coverage', round(float((cov > 0.5).mean()), 3), flush=True)
    m = finish(np.clip(alb, 0, 1), h, rough, ao, f0=10, por=0, sss=np.where(cov > 0.5, 0.75, 0.0), alpha=cov); save(m, OUT, name)
def wood():
    import planks
    for w, S in WOODS.items():
        if want(f'{w}_planks'):
            t = planks.planks_tile(S['planks_seed'], seed=2000 + S['planks_seed'])
            if t.shape[0] != N: t = resize(t, N)
            saveit(recolor(t[..., :3], S['plank']), t[..., 4], t[..., 3], t[..., 5], f'{w}_planks', por=12)
        if want(f'{w}_log'):
            B = sq_tile(S['bark'], 200, 400, 2048)
            alb = desat(B[..., :3], S['bark_desat']) * np.asarray(S['bark_tint']) / max(float(B[..., :3].mean()), 1e-3) * 0.42
            saveit(alb, height_mm(B[..., 4], 20.0, 300), B[..., 3], B[..., 5], f'{w}_log', por=28)
        if want(f'{w}_log_top'):
            a, h, r, p = b2.end_grain(900 + S['planks_seed'], S['bark'], S['top'], True, S['bark_tint']); saveit(a, h, r, np.ones((N, N)), f'{w}_log_top', por=p)
        if want(f'stripped_{w}_log'):
            T = tile(load('oak_veneer_01'), 200 + 400 * (S['planks_seed'] - 4), 500, 2238, m=240)
            nz = ndi.gaussian_filter(np.random.default_rng(S['planks_seed']).standard_normal((N, N)), (220 * K, 18 * K), mode='wrap'); nz /= nz.std()
            facets = 0.6 * np.sin(xx / N * 2 * np.pi * 7 + 0.8 * nz)
            saveit(recolor(T[..., :3], S['strip']) * (1 + 0.03 * facets[..., None]), height_mm(T[..., 4], 1.5, hp=0) + facets,
                   np.clip(T[..., 3] * 0.95, 0.4, 1), np.ones((N, N)), f'stripped_{w}_log', por=14)
        if want(f'stripped_{w}_log_top'):
            a, h, r, p = b2.end_grain(950 + S['planks_seed'], S['bark'], S['strip'], False); saveit(a, h, r, np.ones((N, N)), f'stripped_{w}_log_top', por=p)
        if want(f'{w}_leaves'):
            L_ = S['leaf']; leaves(f'{w}_leaves', L_['shape'], L_['tone'], L_['scale'], L_['n'], 300 + S['planks_seed'])

# ================================================================== STONEWORK
def polished(base, name, seed, contrast=1.0):
    alb, h, r, ao = base['alb'], base['h'], base['r'], base['ao']
    mu = alb.mean((0, 1)); alb = mu + (alb - mu) * contrast
    d = np.minimum(np.minimum(xx, N - xx), np.minimum(yy, N - yy)) * MMP
    rim = sst(70, 62, d) * sst(52, 60, d)                                  # the slab joint 1/16 in from the edge (vanilla look)
    hh = 0.12 * h - 2.0 * rim - 2.5 * (1 - np.sqrt(1 - (1 - np.clip(d / 6, 0, 1)) ** 2))
    a2 = alb * (1 - 0.25 * rim[..., None]) * (1 + 0.04 * sst(60, 70, d))[..., None]
    rr = np.clip(0.22 + 0.35 * (r - r.mean()) + 0.12 * sst(1.2, 2.4, pf(seed, 6, 1.0, 0.05, 0.5)), 0.12, 0.7)   # polish + light swirl marks
    saveit(np.clip(a2, 0, 1), hh, rr, ao * 0.5 + 0.5, name, f0=12, por=2)
def stonework():
    if want('polished_andesite'): polished(rock('rock_surface', 0.2, 1.1), 'polished_andesite', 1)
    if want('polished_diorite'): polished(rock('marble_rock_01', 0.45, 1.02), 'polished_diorite', 2, contrast=0.4)
    if want('polished_granite'):
        T = tile(load('rock_05'), 0, 0, 4096); a = T[..., :3]; m = a.mean(-1, keepdims=True)
        polished(dict(alb=np.clip(m * np.array([1.32, 0.95, 0.85]) * 1.05 + (a - m) * 0.5, 0, 1), h=height_mm(T[..., 4], 6.0), r=T[..., 3], ao=T[..., 5]), 'polished_granite', 3)
    SB = lambda: masonry(tup(stone()), 4, 2, 7.0, 7.0, (0.46, 0.45, 0.43), 3)          # identical to stone_bricks
    if want('mossy_stone_bricks'): savem(moss_over(SB(), 41), 'mossy_stone_bricks')
    if want('cracked_stone_bricks'): savem(crack_cells(SB(), 42, 0.6), 'cracked_stone_bricks')
    if want('chiseled_stone_bricks'):
        M = masonry(tup(stone()), 2, 1, 7.0, 7.0, (0.46, 0.45, 0.43), 43, stagger=False)
        c = N / 2; rr = np.maximum(np.abs(xx - c), np.abs(yy - c)) / N
        ring = (np.abs(rr - 0.30) < 0.035) | (np.abs(rr - 0.17) < 0.03) | (np.abs(np.hypot(xx - c, yy - c) / N - 0.08) < 0.022)
        bar = (np.abs(yy - c) < 0.02 * N) & (rr < 0.36)
        savem(carve(M, 5.0, (ring | bar) & ~M['joint']), 'chiseled_stone_bricks')
    DM = (0.17, 0.17, 0.18)
    if want('deepslate_bricks'): savem(masonry(tup(deep()), 4, 2, 5.0, 4.0, DM, 51, depth=5.0), 'deepslate_bricks')
    if want('cracked_deepslate_bricks'): savem(crack_cells(masonry(tup(deep()), 4, 2, 5.0, 4.0, DM, 51, depth=5.0), 52, 0.55), 'cracked_deepslate_bricks')
    if want('deepslate_tiles'): savem(masonry(tup(deep()), 4, 4, 5.0, 3.0, DM, 53, depth=5.0, stagger=False, tone_var=(0.82, 1.12)), 'deepslate_tiles')
    if want('cracked_deepslate_tiles'):
        savem(crack_cells(masonry(tup(deep()), 4, 4, 5.0, 3.0, DM, 53, depth=5.0, stagger=False, tone_var=(0.82, 1.12)), 54, 0.5, 0.8), 'cracked_deepslate_tiles')
    if want('polished_deepslate'): polished(deep(), 'polished_deepslate', 55)
    if want('chiseled_deepslate'):
        M = masonry(tup(deep()), 1, 1, 6.0, 5.0, DM, 56, stagger=False); c = N / 2
        rr = np.maximum(np.abs(xx - c), np.abs(yy - c)) / N
        cut = ((rr > 0.12) & (rr < 0.20)) | ((rr > 0.30) & (rr < 0.36)) | (rr < 0.05)
        savem(carve(M, 6.0, cut & ~M['joint']), 'chiseled_deepslate')

# ================================================================== GROUND
def ground_scan(name, ox, oy, size, depth, recolor_to=None, gain=1.0, desat_k=1.0, hp=80):
    T = sq_tile(name, ox, oy, size); a = desat(T[..., :3], desat_k) * gain
    if recolor_to is not None: a = recolor(a, recolor_to)
    return dict(alb=a, h=height_mm(T[..., 4], depth, hp), r=T[..., 3].copy(), ao=T[..., 5].copy())
def dirt(): return ground_scan('forest_ground_06', 900, 1100, 2048, 7.0, gain=1.08)
def side_band(top_alb, top_h, top_r, band_mm, name, por_top, sss_top=0.0, seed=1):
    """Dirt side with a layer of the top material across the top edge (podzol / dirt path)."""
    D = dirt(); cap = (band_mm + 0.35 * band_mm * pf(seed, 30)) / MMP
    capm = sst(cap + 2 * K, cap - 2 * K, yy)
    shadow = np.exp(-np.maximum(yy - cap, 0) / (60 * K))
    alb = D['alb'] * (1 - 0.35 * shadow * (yy > cap))[..., None]
    alb = alb * (1 - capm[..., None]) + top_alb * capm[..., None]
    h = D['h'] * (1 - capm) + (top_h + 4.0) * capm; r = D['r'] * (1 - capm) + top_r * capm
    saveit(alb, h, r, D['ao'], name, por=np.where(capm > 0.5, por_top, 52), sss=np.where(capm > 0.5, sss_top, 0))
def ground():
    if want('coarse_dirt'): G = ground_scan('stony_dirt_path', 500, 500, 2048, 9.0, gain=1.0, desat_k=0.85); saveit(G['alb'], G['h'], G['r'], G['ao'], 'coarse_dirt', por=48)
    P = None
    if want('podzol_top') or want('podzol_side'):
        P = ground_scan('forrest_ground_03', 700, 700, 2048, 8.0, gain=0.95)
        if want('podzol_top'): saveit(P['alb'], P['h'], P['r'], P['ao'], 'podzol_top', por=40)
        if want('podzol_side'): side_band(P['alb'], P['h'], P['r'], 85, 'podzol_side', 40, seed=11)
    if want('rooted_dirt'): G = ground_scan('roots', 600, 600, 2400, 10.0, gain=1.02); saveit(G['alb'], G['h'], G['r'], G['ao'], 'rooted_dirt', por=48)
    if want('mud'):
        G = ground_scan('brown_mud_03', 400, 400, 3100, 6.0, gain=0.62, desat_k=0.9)
        wet = sst(-0.6, 1.0, pf(61, 25) - 0.6 * G['h'] / 6.0)                   # water collects in the low spots
        saveit(G['alb'] * (1 - 0.15 * wet[..., None]), G['h'], np.clip(0.42 - 0.3 * wet, 0.06, 1), G['ao'], 'mud', f0=np.where(wet > 0.6, 20, 10), por=np.where(wet > 0.6, 0, 64))
    PM = lambda: ground_scan('dry_mud_field_001', 900, 900, 1360, 3.0, recolor_to=(0.55, 0.42, 0.31))
    if want('packed_mud'):
        G = PM(); straw = sst(1.9, 2.4, pf(62, 4, 1.0, 0.15, 0.4)) + sst(1.9, 2.4, pf(63, 4, 1.0, 0.15, -0.9))   # chopped straw in the mud
        a = G['alb'] * (1 - np.clip(straw, 0, 1)[..., None]) + np.array([0.72, 0.60, 0.36]) * np.clip(straw, 0, 1)[..., None]
        saveit(a, G['h'] + 0.4 * np.clip(straw, 0, 1), G['r'], G['ao'], 'packed_mud', por=50)
    if want('mud_bricks'):
        G = PM(); savem(masonry(tup(G), 4, 2, 5.0, 3.0, (0.42, 0.33, 0.25), 64, depth=4.0), 'mud_bricks')
    if want('red_sand'): G = ground_scan('red_sand', 800, 800, 1365, 4.0, recolor_to=(0.70, 0.38, 0.17)); saveit(G['alb'], G['h'], G['r'], G['ao'], 'red_sand', por=64)
    PT = None
    if want('dirt_path_top') or want('dirt_path_side'):
        PT = ground_scan('park_sand', 600, 600, 2048, 3.0, recolor_to=(0.52, 0.41, 0.27))
        if want('dirt_path_top'): saveit(PT['alb'], PT['h'] * 0.7, np.clip(PT['r'] * 0.9, 0.5, 1), PT['ao'], 'dirt_path_top', por=45)
        if want('dirt_path_side'): side_band(PT['alb'], PT['h'] * 0.7, np.clip(PT['r'] * 0.9, 0.5, 1), 62.5 * 1.4, 'dirt_path_side', 45, seed=12)

# ================================================================== SANDSTONES
def sandstone_base(red=False):
    T = tile(load('worn_rock_natural_01'), 0, 0, 4096); a = recolor(T[..., :3], (0.64, 0.33, 0.16)) if red else T[..., :3]
    band = 1 + 0.06 * np.sin(yy / N * 2 * np.pi * 7 + pf(71 + red, 120, 30, 1) * 8)      # sedimentary bedding (periodic)
    return dict(alb=a * band[..., None], h=height_mm(T[..., 4], 6.0), r=T[..., 3].copy(), ao=T[..., 5].copy())
def cut_block(B, name, seed):
    d = np.minimum(np.minimum(xx, N - xx), np.minimum(yy, N - yy)) * MMP
    seam = sst(4, 0, np.abs(yy - N / 2) * MMP)                                         # the horizontal joint of cut sandstone
    h = 0.3 * B['h'] - 2.5 * (1 - np.sqrt(1 - (1 - np.clip(d / 6, 0, 1)) ** 2)) - 2.5 * seam
    saveit(B['alb'] * (1 - 0.25 * seam[..., None]), h, B['r'], B['ao'], name, por=40)
def chiseled(B, name, red):
    M = dict(alb=B['alb'].copy(), h=0.3 * B['h'], r=B['r'].copy(), ao=B['ao'].copy(), por=40.0)
    u, v = xx / N, yy / N
    band = (np.abs(v - 0.14) < 0.035) | (np.abs(v - 0.86) < 0.035)                     # carved friezes top and bottom
    zz = (np.abs(((u * 8) % 1) - 0.5) - 0.25) * 0.10                               # zigzag between the frieze lines
    zig = (np.abs(v - 0.23 - zz) < 0.010) | (np.abs(v - 0.77 + zz) < 0.010)
    c = np.hypot(u - 0.5, v - 0.5)
    if red:                                                                            # sunburst medallion
        ang = np.arctan2(v - 0.5, u - 0.5); motif = (np.abs(c - 0.2) < 0.022) | ((c > 0.06) & (c < 0.16) & (np.cos(ang * 12) > 0.6)) | (c < 0.04)
    else:                                                                              # stylised eye medallion
        motif = (np.abs(np.hypot((u - 0.5) / 1.6, v - 0.5) - 0.13) < 0.018) | (c < 0.05) | ((np.abs(v - 0.5) < 0.015) & (np.abs(u - 0.5) > 0.24) & (np.abs(u - 0.5) < 0.36))
    M = carve(M, 5.0, band | zig | motif, dark=0.38)
    d = np.minimum(np.minimum(xx, N - xx), np.minimum(yy, N - yy)) * MMP
    M['h'] = M['h'] - 2.5 * (1 - np.sqrt(1 - (1 - np.clip(d / 6, 0, 1)) ** 2)); savem(M, name)
def sandstones():
    if want('cut_sandstone'): cut_block(sandstone_base(), 'cut_sandstone', 1)
    if want('chiseled_sandstone'): chiseled(sandstone_base(), 'chiseled_sandstone', False)
    if want('red_sandstone'): B = sandstone_base(True); saveit(B['alb'], B['h'], B['r'], B['ao'], 'red_sandstone', por=40)
    if want('red_sandstone_top') or want('red_sandstone_bottom'):
        T = tile(load('sandstone_cracks'), 0, 0, 4096); a = recolor(T[..., :3], (0.66, 0.35, 0.17))
        if want('red_sandstone_top'): saveit(a, height_mm(T[..., 4], 3.0), T[..., 3], T[..., 5], 'red_sandstone_top', por=40)
        if want('red_sandstone_bottom'):
            T2 = tile(load('sandstone_cracks'), 1100, 900, 2048); saveit(recolor(T2[..., :3], (0.60, 0.32, 0.16)), height_mm(T2[..., 4], 3.0), T2[..., 3], T2[..., 5], 'red_sandstone_bottom', por=40)
    if want('cut_red_sandstone'): cut_block(sandstone_base(True), 'cut_red_sandstone', 2)
    if want('chiseled_red_sandstone'): chiseled(sandstone_base(True), 'chiseled_red_sandstone', True)

# ================================================================== MISC
def misc():
    if want('terracotta'):
        T = sq_tile('clay_plaster', 400, 400, 2048); a = recolor(T[..., :3], (0.60, 0.37, 0.27))
        saveit(a, height_mm(T[..., 4], 2.0), np.clip(T[..., 3], 0.6, 1), T[..., 5], 'terracotta', por=12)
    if want('moss_block'):
        MS = tile(load('moss_wood'), 600, 900, 2048, m=260); lum = MS[..., :3].mean(-1, keepdims=True)
        det = lum / np.maximum(ndi.gaussian_filter(lum[..., 0], 8 * K, mode='wrap')[..., None], 1e-3); tone = pf(81, 70)
        a = (np.array([0.16, 0.22, 0.06]) * (1 - sst(-1, 1.5, tone))[..., None] + np.array([0.27, 0.31, 0.10]) * sst(-1, 1.5, tone)[..., None]) * np.clip(det, 0.45, 1.7) ** 1.5
        cushions = pf(82, 35) + 0.5 * pf(83, 10)
        saveit(a, 3.0 * cushions + 2.0 * MS[..., 4], np.full((N, N), 0.93), MS[..., 5] * (0.8 + 0.2 * sst(-1, 1, cushions)), 'moss_block', por=60, sss=0.3)
    if want('tuff'):
        T = tile(load('rock_05'), 0, 0, 4096); a = T[..., :3]; m = a.mean(-1, keepdims=True)
        speck = sst(1.8, 2.4, pf(84, 1.2)); a = m * np.array([0.88, 0.90, 0.84]) * 1.0 + (a - m) * 0.15
        a = a * (1 - speck[..., None]) + np.array([0.78, 0.78, 0.74]) * speck[..., None]
        saveit(a, height_mm(T[..., 4], 7.0) - 0.6 * sst(1.8, 2.6, pf(85, 2.0)), T[..., 3], T[..., 5], 'tuff', por=30)

if __name__ == '__main__':
    {'wood': wood, 'stonework': stonework, 'ground': ground, 'sandstones': sandstones, 'misc': misc}[GROUP]()
