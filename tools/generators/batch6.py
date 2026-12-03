"""Batch 6: birch and cherry sets, 16 concrete and 16 terracotta colours, calcite, dripstone, smooth basalt, blackstone,
honeycomb block, melon. labPBR, seamless. Resolution from VN.
Usage: python3 batch6.py OUT group [names...]   groups: wood concrete terracotta stone misc"""
import os, sys, json, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scanlib import *
import common
import batch2 as b2
import batch3 as b3
import batch4 as b4
OUT, GROUP = sys.argv[1], sys.argv[2]; ONLY = set(sys.argv[3:])
want = lambda n: not ONLY or n in ONLY
yy, xx = (np.mgrid[0:N, 0:N].astype(np.float32) + 0.5)
pf, recolor, saveit = b2.pf, b2.recolor, b2.saveit
VC = json.load(open(os.path.join(common.DL, 'vcol.json')))          # average colour of each vanilla texture: the target hue
DYES = ['white', 'orange', 'magenta', 'light_blue', 'yellow', 'lime', 'pink', 'gray', 'light_gray', 'cyan', 'purple', 'blue', 'brown', 'green', 'red', 'black']
def put(alb, h, r, ao, name, f0=10.0, por=0.0, sss=0.0, emis=None):
    m = finish(np.clip(alb, 0, 1), h, np.clip(r, 0.02, 1), ao, f0=f0, por=por, sss=sss, emis=emis); save(m, OUT, name)
def wrapd(px, py):
    return (xx - px + N / 2) % N - N / 2, (yy - py + N / 2) % N - N / 2
def dashes(seed, n, len_mm, h_mm, region=None):
    """Horizontal lenticel dashes (birch and cherry bark): a soft mask."""
    rng = np.random.default_rng(seed); m = np.zeros((N, N), np.float32)
    for _ in range(n):
        px, py = rng.uniform(0, N, 2); L = rng.uniform(*len_mm) / MMP / 2; H = rng.uniform(*h_mm) / MMP / 2
        x0, y0 = int(px - L - 3), int(py - H - 3); xs = (x0 + np.arange(int(2 * L + 7))) % N; ys = (y0 + np.arange(int(2 * H + 7))) % N
        u = (np.arange(len(xs))[None, :] + x0 + 0.5 - px) / L; v = (np.arange(len(ys))[:, None] + y0 + 0.5 - py) / H
        d = np.sqrt(u ** 2 + (v * (1 + 0.6 * u ** 2)) ** 2); sub = np.ix_(ys, xs); m[sub] = np.maximum(m[sub], sst(1.0, 0.6, d))
    return m

# ================================================================== WOOD: birch and cherry
def wood():
    import planks
    if want('birch_planks'):
        t = planks.planks_tile(8, seed=2008); t = t if t.shape[0] == N else resize(t, N)
        saveit(recolor(t[..., :3], (0.78, 0.70, 0.53)), t[..., 4], t[..., 3], t[..., 5], 'birch_planks', por=12)
    if want('cherry_planks'):
        t = planks.planks_tile(9, seed=2009); t = t if t.shape[0] == N else resize(t, N)
        saveit(recolor(t[..., :3], (0.80, 0.60, 0.56)), t[..., 4], t[..., 3], t[..., 5], 'cherry_planks', por=12)
    if want('birch_log'):
        B = b3.sq_tile('bark_platanus', 300, 300, 2048); lum = B[..., :3].mean(-1); lum = lum / lum.mean()
        alb = np.array([0.86, 0.85, 0.80]) * (1 + 0.25 * (lum - 1))[..., None] * (1 + 0.04 * pf(601, 30))[..., None]
        peel = sst(1.4, 2.0, pf(602, 25, 0.3, 1.0)); alb = alb * (1 - 0.35 * peel[..., None]) + np.array([0.70, 0.55, 0.42]) * 0.35 * peel[..., None]
        d = dashes(603, 420, (15, 70), (2, 5)); scar = sst(1.9, 2.4, pf(604, 22) + 0.6 * pf(605, 5)) * sst(0, 1, pf(606, 80))
        black = np.clip(np.maximum(d * 0.9, scar), 0, 1)
        alb = alb * (1 - black[..., None]) + np.array([0.08, 0.07, 0.07]) * black[..., None]
        h = height_mm(B[..., 4], 4.0, 200) - 2.0 * d - 3.0 * scar + 0.5 * peel
        saveit(alb, h, np.where(black > 0.5, 0.85, 0.55), B[..., 5], 'birch_log', por=20)
    if want('cherry_log'):
        B = b3.sq_tile('bark_platanus', 900, 1200, 2048); lum = B[..., :3].mean(-1); lum = lum / lum.mean()
        alb = np.array([0.24, 0.16, 0.15]) * (1 + 0.45 * (lum - 1))[..., None]
        d = dashes(611, 520, (20, 90), (2.5, 6))
        alb = alb * (1 - d[..., None]) + np.array([0.55, 0.42, 0.34]) * (0.8 + 0.2 * pf(612, 2))[..., None] * d[..., None]
        bands = 0.5 + 0.5 * np.sin(yy / N * 2 * np.pi * 9 + 0.6 * pf(613, 100)); alb = alb * (0.9 + 0.1 * bands[..., None])
        saveit(alb, height_mm(B[..., 4], 6.0, 200) + 1.2 * d, np.clip(B[..., 3] * 0.8, 0.35, 0.9), B[..., 5], 'cherry_log', por=20)
    if want('birch_log_top'):
        a, h, r, p = b2.end_grain(908, 'bark_platanus', (0.80, 0.70, 0.52), True, (1.6, 1.6, 1.5)); saveit(a, h, r, np.ones((N, N)), 'birch_log_top', por=p)
    if want('cherry_log_top'):
        a, h, r, p = b2.end_grain(909, 'bark_platanus', (0.78, 0.55, 0.50), True, (0.45, 0.32, 0.30)); saveit(a, h, r, np.ones((N, N)), 'cherry_log_top', por=p)
    if want('stripped_birch_log'):
        T = sq_tile_any('oak_veneer_01', 2238, ox=600, oy=900)
        saveit(recolor(T[..., :3], (0.80, 0.70, 0.52)), height_mm(T[..., 4], 1.5, hp=0), np.clip(T[..., 3] * 0.95, 0.4, 1), np.ones((N, N)), 'stripped_birch_log', por=14)
    if want('stripped_cherry_log'):
        T = np.ascontiguousarray(np.rot90(sq_tile_any('cherry_veneer', 2238))); c = recolor(T[..., :3], (0.80, 0.56, 0.52)); lm = c.mean(-1, keepdims=True)
        saveit(np.clip(lm + (c - lm) * 1.0 + (lm - lm.mean()) * 1.6, 0, 1), height_mm(T[..., 4], 1.5, hp=0), np.clip(T[..., 3] * 0.95, 0.4, 1), np.ones((N, N)), 'stripped_cherry_log', por=14)
    if want('stripped_birch_log_top'):
        a, h, r, p = b2.end_grain(958, 'bark_platanus', (0.80, 0.70, 0.52), False); saveit(a, h, r, np.ones((N, N)), 'stripped_birch_log_top', por=p)
    if want('stripped_cherry_log_top'):
        a, h, r, p = b2.end_grain(959, 'bark_platanus', (0.78, 0.55, 0.50), False); saveit(a, h, r, np.ones((N, N)), 'stripped_cherry_log_top', por=p)
    if want('birch_leaves'): b3.leaves('birch_leaves', 'small', (0.80, 1.0, 0.55), 0.36, 820, 306)
    if want('cherry_leaves'):
        rng = np.random.default_rng(620); Lf = b4.sprites('peri', 'leaf'); Fl = b4.sprites('peri', 'flower')
        Ly = b4.Layer(N, N, bg=(0.06, 0.04, 0.04))
        H, ID, SS, DR = b4.strands(621, 6, rng.uniform(0, 6.28), 3.0, 3.0, 5.0, length=(0.5, 0.9), wig=0.9, zrange=(-30, -18), weave=4)
        tw = H > -1e8; ta, _, _ = b4.bark_on_strands(H, ID, SS, DR, b4.bark_tex(), (0.24, 0.16, 0.15), 3.0)
        Ly.alb[tw] = ta[tw]; Ly.hg[tw] = H[tw]; Ly.a[tw] = 1; Ly.r[tw] = 0.7
        for z in np.sort(rng.random(900)):
            if rng.random() < 0.14:
                Ly.stamp(Lf[int(rng.integers(len(Lf)))], rng.uniform(0, N), rng.uniform(0, N), rng.uniform(70, 100) / MMP, rng.uniform(0, 360),
                         col=np.array([0.22, 0.32, 0.10]) * rng.uniform(0.8, 1.2), z=-35 * (1 - z), sss=0.7, rough=lambda R: np.clip(R * 0.6, 0.2, 0.6), ao=0.45 + 0.55 * z)
            else:
                rgb, m, rg = Fl[int(rng.integers(len(Fl)))]; lum = rgb.mean(-1, keepdims=True); eye = sst(0.75, 0.9, lum[..., 0])
                pink = np.array([0.95, 0.62, 0.76]) * rng.uniform(0.85, 1.05) * np.clip(0.55 + 0.6 * lum / max(float(lum.mean()), 1e-3), 0, 1.3)
                pink = pink * (1 - eye[..., None]) + np.array([0.95, 0.85, 0.55]) * eye[..., None]
                Ly.stamp((np.clip(pink, 0, 1), m, rg), rng.uniform(0, N), rng.uniform(0, N), rng.uniform(42, 62) / MMP, rng.uniform(0, 360),
                         z=-35 * (1 - z), sss=0.75, rough=0.5, relief=2.5, ao=0.5 + 0.5 * z)
        print('cherry_leaves coverage', round(float((Ly.a > 0.5).mean()), 3), flush=True); b4.save_layer(Ly, 'cherry_leaves')
def sq_tile_any(name, size, ox=300, oy=300, m=240):
    T = load(name); H, W = T.shape[:2]; size = min(size, H - m - oy, W - m - ox); return tile(T, ox, oy, size, m=m)

# ================================================================== CONCRETE AND TERRACOTTA (16 colours each)
def concrete():
    T = tile(load('concrete_floor_worn_001'), 0, 0, 4096)
    for i, c in enumerate(DYES):
        nm = f'{c}_concrete'
        if not want(nm): continue
        sh = (int(N * 0.37 * i) % N, int(N * 0.61 * i) % N); A = np.roll(T, sh, (0, 1))
        lum = A[..., :3].mean(-1); lum = lum / lum.mean(); k = 0.35 if c not in ('black', 'white') else 0.25
        tgt = srgb2lin(np.asarray(VC[nm], np.float32)); col = lin2srgb(np.clip(tgt * (1 + k * (lum - 1))[..., None] * (1 + 0.03 * pf(700 + i, 60))[..., None], 0, 1))
        rng = np.random.default_rng(710 + i); pits = np.zeros((N, N))                       # bug holes: small air pockets in cast concrete
        for _ in range(140):
            px, py = rng.uniform(0, N, 2); rad = rng.uniform(0.6, 2.2) / MMP
            if rad < 1.5: continue
            sl = (slice(max(int(py - rad - 2), 0), min(int(py + rad + 3), N)), slice(max(int(px - rad - 2), 0), min(int(px + rad + 3), N)))
            pits[sl] = np.maximum(pits[sl], sst(1.0, 0.7, np.hypot(xx[sl] - px, yy[sl] - py) / rad))
        col = col * (1 - 0.35 * pits[..., None])
        put(col, height_mm(A[..., 4], 0.8, 60) - 1.2 * pits, np.clip(0.62 + 0.3 * (A[..., 3] - A[..., 3].mean()), 0.45, 0.85), A[..., 5] * 0.5 + 0.5, nm, por=12)
def terracotta():
    for i, c in enumerate(DYES):
        nm = f'{c}_terracotta'
        if not want(nm): continue
        T = b3.sq_tile('clay_plaster', 200 + (i % 4) * 400, 200 + (i // 4) * 300, 2048)
        a = recolor(T[..., :3], tuple(VC[nm])); lum = a.mean(-1, keepdims=True); a = lum + (a - lum) * 1.05
        put(a, height_mm(T[..., 4], 2.0), np.clip(T[..., 3], 0.6, 1), T[..., 5], nm, por=12)

# ================================================================== STONES
def rk(name, tint, depth, hp=80, ox=0, oy=0, size=4096, k=1.0):
    T = tile(load(name), ox, oy, size) if size < 4096 else tile(load(name), 0, 0, 4096)
    a = recolor(T[..., :3], tint); lum = a.mean(-1, keepdims=True); a = lum + (a - lum) * k
    return a, height_mm(T[..., 4], depth, hp), T[..., 3], T[..., 5]
def stone():
    if want('calcite'):
        a, h, r, ao = rk('marble_rock_01', (0.86, 0.86, 0.83), 4.0, 120, k=0.6); a = a.mean() + (a - a.mean()) * 0.45; put(a, h, np.clip(r, 0.6, 0.95), ao, 'calcite', por=20)
    if want('dripstone_block'):
        a, h, r, ao = rk('sandstone_cracks', (0.52, 0.41, 0.34), 5.0)
        flow = pf(631, 40, 0.2, 1.0); a = a * (1 + 0.05 * flow[..., None]); put(a, h + 0.6 * flow, r, ao, 'dripstone_block', por=24)
    if want('smooth_basalt'):
        a, h, r, ao = rk('rock_05', (0.28, 0.28, 0.30), 1.2, 150, k=0.4); a = a.mean((0, 1)) + (a - a.mean((0, 1))) * 0.5; put(a, h, np.clip(r * 0.85, 0.4, 0.8), ao * 0.5 + 0.5, 'smooth_basalt', por=6)
    if want('blackstone') or want('blackstone_top'):
        a, h, r, ao = rk('rock_05', (0.16, 0.145, 0.17), 7.0, k=0.8)
        if want('blackstone'): put(a, h, r, ao, 'blackstone', por=10)
        if want('blackstone_top'):
            C = tile(load('mud_cracked_dry_03'), 0, 0, 4096); ch = height_mm(C[..., 4], 6.0, 120); crack = sst(-4.2, -6.0, ch)
            put(a * (1 - 0.55 * crack[..., None]), h - 4.0 * crack, r, ao, 'blackstone_top', por=10)

# ================================================================== HONEYCOMB, MELON
def honeycomb():
    cols, rows = 40, 46                                          # hexagonal cells about 14 mm across (squashed a touch to tile exactly)
    w, hh = N / cols, N / rows; P = np.array([((i + 0.5 * (j % 2)) * w, j * hh) for j in range(rows) for i in range(cols)], np.float64)
    T = np.concatenate([P + np.array([dx, dy]) * N for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    d, idx = cKDTree(T).query(np.stack([xx.ravel(), yy.ravel()], -1), k=2, workers=4)
    e = ((d[:, 1] - d[:, 0]) / 2 * MMP).reshape(N, N); cid = (idx[:, 0] % len(P)).reshape(N, N); rng = np.random.default_rng(641)
    wall = sst(0.9, 0.35, e); capped = (rng.random(len(P)) < 0.35)[cid] * sst(-0.6, 0.6, pf(642, 120))[..., None][..., 0]
    honey = np.array([0.72, 0.38, 0.06]) * rng.uniform(0.75, 1.15, len(P))[cid][..., None]
    wax = np.array([0.88, 0.64, 0.22]) * (1 + 0.06 * pf(643, 2))[..., None]; cap = np.array([0.92, 0.80, 0.50]) * (1 + 0.05 * pf(644, 1))[..., None]
    cell = honey * (1 - capped[..., None]) + cap * capped[..., None]
    alb = cell * (1 - wall[..., None]) + wax * wall[..., None]
    meniscus = np.sqrt(np.clip(e / 6, 0, 1))
    h = 1.5 * wall - (1 - wall) * (2.0 * (1 - capped) + 0.3 * capped) + 0.6 * capped * meniscus
    r = np.where(wall > 0.5, 0.45, np.where(capped > 0.5, 0.7, 0.04))
    put(alb, h, r, np.ones((N, N)), 'honeycomb_block', f0=np.where((wall < 0.5) & (capped < 0.5), 9.0, 10.0), sss=0.6, por=0)
def melon_skin(u, seed):
    stripe = sst(0.15, -0.15, np.cos(u * 2 * np.pi) + 0.35 * pf(seed, 8) + 0.2 * pf(seed + 1, 2)) * 0.85
    base = np.array([0.50, 0.60, 0.18]) * (1 + 0.08 * pf(seed + 2, 20))[..., None]; dark = np.array([0.12, 0.26, 0.07])
    speck = sst(2.0, 2.5, pf(seed + 3, 0.7)); alb = base * (1 - stripe[..., None]) + dark * stripe[..., None]
    return alb * (1 - 0.2 * speck[..., None]) + np.array([0.70, 0.78, 0.40]) * 0.2 * speck[..., None], stripe
def misc():
    if want('honeycomb_block'): honeycomb()
    if want('melon_side'):
        u = xx / N * 6 + 0.05 * pf(651, 300); alb, s = melon_skin(u, 652)
        put(alb, 3 * np.cos(xx / N * 2 * np.pi * 3) + 0.3 * pf(653, 2), 0.38 + 0.05 * s, np.ones((N, N)), 'melon_side', sss=0.25, por=4)
    if want('melon_top'):
        rad = np.hypot(xx - N / 2, yy - N / 2) / N; ang = np.arctan2(yy - N / 2, xx - N / 2)
        alb, s = melon_skin(ang / (2 * np.pi) * 12 + 0.02 * pf(654, 200), 655); scar = sst(0.045, 0.03, rad)
        alb = alb * (1 - scar[..., None]) + np.array([0.45, 0.40, 0.25]) * (0.8 + 0.3 * pf(656, 1))[..., None] * scar[..., None]
        put(alb, 4 * sst(0.0, 0.35, rad) * -1 + 2 * scar, np.where(scar > 0.5, 0.8, 0.38), np.ones((N, N)), 'melon_top', sss=0.25, por=4)

if __name__ == '__main__':
    {'wood': wood, 'concrete': concrete, 'terracotta': terracotta, 'stone': stone, 'misc': misc}[GROUP]()
