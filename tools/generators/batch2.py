"""Batch 2 blocks (labPBR, seamless): hay bale, spruce set, bookshelf, 16 wool, glass, ladder, chests.
Usage: python3 batch2.py OUT group [names...]   groups: hay spruce bookshelf wool glass ladder chest"""
import os, sys, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scanlib import *
import common
OUT, GROUP = sys.argv[1], sys.argv[2]; ONLY = set(sys.argv[3:])
yy, xx = (np.mgrid[0:N, 0:N].astype(np.float32) + 0.5)

def pf(seed, feat_mm, ax=1.0, ay=1.0, ang=0.0):
    fx = np.fft.fftfreq(N)[None, :].astype(np.float32); fy = np.fft.fftfreq(N)[:, None].astype(np.float32)
    c, s = np.cos(ang), np.sin(ang); u = fx * c + fy * s; v = -fx * s + fy * c; fpx = feat_mm / MMP
    g = np.exp(-0.5 * ((u * fpx * ax * 2 * np.pi) ** 2 + (v * fpx * ay * 2 * np.pi) ** 2)).astype(np.float32)
    z = np.real(np.fft.ifft2(np.fft.fft2(np.random.default_rng(seed).standard_normal((N, N)).astype(np.float32)) * g)).astype(np.float32)
    return (z - z.mean()) / (z.std() + 1e-9)
def scan_tiled(name, size_mm):
    T = load(name); reps = 2 ** max(0, int(round(np.log2(1000.0 / size_mm)))); return np.tile(resize(T, N // reps), (reps, reps, 1))
def recolor(alb, target):
    """Keep the scan's luminance detail, move its mean colour to `target` (sRGB)."""
    lin = srgb2lin(alb); m = lin.reshape(-1, 3).mean(0); t = srgb2lin(np.asarray(target, np.float32))
    return lin2srgb(np.clip(lin * (t / np.maximum(m, 1e-4)), 0, 1))
def board_piece(i, x0, y0, w, h):
    """w x h (output px) of real board i, from the 4096-per-metre board cache (resampled for other N)."""
    s = 4096.0 / N; W, H = int(round(w * s)), int(round(h * s))
    b = common.board(i); H = min(H, b.shape[0] - y0)
    p = np.asarray(b[y0:y0 + H][:, (x0 + np.arange(W)) % b.shape[1]], np.float32)
    return p if s == 1 else common.resize(p, w, int(round(H / s)))
def wood_strip(seed, length_px, width_px, vertical=False):
    rng = np.random.default_rng(seed); i = int(rng.integers(0, 9)); b = common.board(i)
    s = 4096.0 / N; y0 = int(rng.integers(60, max(61, b.shape[0] - int(width_px * s) - 60)))
    p = board_piece(i, int(rng.integers(0, b.shape[1])), y0, length_px, width_px)
    if p.shape[0] < width_px: p = np.concatenate([p, p[::-1]], 0)[:width_px]
    return np.ascontiguousarray(np.rot90(p, 1)) if vertical else p
def bevel_box(d_px, R_mm):
    t = np.clip(d_px * MMP / R_mm, 0, 1); return -R_mm * (1 - np.sqrt(1 - (1 - t) ** 2))
def saveit(alb, h, r, ao, name, f0=10.0, por=0.0, sss=0.0, alpha=None):
    m = finish(np.clip(alb, 0, 1), h, np.clip(r, 0.02, 1), ao, f0=f0, por=por, sss=sss, alpha=alpha); save(m, OUT, name)
def want(n): return not ONLY or n in ONLY

# ------------------------------------------------------------------ hay bale
def hay():
    T = tile(load('reed_roof_03'), 600, 1500, 1640, m=200)                 # 1 m of real thatch (below the ridge band)
    alb = recolor(T[..., :3], (0.74, 0.60, 0.30)); h = height_mm(T[..., 4], 9.0, 60); r = np.clip(T[..., 3] * 0.95, 0.6, 1)
    if want('hay_block_side'):
        a, hh, rr = alb.copy(), h.copy(), r.copy()
        for yc in (0.25, 0.75):                                            # two twisted sisal twine bands
            v = (yy - yc * N) * MMP; band = sst(7.5, 5.5, np.abs(v + 1.2 * np.sin(xx * MMP * 0.9)))
            twist = 0.5 + 0.5 * np.sin((xx * MMP + v * 1.6) * 2 * np.pi / 9.0)
            col = np.array([0.42, 0.20, 0.10]) * (0.75 + 0.45 * twist)[..., None]
            a = a * (1 - band[..., None]) + col * band[..., None]
            hh = np.maximum(hh, 3.0 * np.sqrt(np.clip(1 - (v / 7.0) ** 2, 0, 1)) * (0.8 + 0.3 * twist)) * band + hh * (1 - band)
            sh = sst(14, 6, np.abs(v)) * (1 - band); a = a * (1 - 0.35 * sh[..., None]); hh = hh - 2.0 * sh; rr = rr * (1 - band) + 0.8 * band
        saveit(a, hh, rr, T[..., 5], 'hay_block_side', por=40)
    if want('hay_block_top'):
        from scipy.spatial import cKDTree
        rng = np.random.default_rng(7); cell = 7.0 / MMP; k = int((N / cell) ** 2); pts = rng.random((k, 2)) * N
        tiles = np.concatenate([pts + np.array([dx, dy]) * N for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
        d, i = cKDTree(tiles).query(np.stack([xx.ravel(), yy.ravel()], -1), k=1, workers=4)
        d = (d * MMP).reshape(N, N); lab = (i % k).reshape(N, N)
        rad = rng.uniform(2.0, 3.2, k)[lab]; squash = rng.uniform(0.0, 1.0, k)[lab]
        tube = sst(rad + 0.25, rad - 0.1, d); hole = sst(rad * 0.30, rad * 0.45, d)   # cut straw tubes: rim + hollow
        top = recolor(np.ascontiguousarray(np.rot90(alb, 1)), (0.70, 0.56, 0.28))
        a = top * (1 - tube[..., None]) * 0.8 + (np.array([0.80, 0.67, 0.38]) * rng.uniform(0.8, 1.1, k)[lab][..., None]) * tube[..., None] * hole[..., None]
        a = a + np.array([0.40, 0.30, 0.13]) * (tube * (1 - hole))[..., None]
        h = -1.2 * (1 - tube) + np.rot90(h, 1) * 0.3 + tube * (1.2 * hole - 1.2 * (1 - hole) * (1 - squash))
        saveit(a, h, np.where(tube > 0.5, 0.55, 0.85), np.ones((N, N)), 'hay_block_top', por=40)

# ------------------------------------------------------------------ end grain (shared with oak)
def end_grain(seed, bark_scan, tint, bark=True, bark_tint=(1, 1, 1)):
    rng = np.random.default_rng(seed)
    yy_, xx_ = (np.mgrid[0:N, 0:N] + 0.5) / N - 0.5
    V = load('oak_veneer_01')
    p = 4.5; rho = (np.abs(xx_) ** p + np.abs(yy_) ** p) ** (1 / p); th = np.arctan2(yy_, xx_)
    wob = ndi.gaussian_filter(rng.standard_normal((N, N)), 60 * K, mode='wrap'); wob /= wob.std()
    prof = V[200:1400, :, :].mean(0); prof = prof - ndi.uniform_filter1d(prof, 400, axis=0, mode='wrap') + prof.mean(0)
    ri = ((rho + 0.0008 * wob) * 4096 * 1.1 + 300) % prof.shape[0]; i0 = np.floor(ri).astype(int); fr = (ri - i0)[..., None]
    P_ = prof[i0] * (1 - fr) + prof[(i0 + 1) % prof.shape[0]] * fr
    pc = P_[..., :3].mean((0, 1)); ring = pc + (P_[..., :3] - pc) * 1.9
    alb = recolor(ring, tint)
    alb *= (1 - 0.15 * sst(0.38, 0.06, rho))[..., None]
    h = height_mm(P_[..., 4], 1.2, hp=0); rough = np.full((N, N), 0.82); por = np.full((N, N), 42.0)
    pith = np.exp(-(rho / 0.012) ** 2); alb *= (1 - 0.55 * pith)[..., None]
    for _ in range(int(rng.integers(2, 4))):
        a = rng.uniform(-np.pi, np.pi); L = rng.uniform(0.1, 0.24); r0 = rng.uniform(0.02, 0.08)
        wig = 0.06 * np.sin(rho * rng.uniform(40, 70) + rng.uniform(0, 6)) + 0.03 * wob
        da = np.angle(np.exp(1j * (th - a - wig))) * rho
        w = 0.0016 * (1 - np.clip((rho - r0) / L, 0, 1)) ** 0.7 * sst(r0, r0 + 0.02, rho) * (rho < r0 + L)
        cr = np.exp(-(da / np.maximum(w, 1e-5)) ** 2) * (w > 0); alb *= (1 - 0.5 * cr)[..., None]; h -= 2.0 * cr
    edge = 0.462
    if bark:
        B0 = load(bark_scan); s_ = min(B0.shape[:2])
        B = tile(B0, 0, 0, 4096) if B0.shape[0] == B0.shape[1] else tile(B0, 0, 0, s_ - 300, m=280)   # non-square scans: seamless square crop
        bu = (th + np.pi) / (2 * np.pi) * N * 1.5; bv = (rho - edge) * N * 3.0
        Bs = common.sample_wrap(B, bu, bv)
        bm = sst(edge - 0.002, edge + 0.006, rho + 0.004 * wob)
        alb = alb * (1 - bm[..., None]) + Bs[..., :3] * np.asarray(bark_tint) * bm[..., None]
        h = h * (1 - bm) + (4.0 + height_mm(Bs[..., 4], 9.0, hp=0)) * bm; rough = rough * (1 - bm) + Bs[..., 3] * bm; por = por * (1 - bm) + 30 * bm
    else:
        h -= 2.5 * sst(0.47, 0.5, rho)
    return alb, h, rough, por

# ------------------------------------------------------------------ spruce
def spruce():
    if want('spruce_planks'):
        import planks
        t = planks.planks_tile(2)                                           # real boards, own layout; 4096 per metre
        if t.shape[0] != N: t = resize(t, N)
        saveit(recolor(t[..., :3], (0.40, 0.28, 0.17)), t[..., 4], t[..., 3], t[..., 5], 'spruce_planks', por=12)
    if want('spruce_log'):
        B = tile(load('pine_bark'), 800, 600, 2048, m=260)
        alb = desat(B[..., :3], 0.7) * np.array([0.95, 0.92, 0.9])
        saveit(alb, height_mm(B[..., 4], 20.0, 300), B[..., 3], B[..., 5], 'spruce_log', por=28)
    if want('spruce_log_top'):
        a, h, r, p = end_grain(31, 'pine_bark', (0.55, 0.40, 0.26), True, (0.75, 0.72, 0.70)); saveit(a, h, r, np.ones((N, N)), 'spruce_log_top', por=p)
    if want('stripped_spruce_log'):
        T = tile(load('oak_veneer_01'), 600, 900, 2238, m=240)
        nz = ndi.gaussian_filter(np.random.default_rng(5).standard_normal((N, N)), (220 * K, 18 * K), mode='wrap'); nz /= nz.std()
        facets = 0.6 * np.sin(xx / N * 2 * np.pi * 7 + 0.8 * nz)
        saveit(recolor(T[..., :3], (0.62, 0.46, 0.30)) * (1 + 0.03 * facets[..., None]), height_mm(T[..., 4], 1.5, hp=0) + facets,
               np.clip(T[..., 3] * 0.95, 0.4, 1), np.ones((N, N)), 'stripped_spruce_log', por=14)
    if want('stripped_spruce_log_top'):
        a, h, r, p = end_grain(32, 'pine_bark', (0.64, 0.48, 0.31), False); saveit(a, h, r, np.ones((N, N)), 'stripped_spruce_log_top', por=p)
    if want('spruce_leaves'):
        S2 = 2; W = N * S2; rng = np.random.default_rng(9)
        col = Image.new('RGB', (W, W)); cov = Image.new('L', (W, W), 0); hgt = Image.new('F', (W, W), -30.0)
        dc, dm, dh = ImageDraw.Draw(col), ImageDraw.Draw(cov), ImageDraw.Draw(hgt)
        px = 1.0 / MMP * S2                                                  # draw px per mm
        for z in np.sort(rng.random(950)):
            x0, y0 = rng.uniform(0, N), rng.uniform(0, N); ang = rng.uniform(0, 2 * np.pi); L = rng.uniform(110, 220)
            bend = rng.uniform(-0.4, 0.4); shade = 0.55 + 0.45 * z
            ts = np.linspace(0, 1, 40); a = ang + bend * ts
            cx = x0 + np.cumsum(np.cos(a)) * L / 40 / MMP; cy = y0 + np.cumsum(np.sin(a)) * L / 40 / MMP
            hz = -24 + 22 * z
            for o in ((0, 0), (-N, 0), (N, 0), (0, -N), (0, N)):
                pts = [((x + o[0]) * S2, (y + o[1]) * S2) for x, y in zip(cx, cy)]
                if not any(-200 < p[0] < W + 200 and -200 < p[1] < W + 200 for p in pts): continue
                stem = tuple(int(255 * c * shade) for c in (0.30, 0.22, 0.14)); dc.line(pts, fill=stem, width=max(1, int(1.6 * px)))
                dm.line(pts, fill=255, width=max(1, int(1.6 * px))); dh.line(pts, fill=hz, width=max(1, int(1.6 * px)))
                for j in range(1, 40):                                     # needles all round the twig, 12-18 mm long
                    for side in (-1, 1):
                        if rng.random() < 0.15: continue
                        na = a[j] + side * rng.uniform(0.6, 1.2); nl = rng.uniform(10, 18) * px
                        sx, sy = pts[j]; ex, ey = sx + np.cos(na) * nl, sy + np.sin(na) * nl
                        g = rng.uniform(0.75, 1.15) * shade
                        nc = tuple(int(255 * min(1, c * g)) for c in (0.15, 0.29, 0.17)) if rng.random() < 0.9 else tuple(int(255 * c * g) for c in (0.20, 0.27, 0.12))
                        dc.line([(sx, sy), (ex, ey)], fill=nc, width=max(1, int(1.5 * px))); dm.line([(sx, sy), (ex, ey)], fill=255, width=max(1, int(1.5 * px)))
                        dh.line([(sx, sy), (ex, ey)], fill=hz + 1.0, width=max(1, int(1.1 * px)))
        c_ = np.asarray(cov.resize((N, N), Image.BOX), np.float32) / 255
        a_ = np.asarray(col.resize((N, N), Image.BOX), np.float32) / 255 / np.maximum(c_[..., None], 1e-3)
        h_ = np.asarray(hgt.resize((N, N), Image.BOX), np.float32)
        print('spruce leaf coverage', round(float((c_ > 0.5).mean()), 3), flush=True)
        saveit(np.clip(a_, 0, 1), h_, np.full((N, N), 0.5), np.ones((N, N)), 'spruce_leaves', por=0, sss=np.where(c_ > 0.5, 0.55, 0.0), alpha=c_)

# ------------------------------------------------------------------ bookshelf
def bookshelf():
    rng = np.random.default_rng(12); U = N / 16.0
    alb = np.zeros((N, N, 3), np.float32); h = np.zeros((N, N), np.float32); r = np.full((N, N), 0.8, np.float32)
    f0 = np.full((N, N), 10.0, np.float32); ao = np.ones((N, N), np.float32)
    def wood(y0, y1, depth=0.0):
        p = wood_strip(int(rng.integers(1e6)), N, int(y1 - y0))
        alb[int(y0):int(y1)] = p[..., :3]; r[int(y0):int(y1)] = p[..., 3]
        dy = np.minimum(np.arange(int(y1 - y0)) + 0.5, int(y1 - y0) - 0.5 - np.arange(int(y1 - y0)))[:, None]
        h[int(y0):int(y1)] = depth + p[..., 4] + bevel_box(dy, 3.0)
    wood(0, 1 * U); wood(15 * U, 16 * U); wood(7.5 * U, 8.5 * U)
    L = common.scan_at_scale('brown_leather', 400) if hasattr(common, 'scan_at_scale') else None
    Lt = scan_tiled('brown_leather', 250)
    pal = [(0.30, 0.07, 0.06), (0.10, 0.13, 0.28), (0.10, 0.22, 0.13), (0.45, 0.30, 0.17), (0.07, 0.06, 0.06), (0.32, 0.20, 0.11),
           (0.48, 0.38, 0.24), (0.22, 0.10, 0.18), (0.36, 0.12, 0.06), (0.16, 0.18, 0.20)]
    for (r0, r1) in ((1 * U, 7.5 * U), (8.5 * U, 15 * U)):
        alb[int(r0):int(r1)] = np.array([0.04, 0.035, 0.03]); h[int(r0):int(r1)] = -40; r[int(r0):int(r1)] = 0.9
        x = 0.25 * U * rng.random()
        while x < N - 0.3 * U:
            w = rng.uniform(0.55, 1.35) * U
            if x + w > N - 0.15 * U: w = N - 0.15 * U - x
            if w < 0.35 * U: break
            hb = rng.uniform(0.70, 0.97) * (r1 - r0); top = r1 - hb
            xs, xe, ys = int(x), int(x + w), int(top)
            col = np.array(pal[int(rng.integers(len(pal)))]) * rng.uniform(0.8, 1.2)
            sub = (slice(ys, int(r1)), slice(xs, xe))
            uu = (np.arange(xe - xs) + 0.5) / max(xe - xs, 1) * 2 - 1
            spine = np.sqrt(np.clip(1 - uu ** 2, 0, 1))[None, :]
            lt = Lt[sub]
            c = col * np.clip(lt[..., :3].mean(-1, keepdims=True) / 0.35, 0.6, 1.5) * (0.75 + 0.35 * spine[..., None])
            vv = np.arange(int(r1) - ys)[:, None] / max(int(r1) - ys, 1)
            gold = (np.abs(vv - 0.1) < 0.012) | (np.abs(vv - 0.14) < 0.006) | (np.abs(vv - 0.88) < 0.012)
            if rng.random() < 0.6: gold = gold | ((np.abs(vv - 0.3) < 0.035) & (np.abs(uu)[None, :] < 0.45) & (np.sin(vv * 420 + np.sin(uu[None, :] * 9) * 2) > 0.55))
            gold = gold & np.ones_like(spine, bool)
            wear = sst(0.6, 0.98, np.abs(uu))[None, :] * 0.25
            c = c * (1 - wear[..., None]) + np.array([0.55, 0.45, 0.32]) * wear[..., None]
            alb[sub] = np.where(gold[..., None], np.array([0.85, 0.68, 0.38]), c); r[sub] = np.where(gold, 0.35, np.clip(lt[..., 3] * 0.9, 0.45, 0.9))
            f0[sub] = np.where(gold, 255, 10); h[sub] = -6 + 6 * spine + 0.3 * lt[..., 4] + 0.4 * gold
            ao[ys:ys + int(0.15 * U), xs:xe] *= 0.85
            x += w + rng.uniform(0.0, 0.08) * U
    saveit(alb, h, r, ao, 'bookshelf', f0=f0, por=np.where(f0 > 200, 0, 14))

# ------------------------------------------------------------------ wool
WOOL = {'white': (0.86, 0.86, 0.84), 'light_gray': (0.58, 0.58, 0.56), 'gray': (0.30, 0.31, 0.32), 'black': (0.06, 0.06, 0.07),
        'brown': (0.38, 0.24, 0.14), 'red': (0.60, 0.11, 0.10), 'orange': (0.85, 0.42, 0.10), 'yellow': (0.92, 0.78, 0.18),
        'lime': (0.45, 0.70, 0.12), 'green': (0.25, 0.37, 0.10), 'cyan': (0.10, 0.50, 0.55), 'light_blue': (0.35, 0.62, 0.85),
        'blue': (0.17, 0.22, 0.60), 'purple': (0.42, 0.17, 0.62), 'magenta': (0.72, 0.25, 0.68), 'pink': (0.92, 0.58, 0.70)}
def wool():
    T = scan_tiled('polar_fleece', 250); det = T[..., :3].mean(-1, keepdims=True); det = det / det.mean()
    lump = pf(77, 35); h = height_mm(T[..., 4], 2.0, 40) + 0.35 * lump
    for name, c in WOOL.items():
        if not want(f'{name}_wool'): continue
        alb = np.asarray(c) * np.clip(det / ndi.gaussian_filter(det, (20 * K, 20 * K, 0), mode='wrap'), 0.75, 1.25) ** 1.1 * (1 + 0.02 * lump[..., None])
        saveit(alb, h, np.full((N, N), 0.95), T[..., 5], f'{name}_wool', por=0, sss=0.35)

# ------------------------------------------------------------------ glass
def glass():
    d = np.minimum(np.minimum(xx, N - xx), np.minimum(yy, N - yy)) * MMP       # mm from the block edge
    edge = sst(7.0, 5.5, d)
    shade = 0.75 + 0.25 * sst(0, 6, d)
    alb = np.array([0.50, 0.64, 0.58]) * shade[..., None] * (1 + 0.04 * pf(5, 3))[..., None]
    h = -3.0 * (1 - np.sqrt(np.clip(1 - (1 - np.clip(d / 6, 0, 1)) ** 2, 0, 1)))
    saveit(alb, h, np.full((N, N), 0.03), np.ones((N, N)), 'glass', f0=10, por=0, sss=0.0, alpha=edge)

# ------------------------------------------------------------------ ladder
def ladder():
    U = N / 16.0; rng = np.random.default_rng(3)
    alb = np.zeros((N, N, 3), np.float32); h = np.full((N, N), -10.0, np.float32); r = np.full((N, N), 0.8, np.float32)
    a = np.zeros((N, N), np.float32); f0 = np.full((N, N), 10.0, np.float32)
    for x0 in (1.5 * U, 12.5 * U):                                         # rails (grain vertical)
        w = int(2 * U); p = wood_strip(int(rng.integers(1e6)), N, w, vertical=True)
        sl = (slice(0, N), slice(int(x0), int(x0) + w)); alb[sl] = p[..., :3] * 0.92; r[sl] = p[..., 3]
        dx = np.minimum(np.arange(w) + 0.5, w - 0.5 - np.arange(w))[None, :]; h[sl] = p[..., 4] + bevel_box(dx, 3.0); a[sl] = 1
    for yc in (2.0, 6.0, 10.0, 14.0):                                       # rungs, nailed over the rails
        hgt = int(1.4 * U); y0 = int(yc * U - hgt / 2); p = wood_strip(int(rng.integers(1e6)), int(12 * U), hgt)
        sl = (slice(y0, y0 + hgt), slice(int(2 * U), int(14 * U)))
        alb[sl] = p[..., :3]; r[sl] = p[..., 3]
        dy = np.minimum(np.arange(hgt) + 0.5, hgt - 0.5 - np.arange(hgt))[:, None]; h[sl] = 6 + p[..., 4] + bevel_box(dy, 3.0); a[sl] = 1
        for xn in (2.5, 13.5):
            rr = np.hypot(xx - xn * U, yy - yc * U) * MMP; m = rr < 4.5
            alb[m] = np.array([0.20, 0.19, 0.18]); r[m] = 0.5; f0[m] = 11; h[m] = 7 + 1.5 * np.sqrt(np.clip(1 - (rr[m] / 4.5) ** 2, 0, 1))
    saveit(alb, h, r, np.ones((N, N)), 'ladder', f0=f0, por=12, alpha=a)

# ------------------------------------------------------------------ chests (entity, box UV)
def chest():
    import mobs
    mobs.OUT = OUT
    PL = None
    def wood_mat(g, dark=1.0):
        nonlocal PL
        if PL is None:
            import planks; t = planks.planks_tile(3); PL = np.ascontiguousarray(t.astype(np.float32))
        mm = g['mm']; S = PL.shape[0] / 1000.0
        T = mobs.samp(PL, g['A'] * S * mm, g['B'] * S * mm, mm) if False else common.sample_wrap(PL, g['A'] * S, g['B'] * S)
        return mobs.L(g['s'].shape, T[..., :3] * dark, h=T[..., 4] * 0.6, r=T[..., 3], f0=10, por=12, ao=T[..., 5])
    def iron(g, Lr, m):
        R_ = mobs.samp(mobs.scan('rust_coarse_01', 700, g['mm']), g['A'], g['B'], g['mm'])
        rust = sst(1.5, 2.3, mobs.noise(91, 5, g['A'], g['B']) + 0.4 * mobs.noise(92, 2, g['A'], g['B'])) * 0.8
        wear = sst(1.8, 2.6, mobs.noise(93, 3, g['A'], g['B']))
        col = np.array([0.085, 0.082, 0.08]) * (1 + 0.15 * mobs.noise(94, 1.5, g['A'], g['B']))[..., None]
        col = col * (1 - wear[..., None]) + np.array([0.42, 0.42, 0.42]) * wear[..., None]
        col = col * (1 - rust[..., None]) + R_[..., :3] * 0.8 * rust[..., None]
        return mobs.over(Lr, m, alb=col, hadd=2.0, r=0.5 + 0.3 * rust - 0.15 * wear, f0=11, por=0)
    def paint(kind, part):
        def f(g):
            face, X, Y, Z, w, h, d = g['face'], g['X'], g['Y'], g['Z'], g['w'], g['h'], g['d']
            inner = (part == 'lid' and face == 'bottom') or (part == 'base' and face == 'top')
            Lr = wood_mat(g, 0.55 if inner else 1.0)
            if inner: return Lr
            if part == 'lock':
                return iron(g, Lr, np.ones_like(g['s']))
            bw = 1.3
            outer_l = kind in ('single', 'left'); outer_r = kind in ('single', 'right')
            m = np.zeros_like(g['s'])
            if g['p'] is not None:                                          # vertical corner brackets
                if outer_l: m = np.maximum(m, (X < bw) * ((Z < bw) | (Z > d - bw)))
                if outer_r: m = np.maximum(m, (X > w - bw) * ((Z < bw) | (Z > d - bw)))
                m = np.maximum(m, ((Y < 0.9) | (Y > h - 0.9)) * (((X < bw) & outer_l) | ((X > w - bw) & outer_r)) * 1.0)
            else:
                if outer_l: m = np.maximum(m, (X < bw) * ((Z < bw) | (Z > d - bw)))
                if outer_r: m = np.maximum(m, (X > w - bw) * ((Z < bw) | (Z > d - bw)))
            Lr = iron(g, Lr, m.astype(np.float32))
            for (cx, cy) in []: pass
            return Lr
        return f
    for kind, (W_, lockw) in (('single', (14, 2)), ('left', (15, 1)), ('right', (15, 1))):
        name = {'single': 'normal', 'left': 'normal_left', 'right': 'normal_right'}[kind]
        if not want(name): continue
        at = mobs.Atlas(64, 64, 64)
        at.box(0, 0, lockw, 4, 1, paint(kind, 'lock'))
        at.box(0, 0 + 0, W_, 5, 14, paint(kind, 'lid')) if False else None
        at.box(0, 0, W_, 5, 14, paint(kind, 'lid'))
        at.box(0, 0, lockw, 4, 1, paint(kind, 'lock'))
        at.box(0, 19, W_, 10, 14, paint(kind, 'base'))
        at.save(f'chest/{name}')

if __name__ == '__main__':
    {'hay': hay, 'spruce': spruce, 'bookshelf': bookshelf, 'wool': wool, 'glass': glass, 'ladder': ladder, 'chest': chest}[GROUP]()
