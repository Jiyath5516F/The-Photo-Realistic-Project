"""Batch 4: the mangrove set and the swamp set (photoreal labPBR, seamless where the block tiles). Resolution from VN.
Usage: python3 batch4.py OUT group [names...]   groups: wood roots mud plants propagule"""
import os, sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scanlib import *
import common
import batch2 as b2
import batch3 as b3
OUT, GROUP = sys.argv[1], sys.argv[2]; ONLY = set(sys.argv[3:])
want = lambda n: not ONLY or n in ONLY
yy, xx = (np.mgrid[0:N, 0:N].astype(np.float32) + 0.5)
pf, recolor, saveit = b2.pf, b2.recolor, b2.saveit
U = N / 16.0                                                   # one vanilla texel, for models with fixed UV layouts
MANG = dict(plank=(0.42, 0.22, 0.17), strip=(0.48, 0.25, 0.19), top=(0.46, 0.23, 0.18), bark_tint=(0.60, 0.50, 0.44))

# ------------------------------------------------------------------ photographed sprites (Poly Haven CC0 model atlases)
def atlas(diff, alpha, rough=None):
    D = common.ld(diff); A = common.ld(alpha); A = A.mean(-1) if A.ndim == 3 else A
    R = common.ld(rough) if rough else np.full(A.shape, 0.5, np.float32); R = R.mean(-1) if R.ndim == 3 else R
    lab, _ = ndi.label(A > 0.5); return D, A, R, lab, ndi.find_objects(lab)
_at = {}
def upright(c, m, r):
    """Rotate a sprite so its long axis is vertical (leaves, stalks), then crop to the alpha."""
    ys, xs = np.nonzero(m > 0.5); cv = np.cov(np.stack([xs, ys]).astype(np.float64)); w_, v_ = np.linalg.eigh(cv); vx, vy = v_[:, 1]
    best = None
    for deg in (np.degrees(np.arctan2(vy, vx)) + 90, np.degrees(np.arctan2(vy, vx)) - 90, -np.degrees(np.arctan2(vy, vx)) + 90, -np.degrees(np.arctan2(vy, vx)) - 90):
        a = rot(m, deg); yy_, xx_ = np.nonzero(a > 0.5); asp = (np.ptp(yy_) + 1) / (np.ptp(xx_) + 1)
        if best is None or asp > best[0]: best = (asp, deg)
    deg = best[1]; a = np.clip(rot(m, deg), 0, 1); cc = np.stack([rot(c[..., k], deg) for k in range(3)], -1); rr = rot(r, deg)
    yy_, xx_ = np.nonzero(a > 0.5); sl = (slice(yy_.min(), yy_.max() + 1), slice(xx_.min(), xx_.max() + 1))
    return cc[sl], a[sl], rr[sl]
def sprites(key, kind):
    """Classify the atlas islands by colour and shape: leaf, dead, flower, stem (periwinkle); stalk, leaf (calathea)."""
    if key not in _at:
        D, A, R, lab, objs = {'peri': lambda: atlas('periwinkle_Diffuse_4k.png', 'periwinkle_opacity_4k.png', 'periwinkle_Rough_4k.png'),
                              'cal': lambda: atlas('calathea_Diffuse_4k.png', 'calathea_Alpha_4k.png', 'calathea_Rough_4k.png')}[key]()
        groups = {}
        for i, sl in enumerate(objs):
            if sl is None: continue
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if h * w < 20000 or max(h, w) >= 4000: continue
            m = (lab[sl] == i + 1).astype(np.float32) * A[sl]; fill = float((m > 0.5).mean()); c = D[sl][m > 0.5].mean(0)
            if key == 'peri':
                k = 'stem' if fill < 0.12 else 'flower' if c[2] > c[1] + 0.1 else 'dead' if c[0] > 0.55 else 'leaf' if c[1] >= c[0] - 0.02 else None
            else:
                k = 'stalk' if max(h, w) > 6 * min(h, w) else 'leaf' if fill > 0.6 and min(h, w) > 1000 else None
            if k is None: continue
            sp = (D[sl].copy(), m, R[sl].copy()); groups.setdefault(k, []).append(upright(*sp) if k in ('leaf', 'dead', 'stalk') else sp)
        _at[key] = groups; print(key, {k: len(v) for k, v in groups.items()}, flush=True)
    return _at[key][kind]
PERI_LEAF, PERI_DEAD, PERI_FLOWER, PERI_STEM, CAL_STALK, CAL_LEAF = 'leaf', 'dead', 'flower', 'stem', 'stalk', 'leaf'
def rs(a, w, h): return np.asarray(Image.fromarray(np.ascontiguousarray(a, np.float32)).resize((max(1, w), max(1, h)), Image.LANCZOS), np.float32)
def rot(a, ang): return np.asarray(Image.fromarray(np.ascontiguousarray(a, np.float32)).rotate(ang, Image.BICUBIC, expand=True), np.float32)
class Layer:
    """Painter's-algorithm layer of sprites with height, roughness, SSS and alpha. wrap=True tiles seamlessly."""
    def __init__(s, w, h, wrap=True, bg=(0, 0, 0), h0=-40.0):
        s.w, s.h, s.wrap = w, h, wrap
        s.alb = np.zeros((h, w, 3), np.float32) + np.asarray(bg, np.float32); s.a = np.zeros((h, w), np.float32)
        s.hg = np.full((h, w), h0, np.float32); s.r = np.full((h, w), 0.6, np.float32); s.sss = np.zeros((h, w), np.float32)
        s.ao = np.ones((h, w), np.float32); s.f0 = np.full((h, w), 10.0, np.float32)
    def stamp(s, sp, cx, cy, L, ang, tint=(1, 1, 1), z=0.0, tilt=(0, 0), rough=None, sss=0.6, f0=10.0, sx=1.0, ao=1.0, relief=1.5, col=None):
        rgb, m, rg = sp; H0, W0 = m.shape; k = L / max(H0, W0); w, h = max(2, int(W0 * k * sx)), max(2, int(H0 * k))
        if col is not None:                                         # recolour, keeping the photo's light/dark detail
            lum = rgb.mean(-1); mu = float(lum[m > 0.5].mean()) if (m > 0.5).any() else 0.5; rgb = np.asarray(col, np.float32) * np.clip(lum / mu, 0.3, 1.35)[..., None]
        C = np.stack([rot(rs(rgb[..., c], w, h), ang) for c in range(3)], -1) * np.asarray(tint, np.float32)
        A = np.clip(rot(rs(m, w, h), ang), 0, 1); R_ = rot(rs(rg, w, h), ang); hh, ww = A.shape
        lum = C.mean(-1); det = lum - ndi.gaussian_filter(lum, 2 * K)
        ty, tx = np.mgrid[0:hh, 0:ww] / max(hh, ww) - 0.5
        dt = ndi.distance_transform_edt(A > 0.5); dome = np.sqrt(np.clip(dt / max(dt.max(), 1.0), 0, 1))
        lh = z + tilt[0] * tx * 2 + tilt[1] * ty * 2 + relief * dome + 6 * det
        x0, y0 = int(round(cx - ww / 2)), int(round(cy - hh / 2))
        if s.wrap: sub = np.ix_((y0 + np.arange(hh)) % s.h, (x0 + np.arange(ww)) % s.w); a_ = A; src = (slice(None), slice(None))
        else:
            xs0, ys0, xs1, ys1 = max(x0, 0), max(y0, 0), min(x0 + ww, s.w), min(y0 + hh, s.h)
            if xs1 <= xs0 or ys1 <= ys0: return
            sub = (slice(ys0, ys1), slice(xs0, xs1)); src = (slice(ys0 - y0, ys1 - y0), slice(xs0 - x0, xs1 - x0)); a_ = A[src]
        C, lh, R_ = C[src], lh[src], R_[src]
        s.alb[sub] = s.alb[sub] * (1 - a_[..., None]) + C * a_[..., None]; s.hg[sub] = s.hg[sub] * (1 - a_) + lh * a_
        rr = np.clip(R_, 0.05, 1) if rough is None else (rough if np.isscalar(rough) else rough(R_))
        s.r[sub] = s.r[sub] * (1 - a_) + rr * a_; s.sss[sub] = np.where(a_ > 0.5, sss, s.sss[sub])
        s.ao[sub] = s.ao[sub] * (1 - a_) + ao * a_; s.f0[sub] = np.where(a_ > 0.5, f0, s.f0[sub]); s.a[sub] = np.maximum(s.a[sub], a_)
def save_layer(Ly, name, hscale=1.0, alpha=True, folder=None):
    m = finish(np.clip(Ly.alb, 0, 1), Ly.hg * hscale, Ly.r, Ly.ao, f0=Ly.f0, por=0, sss=Ly.sss, alpha=Ly.a if alpha else None)
    if folder: os.makedirs(os.path.join(OUT, str(N), 'assets/minecraft/textures', folder), exist_ok=True); name = f'../{folder}/{name}'
    save(m, OUT, name)

# ------------------------------------------------------------------ strands: roots and vine stems as real 3D tubes (seamless)
def strands(seed, n, theta0, spread, rmin, rmax, length=(1.0, 1.6), wig=0.55, corr_mm=160, zrange=(-40, 0), weave=12.0):
    """Returns H (mm, -inf outside), alb (bark-mapped), id map, d/r map. Tubes tapered at both ends."""
    rng = np.random.default_rng(seed); M = int(rmax / MMP) + 8; S = N + 2 * M
    H = np.full((N, N), -1e9, np.float32); ID = np.full((N, N), -1, np.int32); SS = np.zeros((N, N), np.float32); DR = np.ones((N, N), np.float32)
    for i in range(n):
        L = rng.uniform(*length) * N; ds = 0.8; s = np.arange(0, L, ds)
        nz = ndi.gaussian_filter1d(rng.standard_normal(s.size), corr_mm / MMP / ds); nz /= nz.std() + 1e-9
        th = theta0 + rng.normal(0, spread) + wig * nz
        x = rng.uniform(0, N) + np.cumsum(np.cos(th) * ds); y = rng.uniform(0, N) + np.cumsum(np.sin(th) * ds)
        t = s / L; rn = ndi.gaussian_filter1d(rng.standard_normal(s.size), 50 / MMP / ds); rn /= rn.std() + 1e-9
        rr = rng.uniform(rmin, rmax) * (0.7 + 0.3 * np.cos(np.pi * (t - 0.5)) ** 0.5) * (1 + 0.14 * rn) * np.clip(t / 0.03, 0.4, 1) ** 0.5 * np.clip((1 - t) / 0.03, 0.4, 1) ** 0.5
        znz = ndi.gaussian_filter1d(rng.standard_normal(s.size), 220 / MMP / ds); znz /= znz.std() + 1e-9
        zz = rng.uniform(*zrange) + weave * znz
        cen = np.zeros((S, S), bool); idx = np.full((S, S), -1, np.int64)
        xi = np.mod(np.round(x).astype(int), N); yi = np.mod(np.round(y).astype(int), N); k_ = np.arange(s.size)
        for ox in (-N, 0, N):
            for oy in (-N, 0, N):
                X, Y = xi + ox + M, yi + oy + M; ok = (X >= 0) & (X < S) & (Y >= 0) & (Y < S)
                cen[Y[ok], X[ok]] = True; idx[Y[ok], X[ok]] = k_[ok]
        d, (iy, ix) = ndi.distance_transform_edt(~cen, return_indices=True)
        d = d[M:M + N, M:M + N] * MMP; kk = idx[iy[M:M + N, M:M + N], ix[M:M + N, M:M + N]]; del iy, ix
        R_ = rr[kk] ; inside = d < R_
        hh = zz[kk] + np.sqrt(np.clip(R_ ** 2 - d ** 2, 0, None))
        top = inside & (hh > H)
        H[top] = hh[top]; ID[top] = i; SS[top] = s[kk][top]; DR[top] = (d / np.maximum(R_, 1e-3))[top]
    return H, ID, SS, DR
def bark_on_strands(H, ID, SS, DR, tex, tint, scale=1.6):
    """Wrap a real bark scan around each tube: v along the root, u around it."""
    u = DR * 140 / MMP / scale + ID * 913.0; v = SS * (1.0 / scale)
    T = common.sample_wrap(tex, u, v)
    rng = np.random.default_rng(5); tone = rng.uniform(0.82, 1.15, ID.max() + 2)[ID + 1]
    alb = recolor(T[..., :3], tint) * tone[..., None] * (0.72 + 0.28 * np.sqrt(np.clip(1 - DR ** 2, 0, 1)))[..., None]
    return alb, T[..., 3], T[..., 4]
_bark = {}
def bark_tex(name='bark_platanus'):
    if name not in _bark: _bark[name] = tile(load(name), 300, 300, 2048, m=260)
    return _bark[name]

# ================================================================== WOOD
def wood():
    import planks
    if want('mangrove_planks'):
        t = planks.planks_tile(7, seed=2007)
        if t.shape[0] != N: t = resize(t, N)
        saveit(recolor(t[..., :3], MANG['plank']), t[..., 4], t[..., 3], t[..., 5], 'mangrove_planks', por=12)
    if want('mangrove_log'):
        B = b3.sq_tile('bark_willow_02', 300, 300, 2048)
        alb = desat(B[..., :3], 0.75) * np.asarray(MANG['bark_tint']) / max(float(B[..., :3].mean()), 1e-3) * 0.36
        saveit(alb, height_mm(B[..., 4], 18.0, 300), B[..., 3], B[..., 5], 'mangrove_log', por=28)
    if want('mangrove_log_top'):
        a, h, r, p = b2.end_grain(907, 'bark_willow_02', MANG['top'], True, MANG['bark_tint']); saveit(a, h, r, np.ones((N, N)), 'mangrove_log_top', por=p)
    if want('stripped_mangrove_log'):
        T = tile(load('oak_veneer_01'), 1400, 500, 2238, m=240)
        nz = ndi.gaussian_filter(np.random.default_rng(7).standard_normal((N, N)), (220 * K, 18 * K), mode='wrap'); nz /= nz.std()
        facets = 0.6 * np.sin(xx / N * 2 * np.pi * 7 + 0.8 * nz)
        saveit(recolor(T[..., :3], MANG['strip']) * (1 + 0.03 * facets[..., None]), height_mm(T[..., 4], 1.5, hp=0) + facets,
               np.clip(T[..., 3] * 0.95, 0.4, 1), np.ones((N, N)), 'stripped_mangrove_log', por=14)
    if want('stripped_mangrove_log_top'):
        a, h, r, p = b2.end_grain(957, 'bark_willow_02', MANG['strip'], False); saveit(a, h, r, np.ones((N, N)), 'stripped_mangrove_log_top', por=p)
    if want('mangrove_leaves'):
        rng = np.random.default_rng(71); L_ = sprites('peri', PERI_LEAF); Ly = Layer(N, N, bg=(0.03, 0.05, 0.02))
        H, ID, SS, DR = strands(72, 7, rng.uniform(0, 6.28), 3.0, 3.0, 5.0, length=(0.5, 0.9), wig=0.9, zrange=(-30, -18), weave=4)   # twigs
        tw = H > -1e8; ta, _, _ = bark_on_strands(H, ID, SS, DR, bark_tex(), (0.30, 0.22, 0.16), 3.0)
        Ly.alb[tw] = ta[tw]; Ly.hg[tw] = H[tw]; Ly.a[tw] = 1; Ly.r[tw] = 0.75
        for z in np.sort(rng.random(300)):
            col = np.array([0.18, 0.29, 0.08]) * rng.uniform(0.75, 1.3) if rng.random() < 0.9 else np.array([0.34, 0.36, 0.11]) * rng.uniform(0.8, 1.1)
            Ly.stamp(L_[int(rng.integers(len(L_)))], rng.uniform(0, N), rng.uniform(0, N), rng.uniform(95, 135) / MMP, rng.uniform(0, 360), col=col,
                     z=-35 * (1 - z), tilt=rng.uniform(-6, 6, 2), rough=lambda R: np.clip(R * 0.55, 0.18, 0.6), sss=0.7, ao=0.45 + 0.55 * z)
        print('mangrove_leaves coverage', round(float((Ly.a > 0.5).mean()), 3), flush=True)
        save_layer(Ly, 'mangrove_leaves')

# ================================================================== WET MUD (shared by mud and the muddy roots)
def wet_mud(seed=61, puddles=0.11):
    G = b3.ground_scan('brown_mud_03', 400, 400, 3100, 8.0, recolor_to=(0.24, 0.175, 0.12))
    h2 = G['h'] + 2.2 * pf(seed, 55) + 0.9 * pf(seed + 1, 22)                     # gentle swales where water gathers
    level = float(np.percentile(h2, 100 * puddles))
    pool = sst(level + 0.25, level - 0.35, h2); depth = np.clip(level - h2, 0, None)
    damp = sst(level + 4.5, level + 0.3, h2); ring = sst(level + 1.4, level + 0.15, h2) * (1 - pool)
    a = G['alb']; wet = np.clip(a, 0, 1) ** 1.3 * 0.78                              # wet soil: darker and richer
    a = a * (1 - damp[..., None]) + wet * damp[..., None]; a = a * (1 - 0.18 * ring[..., None])
    bottom = ndi.gaussian_filter(a, (3 * K, 3 * K, 0), mode='wrap') * 0.62; turbid = np.array([0.15, 0.115, 0.08])
    tt = (1 - np.exp(-depth / 1.2))[..., None]; water = bottom * (1 - 0.75 * tt) + turbid * 0.75 * tt
    a = a * (1 - pool[..., None]) + water * pool[..., None]
    hp = G['h'] - ndi.gaussian_filter(G['h'], 2.5 / MMP, mode='wrap'); pits = sst(-0.25, -0.7, hp) * damp   # water in the small pits
    r = np.clip(0.64 + 0.3 * (G['r'] - G['r'].mean()) - 0.24 * damp, 0.3, 0.9)
    r = r * (1 - np.maximum(pits, ring * 0.7)) + 0.1 * np.maximum(pits, ring * 0.7); r = r * (1 - pool) + 0.02 * pool
    h = h2 * (1 - pool) + np.maximum(h2, level) * pool
    return dict(alb=a, h=h, r=r, ao=G['ao'] * (1 - pool) + pool, f0=np.where(pool > 0.5, 5.0, 9.0), por=np.where(pool > 0.5, 0.0, 22.0), pool=pool, level=level)
def mud():
    if want('mud'):
        W = wet_mud(); print('mud puddle area', round(float((W['pool'] > 0.5).mean()), 3), flush=True)
        m = finish(np.clip(W['alb'], 0, 1), W['h'], W['r'], W['ao'], f0=W['f0'], por=W['por']); save(m, OUT, 'mud')

# ================================================================== ROOTS
def root_layer(seed, side, n, rmin, rmax):
    th0 = np.pi / 2 if side else 0.0
    return strands(seed, n, th0, 0.35 if side else 3.0, rmin, rmax, length=(1.1, 1.7) if side else (0.8, 1.3), wig=0.5 if side else 0.4, corr_mm=150 if side else 260)
def roots():
    for side in (True, False):
        sfx = 'side' if side else 'top'
        if want(f'mangrove_roots_{sfx}'):
            H, ID, SS, DR = root_layer(81 + side, side, 8 if side else 7, 22, 42)
            H2, ID2, SS2, DR2 = root_layer(181 + side, side, 6, 7, 14)                                        # thin rootlets
            up = H2 > H; H = np.where(up, H2, H); ID = np.where(up, ID2 + 50, ID); SS = np.where(up, SS2, SS); DR = np.where(up, DR2, DR)
            m_ = H > -1e8; alb, rr, hb = bark_on_strands(H, ID, SS, DR, bark_tex(), (0.37, 0.31, 0.25))
            muds = sst(0.6, 1.6, pf(83 + side, 40) + (0.9 * yy / N if side else 0)) * 0.85                       # dried mud splashes, heavier low down
            alb = alb * (1 - muds[..., None]) + np.array([0.27, 0.22, 0.17]) * (0.85 + 0.3 * hb[..., None]) * muds[..., None]
            h = np.where(m_, H + 3.5 * (hb - 0.5), -60.0)
            m = finish(np.clip(np.where(m_[..., None], alb, 0), 0, 1), h, np.where(m_, np.clip(rr * 0.9 + 0.1 * muds, 0.6, 1), 1), np.ones((N, N)),
                       f0=10, por=np.where(muds > 0.5, 40, 18), alpha=m_.astype(np.float32))
            print(f'mangrove_roots_{sfx} coverage', round(float(m_.mean()), 3), flush=True); save(m, OUT, f'mangrove_roots_{sfx}')
        if want(f'muddy_mangrove_roots_{sfx}'):
            W = wet_mud(91 + side, puddles=0.12)
            H, ID, SS, DR = root_layer(93 + side, side, 10 if side else 9, 20, 38)
            alb, rr, hb = bark_on_strands(H, ID, SS, DR, bark_tex(), (0.33, 0.27, 0.21))
            H = H - 14.0 + 3.0 * (hb - 0.5); vis = sst(-0.2, 0.8, H - W['h'])                                         # roots half sunk in the mud
            coat = np.clip(sst(0.2, 1.3, pf(95 + side, 25)) + sst(5, 0.5, H - W['h']), 0, 1) * 0.9   # wet mud smeared on the roots
            ra = alb * (1 - coat[..., None]) + W['alb'] * 0.92 * coat[..., None]
            a = W['alb'] * (1 - vis[..., None]) + ra * vis[..., None]
            h = np.maximum(W['h'], H); r = W['r'] * (1 - vis) + (np.clip(rr * 0.85, 0.35, 1) * (1 - coat) + 0.25 * coat) * vis
            m = finish(np.clip(a, 0, 1), h, r, W['ao'], f0=np.where(vis > 0.5, 10, W['f0']), por=np.where(vis > 0.5, 20, W['por']))
            save(m, OUT, f'muddy_mangrove_roots_{sfx}')

# ================================================================== SWAMP PLANTS
def plants():
    rng = np.random.default_rng(404)
    if want('lily_pad'):
        cal = sprites('cal', CAL_LEAF)[1]; rgb, m, rg = cal; H0, W0 = m.shape
        c = rgb[int(H0 * 0.25):int(H0 * 0.55), int(W0 * 0.08):int(W0 * 0.42)]                      # a flat patch of real leaf blade
        lum = c.mean(-1); det = lum / ndi.gaussian_filter(lum, 25) - 1; det = rs(det, N, N); det = det - ndi.gaussian_filter(det, 12 * K)
        cx = cy = N / 2; dx, dy = xx - cx, yy - cy; rad = np.hypot(dx, dy) / N; ang = np.arctan2(dx, -dy)
        R0 = 0.47 + 0.008 * np.sin(ang * 7 + 1) + 0.004 * np.sin(ang * 19)
        notch = np.abs(np.angle(np.exp(1j * (ang - 0.0)))) < (0.09 + 0.4 * rad)                       # the slit to the stem
        pad = (rad < R0) & ~(notch & (rad > 0.015))
        pad = ndi.gaussian_filter(pad.astype(np.float32), 1.0 * K) > 0.5
        vein = sum(np.exp(-((np.angle(np.exp(1j * (ang - a0))) * rad * N) ** 2) / (2 * (3.0 * K) ** 2)) for a0 in np.linspace(-np.pi, np.pi, 27)[:-1] + 0.06)
        vein = vein * sst(0.03, 0.08, rad) * sst(R0, R0 - 0.1, rad)
        tone = pf(411, 60); edge = sst(R0 - 0.07, R0, rad)
        base = np.array([0.20, 0.33, 0.09]) * (1 + 0.12 * tone)[..., None]
        alb = base * (1 + 0.3 * det)[..., None] * (1 + 0.10 * vein)[..., None]
        alb = alb * (1 - 0.55 * edge[..., None]) + np.array([0.33, 0.17, 0.10]) * 0.55 * edge[..., None]        # red-brown rim of an old pad
        spots = sst(2.0, 2.6, pf(412, 6)) * (rad < R0 - 0.03); alb = alb * (1 - 0.5 * spots[..., None]) + np.array([0.35, 0.30, 0.12]) * 0.5 * spots[..., None]
        h = 2.0 * sst(R0 - 0.05, R0, rad) - 0.12 * ndi.gaussian_filter(vein, 2 * K) + 0.25 * det - 1.5 * sst(0.08, 0.0, rad)
        r = np.full((N, N), 0.42) - 0.05 * vein
        f0 = np.full((N, N), 10.0); dropmask = np.zeros((N, N))
        for _ in range(26):                                                                            # beads of water on the waxy leaf
            px, py = rng.uniform(0.18, 0.82, 2) * N; rr_ = rng.uniform(1.2, 4.5) / MMP
            d = np.hypot(xx - px, yy - py) / rr_; drop = np.sqrt(np.clip(1 - d ** 2, 0, 1))
            if not pad[int(py), int(px)]: continue
            h = np.maximum(h, h + 2.2 * rr_ * MMP * drop); dropmask = np.maximum(dropmask, (d < 1).astype(float))
        alb = alb * (1 - 0.25 * dropmask[..., None]); r = np.where(dropmask > 0.5, 0.02, r); f0 = np.where(dropmask > 0.5, 5.0, f0)
        m_ = finish(np.clip(alb, 0, 1), h, r, np.ones((N, N)), f0=f0, por=0, sss=np.where(pad, 0.45, 0.0), alpha=pad.astype(np.float32)); save(m_, OUT, 'lily_pad')
    if want('vine'):
        Ly = Layer(N, N, bg=(0.05, 0.06, 0.03)); L_ = sprites('peri', PERI_LEAF)
        H, ID, SS, DR = strands(421, 9, np.pi / 2, 0.25, 2.5, 4.5, length=(1.2, 1.8), wig=0.6, zrange=(-20, -8), weave=4)
        st = H > -1e8; sa, _, _ = bark_on_strands(H, ID, SS, DR, bark_tex(), (0.30, 0.27, 0.15), 4.0)
        Ly.alb[st] = sa[st]; Ly.hg[st] = H[st]; Ly.a[st] = 1; Ly.r[st] = 0.6; Ly.sss[st] = 0.3
        ys_, xs_ = np.nonzero(st); pick = rng.choice(len(ys_), 150, replace=False)
        for z, j in zip(np.sort(rng.random(150)), pick):
            col = np.array([0.16, 0.27, 0.07]) * rng.uniform(0.7, 1.25)
            Ly.stamp(L_[int(rng.integers(len(L_)))], xs_[j] + rng.normal(0, 25 * K), ys_[j] + rng.uniform(10, 40) * K, rng.uniform(70, 110) / MMP,
                     180 + rng.uniform(-55, 55), col=col, z=-8 + 14 * z, tilt=rng.uniform(-4, 4, 2),
                     rough=lambda R: np.clip(R * 0.6, 0.2, 0.6), sss=0.7, ao=0.55 + 0.45 * z)
        print('vine coverage', round(float((Ly.a > 0.5).mean()), 3), flush=True); save_layer(Ly, 'vine')
    if want('blue_orchid'):
        Ly = Layer(N, N, wrap=False); L_ = sprites('peri', PERI_LEAF); F_ = sprites('peri', PERI_FLOWER)
        st = sprites('cal', CAL_STALK)
        for k, (x0, top, lean) in enumerate(((0.47, 0.30, -6), (0.55, 0.40, 9), (0.40, 0.48, -14))):
            rgb, m, rg = st[k % 3]; s_ = (recolor(rgb, (0.32, 0.42, 0.16)), m, rg)
            Ly.stamp((s_[0], m, rg), x0 * N, (1 + top) / 2 * N, (1 - top) * N, lean, sx=0.28, z=-6 + 2 * k, sss=0.5, rough=0.5)
        for k in range(7):                                                                             # basal leaves
            Ly.stamp(L_[int(rng.integers(len(L_)))], N * rng.uniform(0.35, 0.65), N * rng.uniform(0.8, 0.9), rng.uniform(0.3, 0.42) * N,
                     rng.uniform(-50, 50), col=np.array([0.17, 0.30, 0.08]) * rng.uniform(0.8, 1.2), z=-10 + 3 * k, sss=0.7, rough=0.45, sx=0.5)
        for k, (fx, fy, s_) in enumerate(((0.44, 0.30, 0.20), (0.57, 0.40, 0.18), (0.38, 0.47, 0.17), (0.60, 0.22, 0.14), (0.50, 0.20, 0.13))):
            rgb, m, rg = F_[k % 2]; lum = rgb.mean(-1, keepdims=True); eye = sst(0.75, 0.9, lum[..., 0])
            blue = np.clip(np.array([0.30, 0.62, 0.95]) * (0.45 + 0.75 * lum), 0, 1); blue = blue * (1 - eye[..., None]) + np.array([0.95, 0.9, 0.7]) * eye[..., None]
            Ly.stamp((blue, m, rg), fx * N, fy * N, s_ * N, rng.uniform(0, 360), z=4 + k, sx=rng.uniform(0.7, 1.0), sss=0.6, rough=0.45, relief=3)
        save_layer(Ly, 'blue_orchid')
    if want('sugar_cane'):
        Ly = Layer(N, N); st = sprites('cal', CAL_STALK); L_ = sprites('peri', PERI_LEAF)
        for k, (x0, w_mm) in enumerate(((0.18, 52), (0.45, 58), (0.74, 50))):
            rgb, m, rg = st[k]; core = rgb[200:-200]; lum = core.mean(-1)
            col = recolor(core, (0.56, 0.70, 0.36)); col = rs(col.mean(-1), int(w_mm / MMP), N)[..., None] / max(float(col.mean()), 1e-3) * np.array([0.56, 0.70, 0.36])
            w = col.shape[1]; u = (np.arange(w) + 0.5) / w * 2 - 1; cyl = np.sqrt(np.clip(1 - u ** 2, 0, 1))
            v = np.arange(N)[:, None]; ph = (v / N * 4 + k * 0.31) % 1.0                                    # four internodes per block
            node = np.exp(-((ph - 0.5) * N / 4 * MMP) ** 2 / (2 * 3.0 ** 2)); bloom = sst(0.5, 0.55, ph) * sst(0.68, 0.55, ph)
            c2 = col * (0.62 + 0.38 * cyl)[None, :, None] * (1 - 0.35 * node)[..., None]
            c2 = c2 * (1 - 0.35 * bloom[..., None]) + np.array([0.80, 0.84, 0.70]) * 0.35 * bloom[..., None]
            x0p = int(x0 * N - w / 2); cols = (x0p + np.arange(w)) % N
            Ly.alb[:, cols] = c2; Ly.a[:, cols] = (np.abs(u) < 0.98)[None, :].astype(np.float32) * np.ones((N, 1))
            Ly.hg[:, cols] = (w_mm / 2) * cyl[None, :] + 1.5 * node - 20; Ly.r[:, cols] = 0.45 - 0.1 * bloom; Ly.sss[:, cols] = 0.3
        for k in range(5):                                                                             # narrow leaves from the nodes
            Ly.stamp(L_[int(rng.integers(len(L_)))], N * rng.uniform(0.1, 0.9), N * rng.uniform(0, 1), rng.uniform(0.35, 0.5) * N,
                     rng.uniform(15, 50) * rng.choice([-1, 1]), col=np.array([0.30, 0.44, 0.13]), z=12, sx=0.16, sss=0.7, rough=0.45)
        save_layer(Ly, 'sugar_cane')
        Ly2 = Layer(N, N, wrap=False); Ly2.alb[:] = Ly.alb; Ly2.a[:] = Ly.a * (yy > 0.08 * N) * (yy < 0.94 * N); Ly2.hg[:] = Ly.hg; Ly2.r[:] = Ly.r; Ly2.sss[:] = Ly.sss
        save_layer(Ly2, 'sugar_cane', folder='item')
    BT = bark_tex(); micro = BT[..., :3].mean(-1); micro = micro / micro.mean() - 1                       # fine real surface detail
    for nm in ('brown_mushroom', 'red_mushroom'):
        if not want(nm): continue
        red = nm.startswith('red'); A = np.zeros((N, N)); alb = np.zeros((N, N, 3)); h = np.full((N, N), -30.0); r = np.full((N, N), 0.6)
        for j, (cx, base, capw, caph, stemh, stemw) in enumerate(((0.52, 0.97, 0.60, 0.24, 0.36, 0.13), (0.22, 0.975, 0.28, 0.11, 0.17, 0.07))):
            capw, caph, stemh, stemw = capw * N, caph * N, stemh * N, stemw * N; cx *= N; base *= N
            tv = np.clip((base - yy) / stemh, 0, 1); half = stemw / 2 * (1 + 0.35 * sst(0.25, 0.0, tv) - 0.12 * tv)   # bulb at the foot, slight taper
            sx_ = (xx - cx) / half; stem = (np.abs(sx_) < 1) & (yy < base) & (yy > base - stemh * 1.02)
            cyl = np.sqrt(np.clip(1 - sx_ ** 2, 0, 1)); fib = 1 + 0.10 * pf(431 + j, 1.5, 1.0, 0.08) + 0.15 * micro
            sc = np.array([0.84, 0.80, 0.70]) * (0.62 + 0.38 * cyl)[..., None] * fib[..., None]
            sc = sc * (1 - 0.45 * sst(0.18, 0.0, tv)[..., None]) + np.array([0.30, 0.22, 0.15]) * 0.45 * sst(0.18, 0.0, tv)[..., None]   # soil on the foot
            alb = np.where(stem[..., None], sc, alb); h = np.where(stem, 0.5 * stemw * MMP * cyl + 0.4 * fib, h); A = np.maximum(A, stem); r = np.where(stem, 0.65, r)
            ctop = base - stemh; ux = (xx - cx) / (capw / 2); vy = (ctop - yy) / caph
            prof = np.sqrt(np.clip(1 - ux ** 2, 0, 1)) ** (0.75 if red else 0.55)
            under = -0.16 * (1 - ux ** 2) * (np.abs(ux) < 1)
            cap = (vy < prof) & (vy > under) & (np.abs(ux) < 1)
            gills = cap & (vy < 0.10 * (1 - ux ** 2) + 0.02)
            q = np.clip(vy / np.maximum(prof, 1e-3), 0, 1)
            shade = (0.62 + 0.38 * q ** 0.5) * (0.72 + 0.28 * np.sqrt(np.clip(1 - ux ** 2, 0, 1)))
            mott = 1 + 0.10 * pf(432 + j, 12) + 0.12 * micro
            if red:
                base_c = np.array([0.70, 0.07, 0.035]) * (1 - 0.25 * q)[..., None] + np.array([0.80, 0.20, 0.05]) * 0.25 * (1 - q)[..., None]
                cc = base_c * shade[..., None] * mott[..., None]
                wart = sst(1.55, 1.95, pf(433 + j, 3.0) + 0.3 * pf(436 + j, 0.8)) * (q > 0.12); cc = cc * (1 - wart[..., None]) + np.array([0.92, 0.88, 0.78]) * (0.8 + 0.2 * mott)[..., None] * wart[..., None]
                hc = 0.5 * capw * MMP * 0.35 * prof + 1.2 * wart + 0.3 * micro; rc = np.where(wart > 0.5, 0.8, 0.30)
            else:
                fibr = 1 + 0.10 * pf(434 + j, 1.2, 0.12, 1.0)                                                  # radial-ish fibres across the cap
                cc = np.array([0.50, 0.36, 0.25]) * shade[..., None] * mott[..., None] * fibr[..., None]
                cc = cc * (1 - 0.3 * sst(0.25, 0.0, q)[..., None]) + np.array([0.70, 0.58, 0.44]) * 0.3 * sst(0.25, 0.0, q)[..., None]  # pale margin
                hc = 0.5 * capw * MMP * 0.3 * prof + 0.3 * micro; rc = np.full((N, N), 0.62)
            gl = 0.75 + 0.25 * (np.sin(xx / (2.2 / MMP)) > 0)
            gc = (np.array([0.86, 0.80, 0.68]) if red else np.array([0.55, 0.42, 0.34])) * 0.6 * gl[..., None]
            cc = np.where(gills[..., None], gc, cc); hc = np.where(gills, hc - 1.0, hc)
            alb = np.where(cap[..., None], cc, alb); h = np.where(cap, hc, h); r = np.where(cap, rc, r); A = np.maximum(A, cap)
        m_ = finish(np.clip(alb, 0, 1), h, r, np.ones((N, N)), f0=10, por=0, sss=np.where(A > 0.5, 0.35, 0), alpha=A.astype(np.float32)); save(m_, OUT, nm)
    if want('frogspawn'):
        a = np.zeros((N, N)); h = np.full((N, N), -20.0); emb = np.zeros((N, N)); jl = np.zeros((N, N))
        for cl in range(4):
            ccx, ccy = rng.uniform(0.15, 0.85, 2) * N; R = rng.uniform(0.09, 0.15) * N
            for _ in range(int((R * MMP) ** 2 / 15.0 ** 2 * 5.5)):
                ang, rr_ = rng.uniform(0, 6.28), R * np.sqrt(rng.random()); px, py = ccx + rr_ * np.cos(ang), ccy + rr_ * np.sin(ang)
                rad = rng.uniform(6.5, 8.0) / MMP; x0, y0 = int(px - rad - 2), int(py - rad - 2)
                sl = (slice(max(y0, 0), min(int(py + rad + 3), N)), slice(max(x0, 0), min(int(px + rad + 3), N)))
                d = np.hypot(xx[sl] - px, yy[sl] - py) / rad; dome = np.sqrt(np.clip(1 - d ** 2, 0, 1)); hh = 7.0 * dome + rng.uniform(0, 2.0)
                upd = (d < 1) & (hh > h[sl]); h[sl] = np.where(upd, hh, h[sl]); a[sl] = np.maximum(a[sl], d < 1); jl[sl] = np.where(upd, dome, jl[sl])
                e = np.hypot(xx[sl] - px - rad * 0.10, yy[sl] - py - rad * 0.08) / (rad * 0.30); emb[sl] = np.where(upd, sst(1.0, 0.75, e), emb[sl])
        alb = np.array([0.50, 0.55, 0.47]) * (0.55 + 0.45 * jl)[..., None]                                    # clear jelly over dark water
        halo = sst(2.2, 1.0, np.where(emb > 0, 1, 3)); alb = alb * (1 - emb[..., None]) + np.array([0.035, 0.03, 0.025]) * emb[..., None]
        m_ = finish(np.clip(alb, 0, 1), h, np.where(emb > 0.5, 0.3, 0.03), np.ones((N, N)), f0=5, por=0, sss=np.where(a > 0.5, 0.85, 0), alpha=a.astype(np.float32)); save(m_, OUT, 'frogspawn')

# ================================================================== PROPAGULES (vanilla UV layouts)
def pod_strip(w, h, seed, tip=True):
    """A real green stalk (calathea scan) as a mangrove hypocotyl: w x h px, shaded as a cylinder, browner towards the tip."""
    st = sprites('cal', CAL_STALK)[seed % 3]; rgb = st[0][150:-150]; g = rs(rgb.mean(-1), w, h) / max(float(rgb.mean()), 1e-3)
    u = (np.arange(w) + 0.5) / w * 2 - 1; cyl = np.sqrt(np.clip(1 - u ** 2, 0, 1)); t = (np.arange(h) + 0.5)[:, None] / h
    col = np.array([0.36, 0.44, 0.16]) * (1 - sst(0.55, 1.0, t)[..., None]) + np.array([0.40, 0.28, 0.14]) * sst(0.55, 1.0, t)[..., None]
    lent = sst(1.6, 2.2, pf(seed + 500, 1.2)[:h, :w]) if h <= N and w <= N else 0
    c = col * g[..., None] * (0.55 + 0.45 * cyl)[None, :, None] * (1 - 0.25 * lent)[..., None]
    a = np.ones((h, w));
    if tip: a = (np.abs(u)[None, :] < np.clip((1 - t) / 0.08, 0, 1)).astype(np.float32)
    return c, a, 3 * cyl[None, :] * np.ones((h, 1)) + 0.4 * (g - 1)
def put(alb, a, hgt, r, sss, x0, y0, c, ca, ch, rough=0.45, s_=0.4):
    hh, ww = ca.shape; sl = (slice(y0, y0 + hh), slice(x0, x0 + ww)); m = ca > 0.5
    alb[sl] = np.where(m[..., None], c, alb[sl]); a[sl] = np.maximum(a[sl], ca); hgt[sl] = np.where(m, ch, hgt[sl]); r[sl] = np.where(m, rough, r[sl]); sss[sl] = np.where(m, s_, sss[sl])
def propagule():
    rng = np.random.default_rng(505); L_ = sprites('peri', PERI_LEAF)
    if want('mangrove_propagule'):                                   # planted: leaves in uv 4..11 x 1..7, hypocotyl in 7..9 x 7..16
        Ly = Layer(N, N, wrap=False); u = int(U)
        c, a, hc = pod_strip(2 * u, 9 * u, 1, tip=False); Ly.alb[7 * u:16 * u, 7 * u:9 * u] = c; Ly.a[7 * u:16 * u, 7 * u:9 * u] = a; Ly.hg[7 * u:16 * u, 7 * u:9 * u] = hc; Ly.r[7 * u:16 * u, 7 * u:9 * u] = 0.45
        sub = Layer(7 * u, 6 * u, wrap=False)
        for k, (x, y, ang) in enumerate(((2.2, 4.2, 40), (4.8, 4.0, -45), (3.6, 2.6, 5), (1.6, 2.8, 70), (5.4, 2.6, -70))):
            sub.stamp(L_[int(rng.integers(len(L_)))], x * u, y * u, rng.uniform(2.9, 3.6) * u, ang + rng.normal(0, 8), col=np.array([0.17, 0.30, 0.08]) * rng.uniform(0.85, 1.15),
                      z=k, sss=0.7, rough=lambda R: np.clip(R * 0.55, 0.2, 0.6))
        sl = (slice(1 * u, 7 * u), slice(4 * u, 11 * u))
        for at_ in ('alb', 'a', 'hg', 'r', 'sss'): getattr(Ly, at_)[sl] = getattr(sub, at_)
        save_layer(Ly, 'mangrove_propagule')
    if want('mangrove_propagule_hanging'):
        u = int(U); alb = np.zeros((N, N, 3)); a = np.zeros((N, N)); hg = np.full((N, N), -10.0); r = np.full((N, N), 0.6); sss = np.zeros((N, N))
        T = bark_tex(); capc = recolor(T[:5 * u, :2 * u, :3], (0.36, 0.27, 0.15)); put(alb, a, hg, r, sss, 0, 0, capc, np.ones((5 * u, 2 * u)), T[:5 * u, :2 * u, 4], 0.7, 0)
        c, aa, hc = pod_strip(2 * u, 7 * u, 2, tip=False); c[:2 * u] = c[:2 * u] * 0.85; put(alb, a, hg, r, sss, 0, 5 * u, c, aa, hc)         # short pod (ages 1-4)
        c, aa, hc = pod_strip(2 * u, 10 * u, 3, tip=True); put(alb, a, hg, r, sss, 3 * u, 0, c, aa, hc)                                   # long hypocotyl
        for k in range(2):                                                                             # calyx lobes (2 x 2 texels each)
            v_, w_ = (np.mgrid[0:2 * u, 0:2 * u] + 0.5) / (2 * u); lobe = (np.abs(w_ - 0.5) < 0.42 * (1 - v_) ** 0.8) & (v_ > 0.04)
            col = np.array([0.80, 0.78, 0.48]) * (0.75 + 0.25 * (1 - v_))[..., None] if k else np.array([0.62, 0.60, 0.33]) * (0.7 + 0.3 * (1 - v_))[..., None]
            put(alb, a, hg, r, sss, (6 + 2 * k) * u, 3 * u, col, lobe.astype(np.float32), 1.5 * (1 - v_), 0.5, 0.5)
        m_ = finish(np.clip(alb, 0, 1), hg, r, np.ones((N, N)), f0=10, por=0, sss=sss, alpha=a); save(m_, OUT, 'mangrove_propagule_hanging')
    if want('mangrove_propagule_item'):                             # inventory icon: the pod hanging from its calyx, drawn diagonally
        Ly = Layer(N, N, wrap=False); c, aa, hc = pod_strip(int(0.105 * N), int(0.74 * N), 4, tip=True)
        Ly.stamp((c, aa, np.full(aa.shape, 0.45)), 0.56 * N, 0.56 * N, 0.74 * N, 45, z=0, sss=0.4, rough=0.45, relief=2)
        cx, cy = 0.27 * N, 0.27 * N; dx, dy = xx - cx, yy - cy; rad = np.hypot(dx, dy) / N; ang = np.arctan2(dy, dx)
        lobes = rad < 0.085 * (0.45 + 0.55 * np.abs(np.cos(2 * (ang - np.pi / 4))) ** 3)
        disc = rad < 0.045; m = lobes | disc
        col = np.where(disc[..., None], recolor(bark_tex()[..., :3], (0.36, 0.26, 0.15)), np.array([0.78, 0.74, 0.44]) * (0.75 + 0.25 * sst(0.085, 0.03, rad))[..., None])
        Ly.alb = np.where(m[..., None], col, Ly.alb); Ly.a = np.maximum(Ly.a, m); Ly.hg = np.where(m, 6 + 3 * sst(0.085, 0.0, rad), Ly.hg); Ly.r = np.where(m, 0.55, Ly.r)
        save_layer(Ly, 'mangrove_propagule', folder='item')

if __name__ == '__main__':
    {'wood': wood, 'roots': roots, 'mud': mud, 'plants': plants, 'propagule': propagule}[GROUP]()
