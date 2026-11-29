"""Shared engine: real-scan sources, shape rasteriser, material layers, LabPBR encoder."""
import os, json, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
DL = os.path.join(HERE, '..', 'dl')
CACHE = os.path.join(HERE, 'cache')
R = 4096                       # working resolution = 4K output
MM = 1000.0 / R                # mm per pixel (1 block = 1 m)
PXMM = R / 1000.0
EXAG = 2.0                     # height exaggeration for parallax/normals (POM: 255 levels = 250 mm)
# channel layout of every material array
CH = dict(r=0, g=1, b=2, rough=3, h=4, ao=5, f0=6, por=7)
NCH = 8
F0_DIELECTRIC = 10             # 0.04 * 255
POR_WOOD, POR_LEATHER = 12, 18 # labPBR suggests 12 for wood
STEEL_SRGB = np.array([197, 198, 200]) / 255.0      # steel F0 (linear .56/.57/.58), code 255 = albedo is F0
BRASS_SRGB = np.array([238, 214, 150]) / 255.0

def lin2srgb(x): x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
def srgb2lin(x): x = np.clip(x, 0, 1); return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def sst(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def resize(a, w, h, flt=Image.LANCZOS):
    if a.ndim == 3: return np.stack([resize(a[..., i], w, h, flt) for i in range(a.shape[2])], -1)
    return np.asarray(Image.fromarray(np.ascontiguousarray(a, np.float32), 'F').resize((w, h), flt), np.float32)
def ld(fn, mode=None):
    im = Image.open(os.path.join(DL, fn))
    if im.mode.startswith('I'): return np.asarray(im, np.float32) / 65535.0
    return np.asarray(im.convert(mode or 'RGB'), np.float32) / 255.0

# ------------------------------------------------------------------ wood (8K scan -> rectified board strips)
WOOD_F = 4096 / 3640.0          # output px per 8K-scan px: 4 average boards = 1 block
def build_wood_cache():
    if os.path.exists(os.path.join(CACHE, 'board_8.npy')): return
    dif = ld('wood_planks_Diffuse_8k.png'); rgh = ld('wood_planks_Rough_8k.png')
    dsp = ld('wood_planks_Displacement_8k.png'); ao = ld('wood_planks_AO_8k.png')
    S = dif.shape[0]
    # height: high-pass the scan (remove cupping), gaps ~6 mm deep
    low = ndi.gaussian_filter(dsp, 120, mode='wrap')
    hp = dsp - 0.85 * low
    lo, hi = np.percentile(hp, [0.3, 99.0])
    hmm = (hp - hi) / (hi - lo) * 6.0
    del low, hp
    stack = np.concatenate([dif, rgh[..., None], hmm[..., None], ao[..., None]], -1).astype(np.float32)
    del dif, rgh, ao, hmm
    G4 = [0, 558, 1026, 1521, 1939, 2360, 2852, 3269, 3689]
    xb = np.arange(0, S, 256)
    def track(g):
        ys = []
        for x0 in xb:
            rows = (g + np.arange(-70, 71)) % S
            ys.append(g - 70 + int(np.argmin(dsp[rows, x0:x0 + 256].mean(1))))
        ys = np.array(ys, np.float64)
        ys = np.convolve(np.r_[ys[-2:], ys, ys[:2]], np.ones(5) / 5, 'valid')
        return np.interp(np.arange(S), np.r_[xb + 128 - S, xb + 128, xb + 128 + S], np.r_[ys, ys, ys])
    T_ = [track(2 * g) for g in G4] + [track(0) + S]
    meta = []
    for i in range(9):
        a, b = T_[i], T_[i + 1]; H = int(round((b - a).mean()))
        f = a[None, :] + (np.arange(H)[:, None] / H) * (b - a)[None, :]
        f0 = np.floor(f).astype(int); w = (f - f0)[..., None]; cols = np.arange(S)[None, :]
        w = w.astype(np.float32)
        st = (stack[f0 % S, cols] * (1 - w) + stack[(f0 + 1) % S, cols] * w).astype(np.float32)
        # anti-repetition: flatten large blotches (keep 20 %) but keep the board's own tone
        lum = st[..., :3].mean(-1); inner = lum[60:H - 60]
        small = Image.fromarray(inner, 'F').resize((S // 96, 4), Image.BOX)
        lowl = np.asarray(small.resize((S, H - 120), Image.BICUBIC), np.float32)
        lowl = np.concatenate([np.repeat(lowl[:1], 60, 0), lowl, np.repeat(lowl[-1:], 60, 0)], 0)
        m = inner.mean(); st[..., :3] *= ((m + 0.2 * (lowl - m)) / np.maximum(lowl, 1e-3))[..., None]
        # exposure lift to a natural light oak with a soft shoulder (same grade as the Bedrock pack)
        c = st[..., :3] * np.array([1.30, 1.31, 1.27], np.float32)
        st[..., :3] = np.where(c > 0.7, 0.7 + 0.3 * np.tanh((c - 0.7) / 0.3), c)
        Hs, Ws = int(round(H * WOOD_F)), int(round(S * WOOD_F))
        out = resize(st, Ws, Hs)
        np.save(os.path.join(CACHE, f'board_{i}.npy'), out.astype(np.float16))
        meta.append(dict(i=i, H=Hs, W=Ws)); print('board', i, out.shape, flush=True)
    json.dump(meta, open(os.path.join(CACHE, 'boards.json'), 'w'))

_boards = {}
def board(i):
    if i not in _boards: _boards[i] = np.load(os.path.join(CACHE, f'board_{i}.npy'), mmap_mode='r')
    return _boards[i]
def wood_block(i, x0, y0, w, h):
    """w x h (out px) piece of board i starting at column x0 (wraps), rows y0.. (6 ch: rgb, rough, hmm, ao)."""
    b = board(i); cols = (x0 + np.arange(w)) % b.shape[1]
    return np.asarray(b[y0:y0 + h][:, cols], np.float32)
def board_inner_rows(i, h, rng):
    H = board(i).shape[0]; lo, hi = 70, H - 70 - h
    return int(rng.integers(lo, max(hi, lo + 1)))

# ------------------------------------------------------------------ leather & rust (resampled to output scale)
_tex = {}
def scan_at_scale(name, size_mm, crop_px=None):
    """Scan maps resampled so 1 px = 1 output px (MM mm). Returns HxWx6 (rgb, rough, hmm, ao)."""
    if name in _tex: return _tex[name]
    fn = os.path.join(CACHE, f'{name}_scaled.npy')
    if os.path.exists(fn): _tex[name] = np.load(fn); return _tex[name]
    dif = ld(f'{name}_Diffuse_4k.png'); rgh = ld(f'{name}_Rough_4k.png')
    if rgh.ndim == 3: rgh = rgh.mean(-1)
    dsp = ld(f'{name}_Displacement_4k.png')
    if dsp.ndim == 3: dsp = dsp.mean(-1)
    try: ao = ld(f'{name}_AO_4k.png'); ao = ao.mean(-1) if ao.ndim == 3 else ao
    except FileNotFoundError: ao = np.ones_like(rgh)
    st = np.concatenate([dif, rgh[..., None], dsp[..., None], ao[..., None]], -1)
    if crop_px: size_mm = size_mm * crop_px / st.shape[0]; st = st[:crop_px, :crop_px]
    n = int(round(size_mm * PXMM))
    st = resize(st, n, n)
    d = st[..., 4]; d = d - ndi.gaussian_filter(d, 40, mode='wrap'); st[..., 4] = d / (np.percentile(np.abs(d), 99.5) + 1e-6)
    np.save(fn, st.astype(np.float32)); _tex[name] = st; return st
def sample_wrap(tex, u_px, v_px):
    """Bilinear sample of HxWxC texture at float pixel coords (wrapping)."""
    H, W = tex.shape[:2]
    x0 = np.floor(u_px).astype(np.int64); y0 = np.floor(v_px).astype(np.int64)
    fx = (u_px - x0)[..., None]; fy = (v_px - y0)[..., None]
    x0 %= W; y0 %= H; x1 = (x0 + 1) % W; y1 = (y0 + 1) % H
    return (tex[y0, x0] * (1 - fx) * (1 - fy) + tex[y0, x1] * fx * (1 - fy) + tex[y1, x0] * (1 - fx) * fy + tex[y1, x1] * fx * fy).astype(np.float32)

_noise = {}
def noise_tex(seed=0, n=1024, feat=8.0):
    k = (seed, n, feat)
    if k not in _noise:
        r = np.random.default_rng(seed); w = r.standard_normal((n, n))
        fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.fftfreq(n)[None, :]
        g = np.exp(-0.5 * (fx ** 2 + fy ** 2) * (feat * 2 * np.pi) ** 2)
        z = np.real(np.fft.ifft2(np.fft.fft2(w) * g)); _noise[k] = ((z - z.mean()) / z.std()).astype(np.float32)[..., None]
    return _noise[k]

# ------------------------------------------------------------------ canvas + shapes
class Canvas:
    def __init__(self, n=R):
        self.n = n; self.a = np.zeros((n, n, NCH), np.float32)
        self.a[..., CH['ao']] = 1; self.a[..., CH['f0']] = F0_DIELECTRIC; self.a[..., CH['por']] = POR_WOOD
    def put_wood(self, region_mask, wood6, base_h, por=POR_WOOD, rough_add=0.0, tint=(1, 1, 1)):
        """Fill pixels where region_mask (n x n bool) with wood6 (n x n x 6 aligned to canvas)."""
        m = region_mask
        A = self.a
        A[m, 0:3] = wood6[m, 0:3] * np.asarray(tint, np.float32)
        A[m, CH['rough']] = np.clip(wood6[m, 3] + rough_add, 0.02, 1)
        A[m, CH['h']] = base_h[m] + wood6[m, 4] if np.ndim(base_h) else base_h + wood6[m, 4]
        A[m, CH['ao']] = wood6[m, 5]; A[m, CH['f0']] = F0_DIELECTRIC; A[m, CH['por']] = por

def poly_mask(polys, bbox, ss=4):
    """Anti-aliased coverage of polygons (list of (pts, fill 1/0)) inside bbox (x0,y0,x1,y1) canvas px."""
    x0, y0, x1, y1 = bbox; w, h = x1 - x0, y1 - y0
    im = Image.new('L', (w * ss, h * ss), 0); d = ImageDraw.Draw(im)
    for pts, fill in polys:
        p = [((x - x0) * ss, (y - y0) * ss) for x, y in pts]
        d.polygon(p, fill=255 if fill else 0)
    cov = np.asarray(im.resize((w, h), Image.BOX), np.float32) / 255.0
    return cov
def inside_dist_mm(cov):
    m = cov > 0.5
    return ndi.distance_transform_edt(m).astype(np.float32) * MM
def ellipse_pts(cx, cy, rx, ry, n=96, a0=0, a1=2 * np.pi):
    t = np.linspace(a0, a1, n, endpoint=(a1 - a0) < 2 * np.pi - 1e-6)
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], -1)
def capsule_path_pts(path, width, n_cap=16):
    """Outline polygon of a thick polyline (mm coords)."""
    P = np.asarray(path, float); hw = width / 2
    seg = np.diff(P, axis=0); nrm = np.stack([-seg[:, 1], seg[:, 0]], -1); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    nv = np.vstack([nrm[:1], (nrm[:-1] + nrm[1:]) / 2, nrm[-1:]]); nv /= np.linalg.norm(nv, axis=1, keepdims=True)
    left = P + nv * hw; right = P - nv * hw
    a_end = np.arctan2(nv[-1, 1], nv[-1, 0]); a_st = np.arctan2(nv[0, 1], nv[0, 0])
    cap_e = [P[-1] + hw * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(a_end, a_end - np.pi, n_cap)]
    cap_s = [P[0] + hw * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(a_st + np.pi, a_st, n_cap)]
    return np.vstack([left, cap_e, right[::-1], cap_s])

class Xf:
    """Local mm frame -> canvas px: rotate by deg, then translate to (tx, ty) mm."""
    def __init__(self, tx, ty, deg=0.0, sc=1.0):
        self.t = np.array([tx, ty], float); th = np.deg2rad(deg); self.c, self.s = np.cos(th), np.sin(th); self.k = sc
    def fwd(self, pts):
        p = np.asarray(pts, float) * self.k; x = p[..., 0] * self.c - p[..., 1] * self.s; y = p[..., 0] * self.s + p[..., 1] * self.c
        return np.stack([x + self.t[0], y + self.t[1]], -1) * PXMM
    def inv_grid(self, bbox):
        x0, y0, x1, y1 = bbox; yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        X = (xx + 0.5) * MM - self.t[0]; Y = (yy + 0.5) * MM - self.t[1]
        return (X * self.c + Y * self.s) / self.k, (-X * self.s + Y * self.c) / self.k   # local u, v in mm

def bbox_of(pts_px, n, pad=8):
    p = np.asarray(pts_px); x0, y0 = np.floor(p.min(0)).astype(int) - pad; x1, y1 = np.ceil(p.max(0)).astype(int) + pad
    return max(x0, 0), max(y0, 0), min(x1, n), min(y1, n)

def composite(cv, bbox, cov, layer):
    """layer: dict of arrays/values over bbox: rgb (h,w,3), rough, h (absolute mm), ao, f0, por."""
    x0, y0, x1, y1 = bbox; A = cv.a[y0:y1, x0:x1]; a = cov[..., None]
    A[..., 0:3] = A[..., 0:3] * (1 - a) + layer['rgb'] * a
    for k in ('rough', 'h', 'ao'):
        v = layer.get(k, 1.0 if k == 'ao' else None)
        A[..., CH[k]] = A[..., CH[k]] * (1 - cov) + v * cov
    hard = cov > 0.5
    A[..., CH['f0']] = np.where(hard, layer['f0'], A[..., CH['f0']])
    A[..., CH['por']] = np.where(hard, layer['por'], A[..., CH['por']])

def rounded(d_in, bw):
    """Rounded edge profile 0..1 from inside distance."""
    t = np.clip(d_in / bw, 0, 1); return np.sqrt(1 - (1 - t) ** 2)

# ------------------------------------------------------------------ AO + LabPBR encode + mips
def cavity_ao(h):
    ao = np.ones_like(h)
    for s, k in ((3, 0.10), (12, 0.06), (40, 0.035), (110, 0.02)):
        d = ndi.gaussian_filter(h, s, mode='wrap') - h
        ao *= np.exp(-k * np.maximum(d, 0) * EXAG)
    return ao

def finalize(cv):
    """Returns full-res maps dict: albedo (sRGB 0..1), normal (n x n x 3, DirectX y-down), rough, ao, height alpha, f0, por."""
    A = cv.a; h = A[..., CH['h']] * EXAG
    gy, gx = np.gradient(h)                 # mm per px
    gx /= MM; gy /= MM
    nrm = np.stack([-gx, -gy, np.ones_like(gx)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    ao = np.clip(A[..., CH['ao']], 0, 1) * cavity_ao(A[..., CH['h']])
    return dict(alb=np.clip(A[..., 0:3], 0, 1), nrm=nrm.astype(np.float32), rough=np.clip(A[..., CH['rough']], 0.02, 1),
                ao=np.clip(ao, 0.05, 1), h=A[..., CH['h']].copy(), f0=A[..., CH['f0']], por=A[..., CH['por']])

def down2(m):
    """2x2 downsample of a finalized map set (linear-light albedo, Toksvig roughness, majority metal)."""
    b = lambda x: (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2]) * 0.25
    alb = lin2srgb(b(srgb2lin(m['alb'])))
    nsum = b(m['nrm']); L = np.linalg.norm(nsum, axis=-1, keepdims=True); nrm = nsum / np.maximum(L, 1e-6)
    Ls = np.clip(L[..., 0], 1e-3, 1)
    alpha2 = b(m['rough'] ** 4)                        # alpha = r^2  -> alpha^2 = r^4
    var = (1 - Ls) / Ls
    rough = np.clip((alpha2 + var) ** 0.25, 0.02, 1)  # back to perceptual
    metal = b((m['f0'] >= 230).astype(np.float32))
    f0 = np.where(metal >= 0.5, 255.0, np.round(b(np.where(m['f0'] >= 230, F0_DIELECTRIC, m['f0']))))
    por = np.round(b(m['por'])); por = np.where(f0 >= 230, 0, por)
    return dict(alb=alb, nrm=nrm, rough=rough, ao=b(m['ao']), h=b(m['h']), f0=f0, por=por)

def encode_save(m, path_noext, hmax=None):
    """Writes <name>.png (albedo), <name>_n.png, <name>_s.png in labPBR 1.3."""
    u8 = lambda x: np.clip(np.round(x * 255), 0, 255).astype(np.uint8)
    Image.fromarray(u8(m['alb']), 'RGB').save(path_noext + '.png')
    hmax = m['h'].max() if hmax is None else hmax
    lev = 255 - (hmax - m['h']) * EXAG / (250.0 / 255.0)
    n = np.dstack([u8(m['nrm'][..., 0] * 0.5 + 0.5), u8(m['nrm'][..., 1] * 0.5 + 0.5), u8(m['ao']),
                   np.clip(np.round(lev), 1, 255).astype(np.uint8)])
    Image.fromarray(n, 'RGBA').save(path_noext + '_n.png')
    s = np.dstack([u8(1 - m['rough']), np.clip(m['f0'], 0, 255).astype(np.uint8), np.clip(m['por'], 0, 64).astype(np.uint8),
                   np.full(m['f0'].shape, 255, np.uint8)])
    Image.fromarray(s, 'RGBA').save(path_noext + '_s.png')

def save_all_res(m, outroot, rel, hmax=None):
    """Save 4K and the 2K/1K/512 mips (each mip from the one above) into outroot/<res>/<rel>."""
    for res in (4096, 2048, 1024, 512):
        if m['alb'].shape[0] != res: m = down2(m)
        p = os.path.join(outroot, str(res), rel); os.makedirs(os.path.dirname(p), exist_ok=True)
        encode_save(m, p, hmax)
