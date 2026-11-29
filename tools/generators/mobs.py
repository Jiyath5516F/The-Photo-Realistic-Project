"""Photoreal labPBR mob textures painted onto the vanilla Java entity box-UV layouts.

Every box face is painted in 3D: each texel knows where it sits on the box (X right, Y down, Z from front to back,
in model units = 1/16 block = 62.5 mm), so materials and features continue across the face edges.
Usage: python3 mobs.py OUT zombie|skeleton|sheep|golem   (master: 64 px per model unit, golem 32)
"""
import os, sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from common import ld, sst, srgb2lin, lin2srgb
OUT, MOB = (sys.argv[1], sys.argv[2]) if __name__ == '__main__' else ('.', 'zombie')
UNIT_MM = 62.5
EXAG = 2.0
rng = np.random.default_rng({'zombie': 1, 'skeleton': 2, 'sheep': 3, 'golem': 4}[MOB])

# ------------------------------------------------------------------ scans + noise, sampled in mm
_scan = {}
def scan(name, size_mm, mmpx):
    k = (name, size_mm, mmpx)
    if k in _scan: return _scan[k]
    g = lambda a: a.mean(-1) if a.ndim == 3 else a
    d = ld(f'{name}_Diffuse_4k.png'); r = g(ld(f'{name}_Rough_4k.png')); h = g(ld(f'{name}_Displacement_4k.png'))
    try: ao = g(ld(f'{name}_AO_4k.png'))
    except FileNotFoundError: ao = np.ones_like(r)
    n = max(64, int(round(size_mm / mmpx)))
    st = np.concatenate([d, r[..., None], h[..., None], ao[..., None]], -1)
    st = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(st[..., i], np.float32), 'F').resize((n, n), Image.LANCZOS)) for i in range(6)], -1)
    hh = st[..., 4]; hh = hh - ndi.gaussian_filter(hh, max(2, n / 40), mode='wrap'); st[..., 4] = hh / (np.percentile(np.abs(hh), 99) + 1e-6)
    lum = st[..., :3].mean(-1); st = np.concatenate([st, (lum / np.maximum(ndi.gaussian_filter(lum, max(2, n / 60), mode='wrap'), 1e-3))[..., None]], -1)  # ch6 = detail
    _scan[k] = st.astype(np.float32); return _scan[k]
def samp(T, a_mm, b_mm, mmpx):
    H, W = T.shape[:2]; u = a_mm / mmpx; v = b_mm / mmpx
    x0 = np.floor(u).astype(np.int64); y0 = np.floor(v).astype(np.int64); fx = (u - x0)[..., None]; fy = (v - y0)[..., None]
    x0 %= W; y0 %= H; x1 = (x0 + 1) % W; y1 = (y0 + 1) % H
    return T[y0, x0] * (1 - fx) * (1 - fy) + T[y0, x1] * fx * (1 - fy) + T[y1, x0] * (1 - fx) * fy + T[y1, x1] * fx * fy
_nz = {}
def noise(seed, feat_mm, a_mm, b_mm, aniso=(1.0, 1.0)):
    k = (seed, feat_mm, aniso)
    if k not in _nz:
        n = 512; w = np.random.default_rng(seed).standard_normal((n, n)); fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.fftfreq(n)[None, :]
        z = np.real(np.fft.ifft2(np.fft.fft2(w) * np.exp(-0.5 * ((fx * aniso[0]) ** 2 + (fy * aniso[1]) ** 2) * (6 * 2 * np.pi) ** 2)))
        _nz[k] = ((z - z.mean()) / z.std()).astype(np.float32)[..., None]
    return samp(_nz[k], a_mm, b_mm, feat_mm / 6.0)[..., 0]

# ------------------------------------------------------------------ atlas + box faces
class Atlas:
    def __init__(self, tw, th, P):
        self.P = P; self.W, self.H = tw * P, th * P; self.mmpx = UNIT_MM / P
        z = lambda c=None: np.zeros((self.H, self.W) if c is None else (self.H, self.W, c), np.float32)
        self.alb, self.h, self.r, self.f0, self.por, self.sss, self.a, self.ao, self.em = z(3), z(), z() + 0.8, z() + 10, z(), z(), z(), z() + 1, z()
        self.faces = []
    def box(self, u, v, w, h, d, paint, tag=''):
        rects = {'right': (u, v + d, d, h), 'front': (u + d, v + d, w, h), 'left': (u + d + w, v + d, d, h),
                 'back': (u + 2 * d + w, v + d, w, h), 'top': (u + d, v, w, d), 'bottom': (u + d + w, v, w, d)}
        for face, (fu, fv, fw, fh) in rects.items():
            P = self.P; x0, y0, nx, ny = int(round(fu * P)), int(round(fv * P)), int(round(fw * P)), int(round(fh * P))
            if nx < 1 or ny < 1: continue
            s = (np.arange(nx) + 0.5)[None, :] / P + np.zeros((ny, 1)); t = (np.arange(ny) + 0.5)[:, None] / P + np.zeros((1, nx))
            X, Y, Z, p = {'right': (0 * s, t, d - s, s), 'front': (s, t, 0 * s, d + s), 'left': (w + 0 * s, t, s, d + w + s),
                          'back': (w - s, t, d + 0 * s, 2 * d + w + s), 'top': (s, 0 * t, d - t, None), 'bottom': (s, h + 0 * t, t, None)}[face]
            g = dict(face=face, s=s, t=t, X=X, Y=Y, Z=Z, p=p, w=w, h=h, d=d, tag=tag, mm=self.mmpx,
                     A=(p * UNIT_MM if p is not None else X * UNIT_MM + 1700.0), B=(Y * UNIT_MM if p is not None else Z * UNIT_MM + 900.0))
            L = paint(g)
            sl = (slice(y0, y0 + ny), slice(x0, x0 + nx))
            self.alb[sl] = L['alb']; self.h[sl] = L['h']; self.r[sl] = L['r']; self.f0[sl] = L.get('f0', 10); self.por[sl] = L.get('por', 0)
            self.sss[sl] = L.get('sss', 0); self.a[sl] = L.get('a', 1); self.ao[sl] = L.get('ao', 1); self.em[sl] = L.get('em', 0)
            self.faces.append(sl)
    def save(self, name, pbr=True):
        out = os.path.join(OUT, str(self.W), 'assets/minecraft/textures/entity', name); os.makedirs(os.path.dirname(out), exist_ok=True)
        u8 = lambda x: np.clip(np.round(x * 255), 0, 255).astype(np.uint8)
        A = (self.a > 0.5)
        col = np.where(A[..., None], u8(self.alb), 0)
        Image.fromarray(np.dstack([col, np.where(A, 255, 0).astype(np.uint8)]), 'RGBA').save(out + '.png')
        if not pbr: print('saved', name, self.W, flush=True); return
        n = np.zeros((self.H, self.W, 3), np.float32); n[..., 2] = 1; ao = np.ones((self.H, self.W), np.float32)
        for sl in self.faces:                                       # normals + cavity AO per face (no bleeding across seams)
            hh = self.h[sl] * EXAG
            gy, gx = np.gradient(hh) if min(hh.shape) > 1 else (np.zeros_like(hh), np.zeros_like(hh))
            v = np.stack([-gx / self.mmpx, -gy / self.mmpx, np.ones_like(hh)], -1); n[sl] = v / np.linalg.norm(v, axis=-1, keepdims=True)
            c = np.ones_like(hh)
            for s_, k in ((1.5, 0.12), (5, 0.07), (15, 0.04)):
                c *= np.exp(-k * np.maximum(ndi.gaussian_filter(self.h[sl], s_ * 0.98 / self.mmpx, mode='nearest') - self.h[sl], 0) * EXAG)
            ao[sl] = c
        ao = np.clip(ao * self.ao, 0.05, 1)
        hmax = max(float(self.h[A].max()) if A.any() else 0.0, 0.0)
        lev = 255 - (hmax - self.h) * EXAG / (250.0 / 255.0)
        Image.fromarray(np.dstack([u8(n[..., 0] * .5 + .5), u8(n[..., 1] * .5 + .5), u8(ao), np.clip(np.round(lev), 1, 255).astype(np.uint8)]), 'RGBA').save(out + '_n.png')
        blue = np.where(self.sss > 0.05, np.round(65 + np.clip(self.sss, 0, 1) * 190), np.clip(np.round(self.por), 0, 64))
        em = np.where(self.em > 0.02, np.clip(np.round(self.em * 254), 1, 254), 255)
        Image.fromarray(np.dstack([u8(1 - np.clip(self.r, 0.02, 1)), np.clip(np.round(self.f0), 0, 255).astype(np.uint8), blue.astype(np.uint8), em.astype(np.uint8)]), 'RGBA').save(out + '_s.png')
        print('saved', name, self.W, flush=True)

# ------------------------------------------------------------------ helpers
def L(shape, alb, h=0.0, r=0.8, f0=10.0, por=0.0, sss=0.0, a=1.0, ao=1.0):
    b = lambda x: np.broadcast_to(np.asarray(x, np.float32), shape).copy()
    return dict(alb=np.broadcast_to(np.asarray(alb, np.float32), shape + (3,)).copy(), h=b(h), r=b(r), f0=b(f0), por=b(por), sss=b(sss), a=b(a), ao=b(ao), em=b(0))
def over(Lr, m, alb=None, h=None, r=None, f0=None, por=None, sss=None, ao=None, hadd=None, em=None):
    """Composite a layer with coverage m (0..1). Hard properties switch at m > 0.5."""
    m = np.clip(m, 0, 1); hm = m > 0.5
    if alb is not None: Lr['alb'] = Lr['alb'] * (1 - m[..., None]) + np.asarray(alb) * m[..., None]
    if h is not None: Lr['h'] = Lr['h'] * (1 - m) + h * m
    if hadd is not None: Lr['h'] = Lr['h'] + hadd * m
    if r is not None: Lr['r'] = Lr['r'] * (1 - m) + r * m
    for k, val in (('f0', f0), ('por', por), ('sss', sss)):
        if val is not None: Lr[k] = np.where(hm, val, Lr[k])
    if ao is not None: Lr['ao'] = Lr['ao'] * (1 - m) + ao * m
    if em is not None: Lr['em'] = np.maximum(Lr['em'], em * m)
    return Lr
def ell(g, cx, cy, rx, ry):          # normalised distance on the face (s, t)
    return np.sqrt(((g['s'] - cx) / rx) ** 2 + ((g['t'] - cy) / ry) ** 2)
def soft(dist, edge=0.12): return sst(1.0, 1.0 - edge, dist)
def dome(dist): return np.sqrt(np.clip(1 - dist ** 2, 0, 1))

# ------------------------------------------------------------------ materials
def skin_zombie(g):
    mm = g['mm']; A, B = g['A'], g['B']; sh = g['s'].shape
    T = samp(scan('brown_leather', 260, mm), A, B, mm)
    n1, n2, n3 = noise(11, 40, A, B), noise(12, 12, A, B), noise(13, 6, A, B)
    base = np.array([0.35, 0.40, 0.31]) * (1 - sst(-0.5, 1.5, n1)[..., None]) + np.array([0.43, 0.42, 0.32]) * sst(-0.5, 1.5, n1)[..., None]
    bz = sst(0.8, 2.2, noise(15, 30, A, B))[..., None] * 0.4
    base = base * (1 - bz) + np.array([0.34, 0.27, 0.31]) * bz   # bruises
    rot = sst(1.6, 2.6, noise(16, 18, A, B) + 0.3 * n3) * 0.6; base = base * (1 - rot[..., None]) + np.array([0.22, 0.21, 0.13]) * rot[..., None]
    vein = sst(0.09, 0.0, np.abs(noise(14, 9, A, B, (1.0, 0.45)))) * sst(-0.3, 0.8, n1)
    base = base * (1 - 0.45 * vein[..., None]) + np.array([0.20, 0.20, 0.30]) * 0.45 * vein[..., None]
    alb = base * np.clip(T[..., 6], 0.6, 1.5)[..., None] ** 0.7
    Lr = L(sh, alb, h=0.4 * T[..., 4] - 0.3 * rot - 0.15 * vein, r=0.42 + 0.08 * n2 - 0.1 * rot, f0=8, sss=0.32)
    return Lr
def cloth(g, color, fade, seed):
    mm = g['mm']; A, B = g['A'], g['B']
    T = samp(scan('denim_fabric_03', 320, mm), A, B, mm)
    n1, n2 = noise(seed, 50, A, B), noise(seed + 1, 10, A, B)
    c = np.asarray(color) * (1 + 0.45 * fade * (sst(-0.6, 1.6, n1)[..., None] - 0.5))
    grime = sst(0.8, 2.6, n2 * 0.6 + n1 * 0.8) * 0.5
    c = c * (1 - grime[..., None]) + np.array([0.20, 0.16, 0.10]) * grime[..., None]
    alb = c * np.clip(T[..., 6], 0.6, 1.5)[..., None] ** 1.2
    return L(g['s'].shape, alb, h=0.9 + 0.35 * T[..., 4], r=0.88 - 0.1 * grime, f0=10, por=42)
def torn(g, Lr, under, seed, amount, hem=None):
    """Tear holes in a cloth layer revealing `under` (another layer), with frayed light thread edges."""
    A, B = g['A'], g['B']
    tear = noise(seed, 40, A, B) + 0.35 * noise(seed + 1, 6, A, B)
    if hem is not None: tear = tear + hem
    m = sst(amount, amount + 0.08, tear); fray = sst(amount - 0.35, amount, tear) * (1 - m)
    out = {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in under.items()}
    for k in ('alb', 'h', 'r', 'f0', 'por', 'sss', 'ao', 'em'):
        mk = m[..., None] if k == 'alb' else m
        out[k] = under[k] * mk + Lr[k] * (1 - mk) if k != 'f0' and k != 'por' and k != 'sss' else np.where(m > 0.5, under[k], Lr[k])
    out['alb'] = out['alb'] * (1 - 0.35 * fray[..., None]) + np.array([0.75, 0.75, 0.70]) * 0.35 * fray[..., None] * (noise(seed + 2, 1.2, A, B) > 0)[..., None]
    out['h'] = out['h'] - 0.6 * m + 0.3 * fray
    return out
def bone(g, seed=21):
    mm = g['mm']; A, B = g['A'], g['B']
    T = samp(scan('rock_01', 700, mm), A, B, mm)
    n1, n2 = noise(seed, 45, A, B), noise(seed + 1, 8, A, B)
    c = np.array([0.74, 0.69, 0.57]) * (1 - sst(-0.4, 1.8, n1)[..., None] * 0.45) + np.array([0.55, 0.44, 0.29]) * sst(-0.4, 1.8, n1)[..., None] * 0.45
    c = c * (1 - 0.25 * sst(1.4, 2.2, n2)[..., None]) + np.array([0.42, 0.36, 0.26]) * 0.25 * sst(1.4, 2.2, n2)[..., None]
    alb = c * np.clip(T[..., 6], 0.6, 1.4)[..., None] ** 1.1
    crack = sst(0.05, 0.0, np.abs(noise(seed + 2, 14, A, B))) * sst(0.6, 1.2, noise(seed + 3, 30, A, B))
    alb = alb * (1 - 0.55 * crack[..., None])
    return L(g['s'].shape, alb, h=0.45 * T[..., 4] - 0.5 * crack, r=0.55 + 0.06 * n2, f0=11, por=26)
def short_hair(g, color, seed, length=1.0):
    mm = g['mm']; A, B = g['A'], g['B']
    T = samp(scan('polar_fleece', 270, mm), A, B, mm)
    strands = noise(seed, 2.2 * length, A, B, (1.0, 0.25))
    c = np.asarray(color) * np.clip(T[..., 6], 0.7, 1.3)[..., None] * (1 + 0.08 * strands[..., None])
    return L(g['s'].shape, c, h=0.5 * T[..., 4] + 0.25 * strands, r=0.85, f0=9, sss=0.3)
def fleece(g, seed, dirt=0.35):
    mm = g['mm']; A, B = g['A'], g['B']
    T = samp(scan('curly_teddy_natural', 520, mm), A, B, mm)
    lock = noise(seed, 28, A, B); n2 = noise(seed + 1, 60, A, B)
    lk = sst(-1.2, 1.4, lock + 0.35 * noise(seed + 7, 9, A, B))               # rounded locks
    hh = 1.4 * T[..., 4] + 4.0 * lk
    cav = sst(-1.5, 1.0, 0.5 * T[..., 4] + 1.5 * (lk - 0.5))
    c = np.array([0.93, 0.90, 0.83]) * np.clip(T[..., 6], 0.88, 1.12)[..., None] * (0.74 + 0.26 * cav)[..., None]
    low = sst(0.3, 1.0, g['Y'] / max(g['h'], 1e-3)) if g['p'] is not None else 0.0
    dm = np.clip(dirt * (0.5 * low + sst(0.3, 1.8, n2)), 0, 0.8)
    c = c * (1 - dm[..., None]) + np.array([0.62, 0.53, 0.38]) * dm[..., None]
    return L(g['s'].shape, c, h=hh, r=0.92, f0=9, sss=0.45, ao=0.75 + 0.25 * cav)
def iron(g, seed=41, rust=0.22):
    mm = g['mm']; A, B = g['A'], g['B']
    T = samp(scan('rusty_metal_04', 1400, mm), A, B, mm)
    red = T[..., 0] - T[..., 2]
    n1, n2, n3 = noise(seed, 70, A, B), noise(seed + 1, 9, A, B), noise(seed + 2, 25, A, B)
    rm = sst(0.10, 0.2, red) * sst(1.5 - rust * 2, 2.0 - rust * 2, n1 + 0.5 * n3)
    scale = sst(1.9, 2.5, n3) * (1 - rm) * 0.7                              # occasional dark mill-scale patch
    scr = sst(1.4, 2.4, noise(seed + 5, 3, A, B, (1.0, 0.12)))                    # fine scratches
    metal = np.array([0.70, 0.70, 0.68]) * (1 + 0.04 * n2[..., None] + 0.06 * sst(-1, 1, n1)[..., None]) * np.clip(T[..., 6], 0.9, 1.1)[..., None] * (1 + 0.12 * scr[..., None])
    c = metal * (1 - scale[..., None]) + np.array([0.19, 0.19, 0.19]) * scale[..., None]
    c = c * (1 - rm[..., None]) + T[..., :3] * 0.95 * rm[..., None]
    streak = sst(1.0, 2.2, noise(seed + 4, 8, A, B, (1.0, 0.08))) * sst(0.8, 1.8, n1) * (1 - rm) * 0.25   # rust run-off below rust
    c = c * (1 - streak[..., None]) + np.array([0.45, 0.28, 0.16]) * streak[..., None]
    r = np.where(rm > 0.5, 0.85, np.where(scale > 0.5, 0.65, 0.52 + 0.06 * n2 + 0.1 * scr * 0 + 0.15 * streak))
    f0 = np.where((rm > 0.5) | (scale > 0.5) | (streak > 0.15), 11, 255)
    return L(g['s'].shape, c, h=0.25 * T[..., 4] + 0.5 * rm, r=r, f0=f0, por=np.where(rm > 0.5, 12, 0))
def eye(Lr, g, cx, cy, rx, ry, sclera, iris, pupil, iris_r=0.45, horizontal_pupil=False, socket=1.0):
    d = ell(g, cx, cy, rx, ry)
    if socket:
        sk = ell(g, cx, cy, rx * 1.45, ry * 1.6)
        Lr = over(Lr, soft(sk, 0.5) * 0.55, alb=Lr['alb'] * 0.45, hadd=-4.0 * socket)
    m = soft(d, 0.15)
    di = np.sqrt(((g['s'] - cx) / (rx * iris_r * 1.4)) ** 2 + ((g['t'] - cy) / (ry * 0.95)) ** 2)
    col = np.asarray(sclera) * (1 - soft(di, 0.2)[..., None]) + np.asarray(iris) * soft(di, 0.2)[..., None]
    pp = np.sqrt(((g['s'] - cx) / (rx * (0.38 if horizontal_pupil else 0.16))) ** 2 + ((g['t'] - cy) / (ry * (0.22 if horizontal_pupil else 0.4))) ** 2)
    col = col * (1 - soft(pp, 0.3)[..., None]) + np.asarray(pupil) * soft(pp, 0.3)[..., None]
    return over(Lr, m, alb=col, h=Lr['h'] + 1.5 * dome(d), r=0.06, f0=14, por=0, sss=0.0)

# ================================================================== ZOMBIE (zombie.png, 64x64)
def zombie():
    at = Atlas(64, 64, 64)
    def head(g):
        Lr = skin_zombie(g); f = g['face']; A, B = g['A'], g['B']
        hair_m = {'top': 1.0, 'back': sst(3.5, 2.6, g['t']), 'right': sst(2.2, 1.4, g['t']), 'left': sst(2.2, 1.4, g['t']), 'front': sst(1.1, 0.6, g['t'])}.get(f, 0.0)
        hair_m = np.clip(hair_m * sst(-1.2, -0.3, noise(31, 18, A, B)), 0, 1)
        if f != 'bottom':
            st_ = noise(32, 1.0, A, B, (1.0, 0.15))
            Lr = over(Lr, hair_m, alb=np.array([0.075, 0.08, 0.05]) * (1 + 0.5 * st_[..., None]), hadd=1.2 + 0.4 * st_, r=0.55, sss=0.0, por=20)
        if f == 'front':
            Lr = over(Lr, soft(ell(g, 4, 3.9, 3.4, 0.35), 0.6) * 0.5, alb=Lr['alb'] * 0.55, hadd=1.5)                    # brow ridge
            for cx in (2.0, 6.0):
                Lr = over(Lr, soft(ell(g, cx, 4.6, 1.05, 0.62), 0.9) * 0.8, alb=Lr['alb'] * 0.35, hadd=-3.5)          # sunken, bruised sockets
                Lr = eye(Lr, g, cx, 4.62, 0.5, 0.27, (0.36, 0.34, 0.24), (0.30, 0.31, 0.27), (0.12, 0.12, 0.11), iris_r=0.62, socket=0)
            nose = soft(ell(g, 4, 5.0, 0.55, 1.0), 0.6); Lr = over(Lr, nose, hadd=2.5, alb=Lr['alb'] * 1.06)
            for cx in (3.65, 4.35): Lr = over(Lr, soft(ell(g, cx, 5.85, 0.2, 0.13), 0.4), alb=np.array([0.05, 0.04, 0.03]), hadd=-3.0)
            mouth = ell(g, 4, 6.95, 1.25, 0.2 + 0.05 * np.sin(g['s'] * 5))
            Lr = over(Lr, soft(ell(g, 4, 6.95, 1.55, 0.45), 0.7) * 0.55, alb=np.array([0.27, 0.22, 0.23]), hadd=0.4)            # lips
            Lr = over(Lr, soft(mouth, 0.35), alb=np.array([0.06, 0.03, 0.03]), hadd=-4.0, r=0.3)
            k = np.floor((g['s'] - 2.75) / 0.31); jit = np.sin(k * 12.9898) * 43758.5 % 1
            teeth = soft(mouth, 0.35) * (g['t'] < 6.97 + 0.08 * jit) * (np.abs(((g['s'] - 2.75) / 0.31) % 1 - 0.5) < 0.36) * (np.abs(g['s'] - 4) < 1.1) * (jit > 0.18)
            Lr = over(Lr, teeth, alb=np.array([0.46, 0.39, 0.25]) * (0.8 + 0.3 * jit[..., None]), hadd=1.0, r=0.45, sss=0.0, por=4)
            wd = ell(g, 6.6, 6.2, 0.6, 0.45) + 0.35 * noise(17, 4, g['A'], g['B'])
            Lr = over(Lr, soft(wd, 0.4) * 0.9, alb=np.array([0.24, 0.08, 0.06]), hadd=-1.2, r=0.25)                   # wound
            Lr = over(Lr, soft(wd * 0.85, 0.3) * (1 - soft(wd, 0.4)) * 0.5, alb=np.array([0.45, 0.40, 0.22]))
        return Lr
    def body(g):
        sk = skin_zombie(g); sh = cloth(g, (0.17, 0.31, 0.31), 0.35, 51); f = g['face']
        if f == 'front': sk = over(sk, soft(ell(g, 4, 0, 1.6, 1.1), 0.3), hadd=0)                                          # neckline
        hem = 2.0 * sst(10.6, 11.9, g['Y']) if g['p'] is not None else (3.0 if f == 'bottom' else 0)
        neck = 3.0 * soft(ell(g, 4, 0, 1.7, 1.2), 0.2) if f == 'front' else (2.0 * sst(1.2, 0.4, np.abs(g['X'] - 4)) * sst(1.4, 0.8, 3 - g['Z']) if f == 'top' else 0)
        return torn(g, sh, sk, 61, 2.25, hem=hem + neck)
    def arm(g):
        sk = skin_zombie(g); f = g['face']
        if f == 'bottom': return over(sk, 0.6, alb=sk['alb'] * 0.6)
        sl = cloth(g, (0.17, 0.31, 0.31), 0.35, 52)
        cut = 3.0 * sst(3.4, 4.4, g['Y'] + 0.5 * noise(71, 6, g['A'], g['B'])) if g['p'] is not None else 0.0
        out = torn(g, sl, sk, 72, 2.4, hem=cut)
        nails = 0
        return over(out, sst(10.5, 12, g['Y']) * 0.4 if g['p'] is not None else 0, alb=out['alb'] * 0.55)                  # dirty hands
    def leg(g):
        tr = cloth(g, (0.15, 0.16, 0.29), 0.3, 81); f = g['face']
        sk = skin_zombie(g)
        mud = sst(6.5, 11.5, g['Y']) * sst(-0.8, 1.2, noise(82, 10, g['A'], g['B'])) if g['p'] is not None else 0
        tr = over(tr, mud * 0.8, alb=np.array([0.20, 0.15, 0.09]), r=0.75, hadd=0.4)
        if f == 'front': tr = over(tr, soft(ell(g, 2, 5.8, 1.6, 1.3), 0.8) * 0.35, alb=tr['alb'] * 1.5)                     # worn knee
        leg_ = torn(g, tr, sk, 83, 2.5, hem=(1.8 * sst(9.4, 10.6, g['Y']) * (noise(84, 5, g['A'], g['B']) > -0.3)) if g['p'] is not None else 0)
        shoe_m = sst(10.6, 10.8, g['Y']) if g['p'] is not None else (1.0 if f == 'bottom' else 0)
        T = samp(scan('brown_leather', 260, g['mm']), g['A'], g['B'], g['mm'])
        return over(leg_, shoe_m, alb=np.array([0.11, 0.095, 0.08]) * np.clip(T[..., 6], 0.6, 1.5)[..., None], h=1.5 + 0.5 * T[..., 4], r=0.5, f0=10, por=14, sss=0)
    at.box(0, 0, 8, 8, 8, head, 'head')
    at.box(16, 16, 8, 12, 4, body, 'body')
    at.box(40, 16, 4, 12, 4, arm, 'arm')
    at.box(0, 16, 4, 12, 4, leg, 'leg')
    at.save('zombie/zombie')

# ================================================================== SKELETON (skeleton.png, 64x32)
def skeleton():
    at = Atlas(64, 32, 64)
    DARK = np.array([0.075, 0.06, 0.045])
    def head(g):
        Lr = bone(g, 21); f = g['face']; A, B = g['A'], g['B']
        sut = sst(0.07, 0.0, np.abs(noise(23, 4, A, B) * 0.35 + (np.sin(g['X'] * 9) * 0.06 if f == 'top' else 0) +
                                    ((g['Z'] - 3.0) if f == 'top' else ((g['Y'] - 2.2) if f == 'back' else 9))))
        Lr = over(Lr, sut * 0.8, alb=Lr['alb'] * 0.45, hadd=-0.4)
        if f == 'top': Lr = over(Lr, sst(0.07, 0.0, np.abs(g['X'] - 4 + 0.12 * noise(24, 4, A, B))) * (g['Z'] > 3) * 0.8, alb=Lr['alb'] * 0.45, hadd=-0.4)
        if f == 'front':
            for cx in (2.15, 5.85):
                ang = np.arctan2(g['t'] - 4.5, g['s'] - cx)
                d = ell(g, cx, 4.45, 1.25, 1.15) * (1 + 0.10 * np.sin(2 * ang + cx) + 0.07 * np.sin(3 * ang) + 0.05 * noise(26, 3, g['A'], g['B']))
                Lr = over(Lr, soft(d * 0.8, 0.6) * 0.55, alb=Lr['alb'] * 0.55)                                         # grimy rim
                deep = np.clip(1 - d, 0, 1) ** 0.5
                Lr = over(Lr, soft(d, 0.15), alb=DARK * (1.6 - 0.9 * deep[..., None]), h=-14.0 * dome(d), r=0.9, por=0)
            tt_ = (g['t'] - 5.15) / 1.15
            halfw = 0.5 * np.sin(np.pi * np.clip(tt_, 0, 1)) ** 0.6 * (0.55 + 0.45 * tt_) + 0.04 * noise(27, 2.5, g['A'], g['B'])
            nm = (np.abs(g['s'] - 4) < halfw) & (tt_ > 0) & (tt_ < 1) & ~((np.abs(g['s'] - 4) < 0.05) & (tt_ > 0.35))
            Lr = over(Lr, ndi.gaussian_filter(nm.astype(np.float32), 2), alb=DARK, hadd=-9.0, r=0.9)
            Lr = over(Lr, soft(ell(g, 2.0, 5.6, 1.0, 0.45), 0.8) * 0.5, hadd=1.5, alb=Lr['alb'] * 1.06)                     # cheekbones
            Lr = over(Lr, soft(ell(g, 6.0, 5.6, 1.0, 0.45), 0.8) * 0.5, hadd=1.5, alb=Lr['alb'] * 1.06)
            band = (g['t'] > 6.7) & (g['t'] < 7.65) & (np.abs(g['s'] - 4) < 2.1)
            Lr = over(Lr, band.astype(np.float32), alb=DARK, hadd=-3.0)
            kk = np.floor((g['s'] - 1.9) / 0.6); jj = np.sin(kk * 7.13 + 1.3) * 43758.5 % 1
            tooth = band & (np.abs(((g['s'] - 1.9) / 0.6) % 1 - 0.5) < 0.36 + 0.06 * jj) & (g['t'] < 7.45 + 0.15 * jj) & (g['t'] > 6.72 + 0.1 * (jj > 0.8)) & (jj > 0.1)
            tt = np.clip((g['t'] - 6.7) / 0.85, 0, 1)
            Lr = over(Lr, tooth.astype(np.float32), alb=np.array([0.80, 0.74, 0.58]) * (1 - 0.3 * tt[..., None]), h=0.5 + 1.0 * np.sin(np.pi * np.clip(((g['s'] - 1.9) / 0.6) % 1, 0, 1)), r=0.38, por=4)
        if f == 'bottom': Lr = over(Lr, soft(ell(g, 4, 4, 3.0, 3.0), 0.3), alb=DARK, hadd=-10)
        return Lr
    def body(g):
        f = g['face']; Lr = L(g['s'].shape, DARK * (0.8 + 0.4 * sst(-1, 1, noise(29, 15, g['A'], g['B'])))[..., None], h=-10.0, r=0.95, por=0)
        B_ = bone(g, 25)
        def put(m, raise_=3.0):
            nonlocal Lr
            mm_ = np.clip(m, 0, 1); Lr = over(Lr, mm_, alb=B_['alb'], h=B_['h'] + raise_ * dome(1 - mm_) * 0 + raise_ * mm_ ** 0.5, r=0.55, f0=11, por=26)
        if f in ('front', 'back', 'left', 'right'):
            edge = (np.abs(g['X'] - 4) / 4) if f in ('front', 'back') else 1.0
            for k in range(5):
                yc = 1.25 + 1.5 * k + (0.45 * (1 - edge) if f == 'front' else 0.25 * edge) + 0.06 * noise(28 + k, 20, g['A'], g['B'])
                hw = 0.30 - 0.03 * k
                put(sst(hw, hw - 0.1, np.abs(g['t'] - yc)) * (g['t'] < 8.6))
            if f in ('front', 'back'):
                put(sst(0.5, 0.4, np.abs(g['s'] - 4)) * (g['t'] < (7.4 if f == 'front' else 12)) * (g['t'] > 0.3))         # sternum / spine
                if f == 'front':
                    vert = sst(0.55, 0.45, np.abs(g['s'] - 4)) * (g['t'] > 8.2) * (np.abs(((g['t'] - 8.2) / 0.9) % 1 - 0.5) < 0.38)
                    put(vert)
                else:
                    put(sst(0.6, 0.5, np.abs(g['s'] - 4)) * (np.abs((g['t'] / 0.9) % 1 - 0.5) < 0.4))
            put(sst(0.7, 0.5, np.abs(g['t'] - 11.4)))                                                                      # pelvis
        else:
            put(sst(0.45, 0.3, np.minimum(np.minimum(g['s'], 8 - g['s']), np.minimum(g['t'], 4 - g['t']))) if f == 'top' else np.ones_like(g['s']) * 0.0)
            if f == 'top': put(sst(1.6, 1.3, np.abs(g['s'] - 4)) * 1.0)
            if f == 'bottom': put(np.ones_like(g['s']))
        return Lr
    def limb(g):
        Lr = bone(g, 27); f = g['face']
        if g['p'] is not None:
            y = g['Y']
            for yc in (5.6, 6.4): Lr = over(Lr, sst(0.12, 0.0, np.abs(y - yc)), alb=Lr['alb'] * 0.5, hadd=-1.2)
            Lr = over(Lr, sst(0.6, 0.2, np.abs(y - 6.0)) * 0.6, hadd=1.0, alb=Lr['alb'] * 1.05)
            Lr = over(Lr, sst(0.5, 0.0, y) * 0.5 + sst(11.5, 12, y) * 0.5, hadd=0.8)
            fing = (y > 10.3) * sst(0.42, 0.47, np.abs(((g['p'] / 0.67) % 1) - 0.5))
            Lr = over(Lr, fing, alb=np.array([0.06, 0.05, 0.04]), hadd=-2.0)
            Lr = over(Lr, sst(0.1, 0.0, np.abs(y - 10.3)), alb=Lr['alb'] * 0.5, hadd=-1.0)
        return Lr
    at.box(0, 0, 8, 8, 8, head, 'head')
    at.box(16, 16, 8, 12, 4, body, 'body')
    at.box(40, 16, 2, 12, 2, limb, 'arm')
    at.box(0, 16, 2, 12, 2, limb, 'leg')
    at.save('skeleton/skeleton')

# ================================================================== SHEEP (sheep.png + sheep_fur.png / sheep_wool.png, 64x32)
def sheep():
    CREAM = (0.86, 0.82, 0.73)
    at = Atlas(64, 32, 64)
    def head(g):
        Lr = short_hair(g, CREAM, 91); f = g['face']
        if f == 'front':
            Lr = over(Lr, soft(ell(g, 3, 4.6, 1.25, 0.8), 0.6) * 0.75, alb=np.array([0.55, 0.45, 0.42]), r=0.3, sss=0.15, hadd=0.8)
            for cx in (2.45, 3.55): Lr = over(Lr, soft(ell(g, cx, 4.65, 0.28, 0.12), 0.4), alb=np.array([0.12, 0.07, 0.07]), hadd=-2.0)
            Lr = over(Lr, sst(0.09, 0.0, np.abs(g['t'] - 5.55)) * (np.abs(g['s'] - 3) < 1.0), alb=np.array([0.2, 0.13, 0.12]), hadd=-0.8)
            for cx in (0.55, 5.45): Lr = eye(Lr, g, cx, 2.1, 0.55, 0.38, (0.92, 0.88, 0.78), (0.55, 0.36, 0.12), (0.02, 0.02, 0.02), iris_r=0.85, horizontal_pupil=True, socket=0.6)
        return Lr
    def body(g): return short_hair(g, (0.82, 0.76, 0.68), 92)
    def leg(g):
        Lr = short_hair(g, CREAM, 93); f = g['face']
        hoof = sst(10.7, 10.9, g['Y']) if g['p'] is not None else (1.0 if f == 'bottom' else 0)
        Lr = over(Lr, hoof, alb=np.array([0.13, 0.11, 0.09]) * (1 + 0.15 * noise(94, 3, g['A'], g['B'], (1, 0.2))[..., None]), h=1.0, r=0.42, f0=11, sss=0, por=6)
        if f == 'front': Lr = over(Lr, sst(0.1, 0.0, np.abs(g['s'] - 2)) * hoof, alb=np.array([0.03, 0.03, 0.03]), hadd=-1.5)
        return Lr
    at.box(0, 0, 6, 6, 8, head); at.box(28, 8, 8, 16, 6, body); at.box(0, 16, 4, 12, 4, leg)
    at.save('sheep/sheep')
    fur = Atlas(64, 32, 64)
    fur.box(0, 0, 6, 6, 6, lambda g: fleece(g, 101, 0.2)); fur.box(28, 8, 8, 16, 6, lambda g: fleece(g, 102, 0.4)); fur.box(0, 16, 4, 6, 4, lambda g: fleece(g, 103, 0.5))
    fur.save('sheep/sheep_fur')
    base = os.path.join(OUT, str(fur.W), 'assets/minecraft/textures/entity/sheep/')
    for sfx in ('', '_n', '_s'):                                         # 1.21.5+ name for the same layer
        Image.open(base + 'sheep_fur' + sfx + '.png').save(base + 'sheep_wool' + sfx + '.png')
    und = Atlas(64, 32, 64)
    und.box(0, 0, 6, 6, 6, lambda g: short_hair(g, (0.90, 0.87, 0.80), 111, 1.6)); und.box(28, 8, 8, 16, 6, lambda g: short_hair(g, (0.88, 0.85, 0.78), 112, 1.6))
    und.box(0, 16, 4, 6, 4, lambda g: short_hair(g, (0.88, 0.85, 0.78), 113, 1.6))
    und.save('sheep/sheep_wool_undercoat')

# ================================================================== IRON GOLEM (iron_golem.png, 128x128, 32 px/unit)
def leaf_mask(g, cx, cy, size, ang):
    c, s = np.cos(ang), np.sin(ang); dx, dy = g['s'] - cx, g['t'] - cy
    u = (dx * c + dy * s) / size; v = (-dx * s + dy * c) / size        # u along leaf 0..1
    wid = 0.42 * np.sin(np.pi * np.clip(u, 0, 1)) ** 0.7 * (1 + 0.35 * np.cos(np.pi * np.clip(u, 0, 1) * 3) * (u > 0.15))
    m = sst(0.05, -0.02, np.abs(v) - wid) * (u > 0) * (u < 1)
    vein = sst(0.04, 0.0, np.abs(v)) * m
    return m, vein, u
def vines(g, Lr, seed, density=1.0):
    rng_ = np.random.default_rng(seed + hash(g['face']) % 1000)
    if g['p'] is None and g['face'] == 'bottom': return Lr
    W_, H_ = g['s'].max() + 0.1, g['t'].max() + 0.1
    nvine = int(rng_.poisson(1.5 * density * W_ / 6)) + (1 if density > 0.5 else 0)
    for _ in range(nvine):
        x = rng_.uniform(0, W_); length = rng_.uniform(0.35, 1.0) * H_; pts = [(x, 0.0)]
        while pts[-1][1] < length:
            x += rng_.normal(0, 0.25); pts.append((x, pts[-1][1] + 0.35))
        P_ = np.array(pts)
        dmin = np.full(g['s'].shape, 9.0)
        for (x0, y0), (x1, y1) in zip(P_[:-1], P_[1:]):
            vx, vy = x1 - x0, y1 - y0; t_ = np.clip(((g['s'] - x0) * vx + (g['t'] - y0) * vy) / (vx * vx + vy * vy), 0, 1)
            dmin = np.minimum(dmin, np.hypot(g['s'] - x0 - t_ * vx, g['t'] - y0 - t_ * vy))
        stem = sst(0.1, 0.05, dmin)
        Lr = over(Lr, stem, alb=np.array([0.20, 0.17, 0.08]), h=Lr['h'] + 2.5 * dome(dmin / 0.1), r=0.6, f0=10, por=10, sss=0.2)
        for k, (px, py) in enumerate(P_[1::2]):
            for side in (-1, 1):
                if rng_.random() < 0.25: continue
                ang = np.pi / 2 + side * rng_.uniform(0.6, 1.5); size = rng_.uniform(0.45, 0.75)
                m, vein, u = leaf_mask(g, px, py, size, ang)
                if not m.any(): continue
                gcol = np.array([0.10, 0.24, 0.05]) * rng_.uniform(0.75, 1.25) + np.array([0.06, 0.05, 0.0]) * rng_.random()
                col = gcol * (1 - 0.3 * vein[..., None]) * (0.85 + 0.3 * u[..., None].clip(0, 1))
                Lr = over(Lr, m, alb=col, h=Lr['h'] * 0 + np.maximum(Lr['h'], 0) + 3.0 + 1.5 * np.sin(np.pi * np.clip(u, 0, 1)), r=0.45, f0=10, por=0, sss=0.6)
    return Lr
def golem():
    at = Atlas(128, 128, 32)
    def seam_rivets(Lr, g, xs=(), ys=(), pitch=1.3):
        for x in xs:
            Lr = over(Lr, sst(0.09, 0.0, np.abs(g['s'] - x)), alb=Lr['alb'] * 0.35, hadd=-1.5)
            for k in np.arange(0.7, g['t'].max(), pitch):
                for xx_ in (x - 0.35, x + 0.35):
                    d = ell(g, xx_, k, 0.2, 0.2); Lr = over(Lr, soft(d, 0.3), h=Lr['h'] + 2.5 * dome(d), alb=Lr['alb'] * 0.92)
        for y in ys:
            Lr = over(Lr, sst(0.09, 0.0, np.abs(g['t'] - y)), alb=Lr['alb'] * 0.35, hadd=-1.5)
            for k in np.arange(0.7, g['s'].max(), pitch):
                d = ell(g, k, y + 0.35, 0.2, 0.2); Lr = over(Lr, soft(d, 0.3), h=Lr['h'] + 2.5 * dome(d), alb=Lr['alb'] * 0.92)
        return Lr
    def head(g):
        Lr = iron(g, 41, 0.18); f = g['face']
        if f == 'front':
            Lr = over(Lr, sst(0.4, 0.1, np.abs(g['t'] - 3.7)) * (np.abs(g['s'] - 4) < 3.6), hadd=4.0, alb=Lr['alb'] * 1.05)    # brow
            Lr = over(Lr, sst(0.12, 0.0, np.abs(g['t'] - 4.15)) * (np.abs(g['s'] - 4) < 3.6), alb=Lr['alb'] * 0.35)
            for cx in (2.4, 5.6):
                d = ell(g, cx, 5.0, 0.95, 0.6)
                Lr = over(Lr, soft(d, 0.2), alb=np.array([0.05, 0.03, 0.03]), h=-7.0 * dome(d), r=0.5, f0=10, por=0)
                di = ell(g, cx, 5.05, 0.45, 0.32)
                Lr = over(Lr, soft(di, 0.3), alb=np.array([0.32, 0.06, 0.04]), h=-6.0 + 1.5 * dome(di), r=0.12, f0=14)
            Lr = over(Lr, sst(0.1, 0.0, np.abs(g['t'] - 8.4)) * (np.abs(g['s'] - 4) < 2.0), alb=np.array([0.05, 0.05, 0.05]), hadd=-3.0)
        if f in ('top', 'back'): Lr = seam_rivets(Lr, g, xs=(4.0,))
        return Lr
    def nose(g): return iron(g, 42, 0.15)
    def body(g):
        Lr = iron(g, 43, 0.25); f = g['face']
        if f in ('front', 'back'): Lr = seam_rivets(Lr, g, xs=(9.0,), ys=(5.0,))
        if f in ('left', 'right'): Lr = seam_rivets(Lr, g, ys=(5.0,))
        return vines(g, Lr, 431, 1.2 if f != 'bottom' else 0)
    def waist(g): return iron(g, 44, 0.35)
    def arm(g):
        Lr = iron(g, 45, 0.25); f = g['face']
        if g['p'] is not None:
            Lr = seam_rivets(Lr, g, ys=(3.0, 15.0), pitch=1.4)
            hand = g['Y'] > 25.5
            if f in ('front', 'back'): Lr = over(Lr, hand * sst(0.43, 0.48, np.abs(((g['s'] / (g['w'] / 4)) % 1) - 0.5)), alb=Lr['alb'] * 0.35, hadd=-2.0)
            Lr = over(Lr, sst(25.3, 25.6, g['Y']) * sst(25.9, 25.6, g['Y']), alb=Lr['alb'] * 0.35, hadd=-1.5)
        return vines(g, Lr, 451, 0.8) if g['face'] != 'bottom' else Lr
    def leg(g):
        Lr = iron(g, 46, 0.25)
        if g['p'] is not None: Lr = seam_rivets(Lr, g, ys=(7.0,), pitch=1.3)
        return Lr
    at.box(0, 0, 8, 10, 8, head); at.box(24, 0, 2, 4, 2, nose)
    at.box(0, 40, 18, 12, 11, body); at.box(0, 70, 9, 5, 6, waist)
    at.box(60, 21, 4, 30, 6, arm); at.box(60, 58, 4, 30, 6, arm)
    at.box(37, 0, 6, 16, 5, leg); at.box(60, 0, 6, 16, 5, leg)
    at.save('iron_golem/iron_golem')
    # crack overlays (low / medium / high) - alpha only, drawn over the same layout
    for k, (name, thr, cover) in enumerate((('low', 0.045, 0.8), ('medium', 0.07, 0.2), ('high', 0.1, -0.6))):
        cr = Atlas(128, 128, 32)
        def crack(g, thr=thr, cover=cover, k=k):
            A, B = g['A'], g['B']
            line = sst(thr, 0.0, np.abs(noise(201, 30, A, B) + 0.3 * noise(202, 8, A, B))) * sst(cover, cover + 0.6, noise(203, 90, A, B))
            line = np.maximum(line, sst(thr, 0.0, np.abs(noise(204, 14, A, B))) * sst(cover + 0.8, cover + 1.4, noise(205, 60, A, B)))
            return L(g['s'].shape, np.array([0.06, 0.055, 0.05]), a=(line > 0.4).astype(np.float32))
        for bx in ((0, 0, 8, 10, 8), (24, 0, 2, 4, 2), (0, 40, 18, 12, 11), (0, 70, 9, 5, 6), (60, 21, 4, 30, 6), (60, 58, 4, 30, 6), (37, 0, 6, 16, 5), (60, 0, 6, 16, 5)):
            cr.box(*bx, crack)
        cr.save(f'iron_golem/iron_golem_crackiness_{name}', pbr=False)

if __name__ == '__main__':
    {'zombie': zombie, 'skeleton': skeleton, 'sheep': sheep, 'golem': golem}[MOB]()
