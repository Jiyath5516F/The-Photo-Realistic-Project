"""Photoreal ores and storage blocks (labPBR 1.3). Everything is seamless: random fields are periodic (FFT),
crystals and nodules wrap across the block edges. Resolution from VN (scanlib).
Mineral F0 (linear reflectance x 255): quartz 12, calcite 14, lazurite 10, malachite 22, coal (vitrain) 18,
diamond 44 (n 2.42), cinnabar 61 (n 2.9), hematite 64 (n 3.0); gold / copper / pyrite / steel are metals (255, albedo = F0).
Usage: python3 ores2.py OUT ores|storage [names...]"""
import sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scanlib import *
OUT, GROUP = sys.argv[1], sys.argv[2]; ONLY = set(sys.argv[3:])
yy, xx = (np.mgrid[0:N, 0:N].astype(np.float32) + 0.5)
GOLD = np.array([1.0, 0.86, 0.57]); COPPER = np.array([0.98, 0.82, 0.75]); STEEL = np.array([0.77, 0.78, 0.78]); PYRITE = np.array([0.86, 0.78, 0.52])

# ------------------------------------------------------------------ periodic fields
_fq = None
def pf(seed, feat_mm, ax=1.0, ay=1.0, ang=0.0):
    """Seamless gaussian-filtered noise (std 1). feat_mm: feature size; ax/ay stretch; ang: rotation (rad)."""
    global _fq
    if _fq is None: _fq = (np.fft.fftfreq(N)[None, :].astype(np.float32), np.fft.fftfreq(N)[:, None].astype(np.float32))
    fx, fy = _fq; c, s = np.cos(ang), np.sin(ang); u = fx * c + fy * s; v = -fx * s + fy * c
    fpx = feat_mm / MMP
    g = np.exp(-0.5 * ((u * fpx * ax * 2 * np.pi) ** 2 + (v * fpx * ay * 2 * np.pi) ** 2)).astype(np.float32)
    w = np.random.default_rng(seed).standard_normal((N, N)).astype(np.float32)
    z = np.real(np.fft.ifft2(np.fft.fft2(w) * g)).astype(np.float32); return (z - z.mean()) / (z.std() + 1e-9)
def tdist(cx, cy):                                                   # toroidal offsets (px) from a point
    return (xx - cx + N / 2) % N - N / 2, (yy - cy + N / 2) % N - N / 2
def voronoi(cell_mm, seed, jitter=1.0):
    rng = np.random.default_rng(seed); cell = cell_mm / MMP; k = max(4, int((N / cell) ** 2))
    pts = rng.random((k, 2)) * N
    tiles = np.concatenate([pts + np.array([dx, dy]) * N for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    d, i = cKDTree(tiles).query(np.stack([xx.ravel(), yy.ravel()], -1), k=2, workers=4)
    lab = (i[:, 0] % k).reshape(N, N); edge = ((d[:, 1] - d[:, 0]) * MMP).reshape(N, N).astype(np.float32)
    own = tiles[i[:, 0]].reshape(N, N, 2).astype(np.float32); d0 = (d[:, 0] * MMP).reshape(N, N).astype(np.float32)
    return lab, edge, own, d0, k
def scan_tiled(name, size_mm, maps=('Diffuse', 'Rough', 'Displacement', 'AO')):
    """Scan resampled so it repeats an integer number of times per block (keeps the block seamless)."""
    T = load(name); reps = 2 ** max(0, int(round(np.log2(1000.0 / size_mm)))); n = N // reps      # power of 2: divides N exactly
    T = resize(T, n); return np.tile(T, (reps, reps, 1))[:N, :N]
def dark_scan_detail(T):
    lum = T[..., :3].mean(-1); return lum / np.maximum(ndi.gaussian_filter(lum, 8 * K, mode='wrap'), 1e-3)

# ------------------------------------------------------------------ hosts
def stone_host():
    T = tile(load('rock_01'), 0, 0, 4096)
    return dict(alb=desat(T[..., :3], 0.35) * 1.05, h=height_mm(T[..., 4], 6.0), r=T[..., 3].copy(), ao=T[..., 5].copy())
def deep_host():
    T = tile(load('dark_rock'), 0, 0, 4096)
    return dict(alb=desat(T[..., :3], 0.25) * np.array([0.95, 0.98, 1.04]) * 1.15, h=height_mm(T[..., 4], 10.0, 150), r=T[..., 3].copy(), ao=T[..., 5].copy())

class M:
    """Material stack over a host rock."""
    def __init__(s, host):
        s.alb, s.h, s.r, s.ao = host['alb'].copy(), host['h'].copy(), host['r'].copy(), host['ao'].copy()
        s.f0 = np.full((N, N), 11.0, np.float32); s.por = np.full((N, N), 8.0, np.float32); s.sss = np.zeros((N, N), np.float32); s.em = np.zeros((N, N), np.float32)
    def stain(s, m, col, k):                                           # alteration halo: tints the host, keeps its texture
        m = np.clip(m, 0, 1)[..., None] * k; lum = s.alb.mean(-1, keepdims=True)
        s.alb = s.alb * (1 - m) + (lum / max(float(np.mean(col)), 1e-3) * np.asarray(col)) * m
    def put(s, m, alb, h=None, r=None, f0=None, por=0.0, sss=0.0, em=None, hadd=None, ao=None):
        m = np.clip(m, 0, 1); hard = m > 0.5
        s.alb = s.alb * (1 - m[..., None]) + np.asarray(alb) * m[..., None]
        if h is not None: s.h = s.h * (1 - m) + h * m
        if hadd is not None: s.h = s.h + hadd * m
        if r is not None: s.r = s.r * (1 - m) + r * m
        if ao is not None: s.ao = s.ao * (1 - m) + ao * m
        if f0 is not None: s.f0 = np.where(hard, f0, s.f0)
        s.por = np.where(hard, por, s.por); s.sss = np.where(hard, sss, s.sss)
        if em is not None: s.em = np.maximum(s.em, em * m)
    def save(s, name):
        m = finish(np.clip(s.alb, 0, 1), s.h, np.clip(s.r, 0.02, 1), s.ao, f0=s.f0, por=s.por, sss=s.sss)
        m['emis'] = s.em if s.em.max() > 0 else None; save(m, OUT, name)

def clustered(seed, cover):
    """Where ore occurs: a few lumpy zones covering roughly `cover` of the block."""
    z = pf(seed, 110) + 0.45 * pf(seed + 1, 35); return sst(np.quantile(z, 1 - cover), np.quantile(z, 1 - cover * 0.55), z)

# ------------------------------------------------------------------ crystals (true planar facets)
def crystal_finish(M_, cov, colr, hcr, rough, f0, sss, edge_t, rng):
    sd = int(rng.integers(1e6))
    bury = sst(-0.35, 0.35, pf(sd, 7) + 0.4 * pf(sd + 1, 2.5))           # rock still covers parts of the rim
    cov = cov * np.where(edge_t > 0.55, bury, 1.0)
    frost = sst(0.3, 1.3, pf(sd + 2, 9)) * 0.8                            # frosted, etched patches on raw crystal faces
    inner = 0.72 + 0.55 * sst(-1.2, 1.2, pf(sd + 3, 3.5))                 # internal reflections / refraction
    feather = sst(0.06, 0.0, np.abs(pf(sd + 4, 6))) * 0.5                 # healed fractures ("feathers")
    colr = colr * inner[..., None] * (1 - 0.15 * frost[..., None]) + feather[..., None] * 0.35
    ring = sst(0.0, 0.6, ndi.gaussian_filter(cov, 4 * K, mode='wrap')) * (1 - cov)
    M_.alb = M_.alb * (1 - 0.45 * ring[..., None]); M_.h = M_.h - 0.8 * ring
    M_.put(cov, np.clip(colr, 0, 1), h=hcr, r=rough + 0.3 * frost, f0=f0, por=0, sss=sss, ao=1.0)
def octahedron(M_, cx, cy, size_mm, ang, col, rough, f0, rng, sss=0.0):
    dx, dy = tdist(cx, cy); c, s_ = np.cos(ang), np.sin(ang)
    u = (dx * c + dy * s_) * MMP; v = (-dx * s_ + dy * c) * MMP; a = size_mm / 2; b = a * rng.uniform(0.75, 1.0)
    L1 = np.abs(u) / a + np.abs(v) / b                                  # 4 planar facets meeting at the apex
    if rng.random() < 0.5:                                               # truncated: flat table on top
        L1 = np.maximum(L1, rng.uniform(0.25, 0.45))
    cov = sst(1.0, 0.96, L1)
    if not cov.any(): return
    base = M_.h.copy(); H = a * 0.55
    facet = np.sign(u) * 2 + np.sign(v)                                  # facet id -> slight tone change per face
    tone = 1 + 0.07 * np.sin(facet * 2.3 + ang)
    incl = sst(1.8, 2.4, pf(int(rng.integers(1e6)), 2.0)) * 0.35         # dark inclusions inside the crystal
    colr = np.asarray(col)[None, None, :] * tone[..., None] * (1 - incl[..., None])
    ring = sst(1.25, 1.0, L1) * (1 - cov)
    M_.stain(ring, (0.30, 0.33, 0.38), 0.5)
    hcr = np.maximum(base, base[cov > 0.5].mean() if (cov > 0.5).any() else 0) + H * np.clip(1 - L1, 0, 1) + 0.5
    crystal_finish(M_, cov, colr, hcr, rough, f0, sss, L1, rng)
def hex_prism(M_, cx, cy, length_mm, width_mm, ang, col, rough, f0, rng, sss=0.0):
    dx, dy = tdist(cx, cy); c, s_ = np.cos(ang), np.sin(ang)
    u = (dx * c + dy * s_) * MMP; v = (-dx * s_ + dy * c) * MMP; hl, hw = length_mm / 2, width_mm / 2
    end = hl - np.abs(u); side = hw - np.abs(v)
    cov = sst(0, 0.25, np.minimum(end, side))
    if not cov.any(): return
    roof = np.minimum(hw * 0.6, 1.2 * side)                              # flat top face + two sloped prism faces
    tip = np.minimum(roof, 0.9 * end)                                    # pyramidal termination
    base = M_.h[cov > 0.5].mean() if (cov > 0.5).any() else 0.0
    face = np.where(side > hw * 0.5, 0, np.sign(v))
    tone = 1 + 0.10 * face * np.sin(ang * 3 + 1) + 0.06 * sst(0.2, 0.0, end / max(hl, 1e-3))
    stri = 1 + 0.04 * np.sin(u / 0.6)                                    # growth striations along the c-axis
    jard = sst(1.4, 2.2, pf(int(rng.integers(1e6)), 1.5, 1.0, 0.3, ang)) * 0.3
    colr = np.asarray(col)[None, None, :] * (tone * stri)[..., None] * (1 - jard[..., None])
    grad = 1 + 0.25 * np.clip(u / max(hl, 1e-3), -1, 1) * rng.choice([-1, 1])   # colour zoning along the crystal
    crystal_finish(M_, cov, colr * grad[..., None], base + 1.0 + tip, rough, f0, sss, 1 - np.minimum(end / max(hl, 1e-3), side / max(hw, 1e-3)) * 2, rng)

# ------------------------------------------------------------------ ores
def ore_coal(M_, sd):
    zone = clustered(sd, 0.34)
    lens = pf(sd + 2, 32, 1.0, 0.4, 0.25) + 0.45 * pf(sd + 3, 9)        # coal lenses along the bedding
    cm = sst(0.45, 0.75, lens) * zone
    lab, edge, own, d0, k = voronoi(9, sd + 4)                            # conchoidal fracture facets
    rng = np.random.default_rng(sd); tilt = rng.normal(0, 0.18, (k, 2))
    facet = (tilt[lab, 0] * ((xx - own[..., 0] + N / 2) % N - N / 2) + tilt[lab, 1] * ((yy - own[..., 1] + N / 2) % N - N / 2)) * MMP
    band = 0.5 + 0.5 * np.sin(((xx * np.sin(0.25) - yy * np.cos(0.25)) * MMP) * 2 * np.pi / 2.2 + 2 * pf(sd + 5, 15))
    vitrain = sst(0.55, 0.75, band)
    col = np.array([0.028, 0.027, 0.03]) * (1 + 0.9 * vitrain[..., None]) * (1 + 0.25 * np.sin(lab * 3.1)[..., None])
    M_.stain(sst(0.0, 0.5, ndi.gaussian_filter(cm, 10 * K, mode='wrap')) * (1 - cm), (0.18, 0.18, 0.19), 0.45)
    M_.put(cm, col, h=M_.h - 0.4 + 0.9 * np.clip(facet, -1.5, 1.5) - 0.6 * (edge < 0.25 * K), r=0.42 - 0.30 * vitrain, f0=np.where(vitrain > 0.5, 18, 12), por=2)
def ore_iron(M_, sd):
    zone = clustered(sd, 0.32)
    nod = pf(sd + 2, 16) + 0.5 * pf(sd + 3, 5)
    nm = sst(0.6, 1.0, nod) * zone
    R = scan_tiled('rust_coarse_01', 330)
    lim = R[..., :3] * np.array([1.05, 0.92, 0.80])                        # real rust (limonite / goethite)
    hem = sst(2.0, 2.6, pf(sd + 4, 1.5)) * nm                               # specular hematite specks
    halo = sst(0.0, 0.7, ndi.gaussian_filter(nm, 14 * K, mode='wrap'))
    drip = sst(0.3, 1.5, pf(sd + 5, 6, 1.0, 0.12, np.pi / 2)) * sst(0.05, 0.4, ndi.gaussian_filter(np.roll(nm, int(30 * K), 0), (40 * K, 4 * K), mode='wrap'))
    M_.stain(np.maximum(halo * (1 - nm), drip * 0.6), (0.62, 0.40, 0.24), 0.6)
    M_.put(nm, lim, h=M_.h + 0.8 + 0.5 * R[..., 4] * 4, r=np.clip(R[..., 3], 0.7, 1), f0=11, por=22)
    M_.put(hem, np.array([0.33, 0.31, 0.31]), r=0.3, f0=64, por=0, hadd=0.2)
def ore_copper(M_, sd, rng):
    zone = clustered(sd, 0.32)
    lab, edge, own, d0, k = voronoi(6, sd + 2)                            # botryoidal malachite bubbles
    mm = sst(0.5, 0.85, pf(sd + 3, 14) + 0.3 * pf(sd + 4, 4)) * zone
    bands = 0.5 + 0.5 * np.sin(d0 * 2 * np.pi / 0.9 + np.sin(lab * 1.7) * 3)
    mal = np.array([0.06, 0.30, 0.16]) * (1 - bands[..., None]) + np.array([0.20, 0.50, 0.30]) * bands[..., None]
    azu = sst(1.2, 1.6, pf(sd + 5, 8)) * mm
    dome = np.sqrt(np.clip(1 - (d0 / (3.2)) ** 2, 0, 1)) * 1.0
    M_.stain(sst(0.0, 0.6, ndi.gaussian_filter(mm, 12 * K, mode='wrap')) * (1 - mm), (0.36, 0.50, 0.42), 0.45)
    M_.put(mm, mal, h=M_.h + 0.5 + dome, r=0.32, f0=22, por=4)
    M_.put(azu * 0.9, np.array([0.07, 0.17, 0.48]) * (0.8 + 0.4 * bands[..., None]), r=0.35, f0=20, por=4)
    cpy = sst(1.9, 2.4, pf(sd + 6, 2.0)) * zone                           # brassy chalcopyrite / native copper grains
    M_.put(cpy, np.where(rng.random() < 0.5, 1, 1) * np.array([0.80, 0.62, 0.38]), r=0.28, f0=255, por=0, hadd=0.3)
def ore_gold(M_, sd):
    q = np.abs(pf(sd + 2, 260, 1.0, 0.55, 0.6) + 0.12 * pf(sd + 3, 25))     # one or two main quartz veins
    qm = np.maximum(sst(0.09, 0.05, q), sst(0.03, 0.015, np.abs(pf(sd + 4, 45))) * sst(0.8, 1.4, pf(sd + 5, 90)))
    Q = scan_tiled('marble_rock_01', 500)
    qc = np.array([0.80, 0.79, 0.75]) * np.clip(dark_scan_detail(Q), 0.85, 1.12)[..., None]
    rim = sst(0.0, 0.5, ndi.gaussian_filter(qm, 6 * K, mode='wrap')) * (1 - qm)
    M_.stain(rim, (0.60, 0.48, 0.33), 0.5)                                # iron-stained contact
    M_.put(qm, qc, h=M_.h + 0.6, r=0.32, f0=12, por=2, sss=0.35)
    au = sst(1.2, 1.7, pf(sd + 6, 2.6) + 0.5 * pf(sd + 7, 0.8)) * qm      # native gold: flakes and wires in the quartz
    nug = sst(1.7, 2.2, pf(sd + 8, 6)) * qm
    M_.put(np.maximum(au, nug), GOLD * np.clip(0.9 + 0.1 * pf(sd + 9, 1.0), 0.75, 1.05)[..., None], r=0.22, f0=255, por=0, hadd=0.35 + 0.5 * nug)
def ore_redstone(M_, sd):
    zone = clustered(sd, 0.32)
    lab, edge, own, d0, k = voronoi(3.5, sd + 2)
    rng = np.random.default_rng(sd); tilt = rng.normal(0, 0.35, (k, 2))
    facet = (tilt[lab, 0] * ((xx - own[..., 0] + N / 2) % N - N / 2) + tilt[lab, 1] * ((yy - own[..., 1] + N / 2) % N - N / 2)) * MMP
    cm = sst(0.5, 0.85, pf(sd + 3, 11) + 0.4 * pf(sd + 4, 3)) * zone
    tone = rng.uniform(0.75, 1.15, k)[lab]
    col = np.array([0.70, 0.03, 0.018]) * tone[..., None]
    M_.stain(sst(0.0, 0.6, ndi.gaussian_filter(cm, 10 * K, mode='wrap')) * (1 - cm), (0.55, 0.30, 0.27), 0.45)
    M_.put(cm, col, h=M_.h + 0.7 + np.clip(facet, -0.8, 0.8) - 0.3 * (edge < 0.15 * K), r=0.6, f0=40, por=0,
           em=np.clip(0.06 + 0.12 * sst(0.4, 1.5, edge), 0, 0.2))
def ore_lapis(M_, sd):
    zone = clustered(sd, 0.32)
    lm = sst(0.45, 0.8, pf(sd + 2, 16) + 0.35 * pf(sd + 3, 4)) * zone
    gran = pf(sd + 4, 0.9); mott = pf(sd + 5, 6)
    col = np.array([0.09, 0.16, 0.50]) * (1 + 0.18 * gran[..., None] + 0.12 * mott[..., None])
    cal = sst(0.05, 0.02, np.abs(pf(sd + 6, 12))) * lm                    # white calcite veinlets
    pyr = sst(2.0, 2.5, pf(sd + 7, 1.1)) * lm                              # brassy pyrite specks
    M_.stain(sst(0.0, 0.5, ndi.gaussian_filter(lm, 8 * K, mode='wrap')) * (1 - lm), (0.38, 0.42, 0.52), 0.35)
    M_.put(lm, col, h=M_.h + 0.4 + 0.15 * gran, r=0.55, f0=10, por=3)
    M_.put(cal, np.array([0.84, 0.84, 0.80]), r=0.35, f0=14, por=2, sss=0.25)
    M_.put(pyr, PYRITE, r=0.25, f0=255, por=0, hadd=0.2)
def ore_diamond(M_, sd):
    rng = np.random.default_rng(sd)
    kimb = clustered(sd, 0.3)
    M_.stain(kimb * 0.8, (0.33, 0.37, 0.42), 0.15)                        # bluish kimberlite-stained zone
    zx, zy = np.nonzero(kimb[::N // 32, ::N // 32] > 0.5)
    step = N // 32
    for i in range(int(rng.integers(7, 11))):
        j = int(rng.integers(len(zx))) if len(zx) else 0
        cx, cy = (zy[j] * step if len(zx) else rng.uniform(0, N)), (zx[j] * step if len(zx) else rng.uniform(0, N))
        size = rng.uniform(60, 105) if i < 4 else rng.uniform(18, 32)
        octahedron(M_, cx, cy, size, rng.uniform(0, np.pi), np.array([0.46, 0.84, 0.88]) * rng.uniform(0.92, 1.05), 0.03, 44, rng, sss=0.2)
def ore_emerald(M_, sd):
    rng = np.random.default_rng(sd); pre = M_.sss.copy()

    zone = clustered(sd + 50, 0.3); zx, zy = np.nonzero(zone[::N // 32, ::N // 32] > 0.5); step = N // 32
    for i in range(int(rng.integers(6, 10))):
        j = int(rng.integers(len(zx))) if len(zx) else 0
        cx, cy = (zy[j] * step if len(zx) else rng.uniform(0, N)), (zx[j] * step if len(zx) else rng.uniform(0, N))
        big = i < 4
        hex_prism(M_, cx, cy, rng.uniform(70, 120) if big else rng.uniform(25, 45), rng.uniform(18, 28) if big else rng.uniform(8, 13), rng.uniform(0, np.pi), np.array([0.04, 0.55, 0.24]) * rng.uniform(0.85, 1.1), 0.05, 13, rng, sss=0.4)

def calcite_rims(M_, pre):
    cr = (M_.sss > 0.35) & (pre < 0.35)                                    # emerald grows in calcite: white rim round each crystal
    rim = sst(0.03, 0.3, ndi.gaussian_filter(cr.astype(np.float32), 9 * K, mode='wrap')) * sst(-1.0, 0.3, pf(4242, 4)) * (~cr)
    M_.put(rim * 0.9, np.array([0.72, 0.71, 0.66]) * (0.92 + 0.08 * pf(4243, 1.5))[..., None], r=0.4, f0=14, por=2, sss=0.25, hadd=0.4)
ORES = ['coal', 'iron', 'copper', 'gold', 'redstone', 'lapis', 'diamond', 'emerald']
def build_ores():
    hosts = {'': stone_host(), 'deepslate_': deep_host()}
    for hi, (pre, host) in enumerate(hosts.items()):
        for k, o in enumerate(ORES):
            name = f'{pre}{o}_ore'
            if ONLY and name not in ONLY: continue
            sd = 1000 + 100 * k + 7 * hi; M_ = M(host); rng = np.random.default_rng(sd)
            {'coal': lambda: ore_coal(M_, sd), 'iron': lambda: ore_iron(M_, sd), 'copper': lambda: ore_copper(M_, sd, rng),
             'gold': lambda: ore_gold(M_, sd), 'redstone': lambda: ore_redstone(M_, sd), 'lapis': lambda: ore_lapis(M_, sd),
             'diamond': lambda: ore_diamond(M_, sd), 'emerald': lambda: (ore_emerald(M_, sd), calcite_rims(M_, np.zeros((N, N))))}[o]()
            M_.save(name)

# ------------------------------------------------------------------ storage blocks
def bevel(depth_mm=2.5, width_mm=7.0):
    d = np.minimum(np.minimum(xx, N - xx), np.minimum(yy, N - yy)) * MMP
    t = np.clip(d / width_mm, 0, 1); return -depth_mm * (1 - np.sqrt(1 - (1 - t) ** 2))
def metal_block(name, col, rough0, sd, oxide_col=None, scan='metal_plate_02'):
    T = tile(load(scan), 0, 0, 4096); det = np.clip(dark_scan_detail(T), 0.85, 1.15)
    brush = pf(sd, 30, 1.0, 0.02, 0.0)                                      # long rolling / brushing marks
    scr = sst(1.6, 2.6, pf(sd + 1, 3, 1.0, 0.06, 0.7)) + sst(1.8, 2.8, pf(sd + 2, 3, 1.0, 0.06, -1.1))
    blot = pf(sd + 3, 60)
    alb = np.asarray(col) * (1 + 0.02 * brush[..., None] + 0.03 * blot[..., None])
    r = rough0 + 0.05 * brush + 0.12 * np.clip(scr, 0, 1) + 0.06 * sst(0.5, 2, blot)
    f0 = np.full((N, N), 255.0)
    if oxide_col is not None:                                               # thin tarnish/oxide where the scan is dark
        ox = sst(1.4, 2.4, pf(sd + 7, 12) + 0.5 * blot) * 0.8
        alb = alb * (1 - ox[..., None] * 0.6) + np.asarray(oxide_col) * ox[..., None] * 0.6; r = r + 0.25 * ox
        f0 = np.where(ox > 0.6, 11, 255)
    h = bevel() + 0.06 * brush - 0.12 * np.clip(scr, 0, 1)
    save(finish(np.clip(alb, 0, 1), h, np.clip(r, 0.05, 1), np.ones((N, N)), f0=f0, por=0), OUT, name)
def gem_aggregate(name, sd, kind, col, f0, rough, sss):
    lab, edge, own, d0, k = voronoi(95 if kind == 'oct' else 70, sd)
    rng = np.random.default_rng(sd)
    dx = ((xx - own[..., 0] + N / 2) % N - N / 2) * MMP; dy = ((yy - own[..., 1] + N / 2) % N - N / 2) * MMP
    ang = rng.uniform(0, np.pi, k)[lab]; c, s_ = np.cos(ang), np.sin(ang); u = dx * c + dy * s_; v = -dx * s_ + dy * c
    if kind == 'oct':
        L1 = np.abs(u) + np.abs(v) * rng.uniform(1.0, 1.4, k)[lab]; h = 10 - 0.55 * L1
        face = np.sign(u) * 2 + np.sign(v)
    else:
        h = 8 - 0.9 * np.abs(v) - 0.12 * np.abs(u); face = np.sign(v)
    h = np.maximum(h, 0) - 5.0 * sst(1.2 * K, 0.0, edge)
    tone = rng.uniform(0.85, 1.12, k)[lab] * (1 + 0.08 * np.sin(face * 2.1 + ang))
    inner = 0.86 + 0.28 * sst(-1.5, 1.5, pf(sd + 1, 22))
    feather = sst(0.05, 0.0, np.abs(pf(sd + 3, 10))) * 0.35
    alb = np.asarray(col) * (tone * inner)[..., None] + feather[..., None] * 0.3
    gap = edge < 1.2 * K
    alb = alb * (1 - 0.8 * sst(2.5 * K, 0.0, edge))[..., None]
    save(finish(np.clip(alb, 0, 1), h, np.where(gap, 0.6, rough), np.ones((N, N)), f0=np.where(gap, 11, f0), por=0, sss=np.where(gap, 0, sss)), OUT, name)
def raw_block(name, sd, kind):
    lab, edge, own, d0, k = voronoi(70, sd); rng = np.random.default_rng(sd)
    rad = 0.5 * np.sqrt((1000 / (70)) ** -2 * 1e6) if False else 38
    dome = np.sqrt(np.clip(1 - (d0 / rad) ** 2, 0, 1)) * 14 + 3 * pf(sd + 1, 8)
    crev = sst(3.0 * K, 0.0, edge)
    R = scan_tiled('rust_coarse_01', 330)
    if kind == 'iron':
        alb = R[..., :3] * np.array([1.0, 0.86, 0.74]) * (1 + 0.1 * pf(sd + 2, 20)[..., None]); r = np.clip(R[..., 3], 0.7, 1); f0 = np.full((N, N), 11.0); por = 20
        hem = sst(1.9, 2.4, pf(sd + 3, 2)); alb = alb * (1 - hem[..., None]) + np.array([0.33, 0.31, 0.31]) * hem[..., None]; f0 = np.where(hem > 0.5, 64, f0); r = np.where(hem > 0.5, 0.3, r)
    elif kind == 'gold':
        dirt = np.clip(sst(0.2, 1.8, pf(sd + 2, 6)) * 0.7 + 0.6 * crev, 0, 0.9)
        alb = GOLD * (0.85 + 0.15 * pf(sd + 4, 3)[..., None]).clip(0.6, 1.1); alb = alb * (1 - dirt[..., None]) + R[..., :3] * 0.6 * dirt[..., None]
        r = 0.38 + 0.4 * dirt; f0 = np.where(dirt > 0.45, 11, 255.0); por = 0
    else:
        pat = sst(0.6, 1.6, pf(sd + 2, 7)) * 0.9
        alb = COPPER * 0.85 * (1 - pat[..., None]) + np.array([0.24, 0.52, 0.42]) * pat[..., None]
        r = 0.35 + 0.45 * pat; f0 = np.where(pat > 0.5, 20, 255.0); por = np.where(pat > 0.5, 10, 0)
    alb = alb * (1 - 0.7 * crev[..., None]); h = dome * (1 - crev) - 4 * crev + 0.6 * R[..., 4]
    save(finish(np.clip(alb, 0, 1), h, np.clip(r, 0.05, 1), np.ones((N, N)), f0=f0, por=por), OUT, name)
def lapis_block():
    sd = 77; gran = pf(sd, 1.2); mott = pf(sd + 1, 20) + 0.4 * pf(sd + 2, 5)
    alb = np.array([0.08, 0.15, 0.48]) * (1 + 0.15 * gran[..., None] + 0.15 * mott[..., None])
    cal = sst(1.0, 2.0, pf(sd + 3, 45, 1.0, 0.4, 0.4) + 0.4 * pf(sd + 4, 6)) * 0.85
    cal = np.maximum(cal, sst(0.035, 0.012, np.abs(pf(sd + 5, 70) + 0.2 * pf(sd + 8, 8))) * sst(0.0, 1.0, pf(sd + 9, 120)) * 0.7)
    pyr = sst(2.1, 2.6, pf(sd + 6, 1.0))
    alb = alb * (1 - cal[..., None]) + np.array([0.80, 0.80, 0.78]) * cal[..., None]
    alb = alb * (1 - pyr[..., None]) + PYRITE * pyr[..., None]
    h = bevel(1.5, 5) + 0.05 * gran - 0.15 * pyr * 0
    save(finish(np.clip(alb, 0, 1), h, np.where(pyr > 0.5, 0.2, 0.12 + 0.03 * gran), np.ones((N, N)),
                f0=np.where(pyr > 0.5, 255, np.where(cal > 0.5, 14, 10)), por=0), OUT, 'lapis_block')
def redstone_block():
    lab, edge, own, d0, k = voronoi(11, 88); rng = np.random.default_rng(88); tilt = rng.normal(0, 0.3, (k, 2))
    facet = (tilt[lab, 0] * ((xx - own[..., 0] + N / 2) % N - N / 2) + tilt[lab, 1] * ((yy - own[..., 1] + N / 2) % N - N / 2)) * MMP
    tone = rng.uniform(0.75, 1.15, k)[lab]; gap = edge < 0.5 * K
    alb = np.where(gap[..., None], np.array([0.12, 0.01, 0.01]), np.array([0.70, 0.03, 0.02]) * tone[..., None] * (1 + 0.05 * pf(89, 1.0))[..., None])
    save(finish(np.clip(alb, 0, 1), 2 + np.clip(facet, -2, 2) - 1.5 * gap, np.where(gap, 0.7, 0.55), np.ones((N, N)), f0=np.where(gap, 11, 40), por=0), OUT, 'redstone_block')

def build_storage():
    jobs = {'iron_block': lambda: metal_block('iron_block', STEEL, 0.32, 11, oxide_col=(0.25, 0.24, 0.23)),
            'gold_block': lambda: metal_block('gold_block', GOLD, 0.14, 12),
            'copper_block': lambda: metal_block('copper_block', COPPER * 0.92, 0.22, 13, oxide_col=(0.45, 0.26, 0.18)),
            'diamond_block': lambda: gem_aggregate('diamond_block', 21, 'oct', (0.62, 0.88, 0.90), 44, 0.02, 0.25),
            'emerald_block': lambda: gem_aggregate('emerald_block', 22, 'hex', (0.07, 0.50, 0.24), 13, 0.04, 0.45),
            'lapis_block': lapis_block, 'redstone_block': redstone_block,
            'raw_iron_block': lambda: raw_block('raw_iron_block', 31, 'iron'), 'raw_gold_block': lambda: raw_block('raw_gold_block', 32, 'gold'),
            'raw_copper_block': lambda: raw_block('raw_copper_block', 33, 'copper')}
    for name, f in jobs.items():
        if ONLY and name not in ONLY: continue
        f()

{'ores': build_ores, 'storage': build_storage}[GROUP]()
