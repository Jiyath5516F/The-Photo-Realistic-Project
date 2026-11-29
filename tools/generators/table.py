"""Crafting table (labPBR): 4 distinct sides + top, 5 variations. Units: mm, y down, block = 1000 mm."""
import numpy as np
from scipy import ndimage as ndi
from common import *
TS = 1.35          # tools drawn 1.35x life size so they read at 512x

# ================================================================== materials (return dict rgb, rough, f0, por, hd, ao)
def mat_steel(rng, rust=0.25):
    rs = scan_at_scale('rust_coarse_01', 2200, crop_px=1200); ou, ov = rng.uniform(0, 2000, 2)
    n1, n2 = noise_tex(11, 1024, 2.0), noise_tex(12, 1024, 1.0)
    def f(u, v, d, cov):
        br = sample_wrap(n1, u * PXMM * 0.9 + 300, v * PXMM * 0.03)[..., 0]          # brushing along the blade
        sc = sample_wrap(n2, (u + 0.35 * v) * PXMM * 1.2, (v - 0.35 * u) * PXMM * 0.05)[..., 0]
        rgb = STEEL_SRGB * (1 + 0.012 * br[..., None] - 0.025 * sst(1.6, 2.6, sc)[..., None])
        rough = 0.28 + 0.03 * br + 0.10 * sst(1.4, 2.6, sc)
        R_ = sample_wrap(rs, u * PXMM + ou, v * PXMM + ov)
        lowr = sample_wrap(noise_tex(13, 1024, 6.0), u * PXMM * 1.6 + ou, v * PXMM * 1.6 + ov)[..., 0]
        rm = sst(2.3 - rust * 2.0, 2.8 - rust * 2.0, lowr + 1.3 * (1 - np.clip(d / 2.0, 0, 1)))  # small spots, mostly at edges
        rgb = rgb * (1 - rm[..., None]) + R_[..., :3] * rm[..., None]
        rough = rough * (1 - rm) + np.clip(R_[..., 3], 0.6, 1) * rm
        f0 = np.where(rm > 0.5, 12.0, 255.0)
        return dict(rgb=rgb, rough=rough, f0=f0, por=np.where(rm > 0.5, 6.0, 0.0), hd=0.25 * rm * R_[..., 4], ao=1.0)
    return f

def mat_enamel(rng):          # japanned (black-lacquered) forged handles, worn to steel on edges
    st = mat_steel(rng, 0.1); n = noise_tex(21, 1024, 6.0)
    def f(u, v, d, cov):
        nz = sample_wrap(n, u * PXMM, v * PXMM)[..., 0]
        rgb = np.broadcast_to(np.array([0.115, 0.105, 0.095]), u.shape + (3,)) * (1 + 0.08 * nz[..., None])
        rough = 0.36 + 0.06 * nz
        wear = sst(0.6, 0.95, (1 - np.clip(d / 1.0, 0, 1)) + 0.12 * nz)                 # worn through only on edges
        S = st(u, v, d, cov)
        rgb = rgb * (1 - wear[..., None]) + S['rgb'] * wear[..., None]
        return dict(rgb=rgb, rough=rough * (1 - wear) + S['rough'] * wear, f0=np.where(wear > 0.5, S['f0'], 10.0),
                    por=np.zeros_like(u), hd=0.0, ao=1.0)
    return f

def mat_brass(rng):
    n = noise_tex(31, 1024, 5.0)
    def f(u, v, d, cov):
        nz = sample_wrap(n, u * PXMM * 2, v * PXMM * 2)[..., 0]
        tarn = sst(-0.4, 1.4, nz) * 0.45
        rgb = BRASS_SRGB * (1 - tarn[..., None] * np.array([0.45, 0.5, 0.6]))
        return dict(rgb=rgb, rough=0.3 + 0.2 * tarn, f0=np.full(u.shape, 255.0), por=np.zeros_like(u), hd=0.0, ao=1.0)
    return f

def mat_iron_nail(rng):
    st = mat_steel(rng, 0.0); n = noise_tex(41, 1024, 3.0)
    def f(u, v, d, cov):
        nz = sample_wrap(n, u * PXMM * 3 + 50, v * PXMM * 3)[..., 0]
        rgb = np.broadcast_to(np.array([0.27, 0.245, 0.225]), u.shape + (3,)) * (1 + 0.12 * nz[..., None])
        shine = sst(0.55, 0.9, np.clip(d / 4.5, 0, 1) + 0.15 * nz)                    # worn bright dome top
        S = st(u, v, d, cov)
        return dict(rgb=rgb * (1 - shine[..., None]) + S['rgb'] * shine[..., None], rough=0.55 * (1 - shine) + 0.35 * shine,
                    f0=np.where(shine > 0.5, 255.0, 10.0), por=np.where(shine > 0.5, 0.0, 4.0), hd=0.0, ao=1.0)
    return f

LEATHERS = {'brown': ('brown_leather', 400, 1.0), 'tan': ('fabric_leather_02', 500, 1.0), 'dark': ('brown_leather', 400, 0.72)}
def mat_leather(rng, kind='tan', crease=False):
    name, size, tone = LEATHERS[kind]; T = scan_at_scale(name, size); ou, ov = rng.uniform(0, T.shape[0], 2)
    def f(u, v, d, cov):
        L = sample_wrap(T, u * PXMM + ou, v * PXMM + ov)
        edge = 1 - sst(0.0, 1.8, d)                                                    # burnished, darker cut edge
        rgb = L[..., :3] * tone * (1 - 0.45 * edge[..., None])
        hd = 0.35 * L[..., 4]
        if crease: hd = hd - 0.45 * np.exp(-((d - 3.2) / 0.6) ** 2)                    # edge crease line on straps
        return dict(rgb=rgb, rough=np.clip(L[..., 3] * 0.95 - 0.1 * edge, 0.3, 1), f0=np.full(u.shape, 10.0),
                    por=np.full(u.shape, float(POR_LEATHER)), hd=hd, ao=L[..., 5])
    return f

def mat_wood_handle(rng):
    bi = int(rng.integers(0, 9)); b = board(bi); oy = int(rng.integers(150, b.shape[0] - 250)); ox = int(rng.integers(0, b.shape[1]))
    def f(u, v, d, cov):
        # grain runs along the handle (local v); sample the real board with v along its length
        W = np.asarray(b[oy:oy + 200], np.float32)
        L = sample_wrap(W, v * PXMM + ox, u * PXMM + 100)
        rgb = L[..., :3] * np.array([0.6, 0.47, 0.38])                                  # darker oiled hardwood
        return dict(rgb=rgb, rough=np.clip(L[..., 3] * 0.62, 0.3, 1), f0=np.full(u.shape, 10.0), por=np.full(u.shape, 6.0),
                    hd=0.25 * L[..., 4], ao=1.0)
    return f

# ================================================================== drawing
def draw(cv, xf, polys, mat, thick, bw, rigid=True, extra=None, zpad=0.0):
    pts = np.vstack([np.asarray(p, float) for p, _ in polys]); px = xf.fwd(pts)
    bbox = bbox_of(px, cv.n)
    if bbox[2] - bbox[0] < 2 or bbox[3] - bbox[1] < 2: return None
    cov = poly_mask([(list(map(tuple, xf.fwd(np.asarray(p, float)))), f) for p, f in polys], bbox)
    if cov.max() <= 0: return None
    d = inside_dist_mm(cov); u, v = xf.inv_grid(bbox)
    x0, y0, x1, y1 = bbox; under = cv.a[y0:y1, x0:x1, CH['h']]
    base = (under[cov > 0.5].max() if (cov > 0.5).any() else under.max()) if rigid else ndi.gaussian_filter(under, 6 * PXMM)
    L = mat(u, v, d, cov)
    h = base + zpad + thick * rounded(d, bw) + np.where(d > 0, L['hd'], 0)
    if extra is not None: h = h + extra(u, v, d)
    composite(cv, bbox, cov, dict(rgb=L['rgb'], rough=L['rough'], h=h, ao=L['ao'], f0=L['f0'], por=L['por']))
    return bbox

def circle(cx, cy, r, n=48): return ellipse_pts(cx, cy, r, r, n)
def nail(cv, rng, x, y, r=4.8):
    draw(cv, Xf(x, y, rng.uniform(0, 90)), [(circle(0, 0, r), 1)], mat_iron_nail(rng), 2.6, r)

# ------------------------------------------------------------------ tools
def scissors(cv, rng, x, y, deg, rust, hang=True, open_deg=None):
    """Tailor's shears hung by the large ring on a nail at (x, y) (or lying, hang=False). Local: pivot 0,0; blades +v."""
    od = rng.uniform(3, 9) if open_deg is None else open_deg
    ringB_c, ringB = (24, -88), (24, 33, 14, 23)
    xf0 = Xf(0, 0, deg, TS)
    # place so the nail sits at the top inside of ring B
    nail_local = np.array([ringB_c[0], ringB_c[1] - ringB[3] + 3.5])
    off = xf0.fwd(nail_local) * MM
    X, Y = x - off[0], y - off[1]
    steel, enamel, brass = mat_steel(rng, rust), mat_enamel(rng), mat_brass(rng)
    for side, sgn in (('B', -1), ('A', 1)):
        xf = Xf(X, Y, deg + sgn * od / 2, TS)
        bl = [(-7 * sgn, -12), (9 * sgn, -9), (10 * sgn, 30), (8.5 * sgn, 90), (5 * sgn, 140), (1.5 * sgn, 168), (-1 * sgn, 170),
              (-2.5 * sgn, 150), (-5 * sgn, 80), (-7 * sgn, 20)]
        if sgn < 0: bl = bl[::-1]
        draw(cv, xf, [(bl, 1)], steel, 2.4, 3.0)
        if side == 'B':
            c, (ro_x, ro_y, ri_x, ri_y), sh = ringB_c, ringB, [(2, -6), (9, -30), (18, -58)]
        else:
            c, (ro_x, ro_y, ri_x, ri_y), sh = (-22, -78), (20, 25, 11.5, 15), [(-2, -6), (-9, -30), (-17, -55)]
        ring = [(ellipse_pts(c[0], c[1], ro_x, ro_y), 1), (ellipse_pts(c[0], c[1], ri_x, ri_y), 0)]
        draw(cv, xf, [(capsule_path_pts(sh, 13), 1)], enamel, 5.0, 6.5)
        draw(cv, xf, ring, enamel, 6.0, 4.0)
    draw(cv, Xf(X, Y, deg, TS), [(circle(0, 0, 6.5), 1)], brass, 2.2, 6.5)
    draw(cv, Xf(X, Y, deg, TS), [(capsule_path_pts([(-3.5, 0), (3.5, 0)], 1.4), 1)], mat_iron_nail(rng), 0.2, 0.7)   # screw slot
    if hang: nail(cv, rng, x, y)

def knife(cv, rng, x, y, deg, rust, kind='tan', hang=True):
    """Leather knife hung on a leather lanyard from a nail at (x, y). Local: handle -v, blade +v."""
    xf = Xf(x, y + 186 if hang else y, deg) if False else None
    ox, oy = x, y
    xf = Xf(0, 0, deg, TS); off = xf.fwd(np.array([0.0, -188.0])) * MM
    X, Y = ox - off[0], oy - off[1]; xf = Xf(X, Y, deg, TS)
    if hang:
        cord = [(-2.5, -138), (-6.5, -160), (-6.5, -180), (-3, -191), (3, -191), (6.5, -180), (6.5, -160), (2.5, -138)]
        draw(cv, xf, [(capsule_path_pts(cord, 4.6), 1)], mat_leather(rng, 'dark'), 3.0, 2.3)
    handle = capsule_path_pts([(0, -146), (0, -14)], 27)
    draw(cv, xf, [(handle, 1), (circle(0, -138, 4.2), 0)], mat_wood_handle(rng), 14.0, 13.0)
    for vv in (-108, -52): draw(cv, xf, [(circle(0, vv, 3.6), 1)], mat_brass(rng), 1.0, 3.6)
    draw(cv, xf, [([(-14, -17), (14, -17), (14, 0), (-14, 0)], 1)], mat_steel(rng, rust * 0.5), 4.5, 3.5)
    blade = [(-11, 0), (13, 0), (14.5, 40), (13.5, 100), (9, 142), (1, 168), (-8, 178), (-10.5, 160), (-11, 60)]
    draw(cv, xf, [(blade, 1)], mat_steel(rng, rust), 2.6, 5.0)
    if hang: nail(cv, rng, ox, oy)

def round_knife(cv, rng, x, y, deg, rust, hang=True):
    xf = Xf(0, 0, deg, TS); off = xf.fwd(np.array([0.0, -150.0])) * MM
    X, Y = x - off[0], y - off[1]; xf = Xf(X, Y, deg, TS)
    if hang:
        cord = [(-2.5, -118), (-6, -135), (-5, -150), (0, -155), (5, -150), (6, -135), (2.5, -118)]
        draw(cv, xf, [(capsule_path_pts(cord, 4.4), 1)], mat_leather(rng, 'dark'), 3.0, 2.2)
    t = np.linspace(np.deg2rad(-12), np.deg2rad(192), 80)
    arc = np.stack([66 * np.cos(t), 66 * np.sin(t) + 6], -1)
    top = [(-60, -10), (-35, -6), (-12, -16), (-8, -30), (8, -30), (12, -16), (35, -6), (60, -10)]
    blade = np.vstack([arc, top[::-1][1:-1][::-1][::-1]]) if False else np.vstack([arc, np.array(top[::-1])[1:-1]])
    draw(cv, xf, [(blade, 1)], mat_steel(rng, rust), 2.4, 7.0)
    draw(cv, xf, [([(-10, -30), (10, -30), (10, -42), (-10, -42)], 1)], mat_brass(rng), 4.0, 4.0)
    draw(cv, xf, [(capsule_path_pts([(0, -44), (0, -126)], 26), 1), (circle(0, -118, 4.0), 0)], mat_wood_handle(rng), 13.0, 12.0)
    if hang: nail(cv, rng, x, y)

def hide(cv, rng, x, y, w, h, kind, deg=0.0, nails=True, flat=False):
    """Irregular leather hide hung from two nails along its top edge (or lying flat). (x, y) = top centre."""
    n = 220; t = np.linspace(0, 1, n, endpoint=False)
    per = 2 * (w + h)
    pts = []
    for s in t * per:                                   # walk the rectangle perimeter
        if s < w: p = (-w / 2 + s, 0)
        elif s < w + h: p = (w / 2, s - w)
        elif s < 2 * w + h: p = (w / 2 - (s - w - h), h)
        else: p = (-w / 2, h - (s - 2 * w - h))
        pts.append(p)
    pts = np.array(pts, float); c = np.array([0, h / 2])
    dirv = pts - c; dirv /= np.linalg.norm(dirv, axis=1, keepdims=True)
    k = rng.standard_normal(n); fk = np.minimum(np.arange(n), n - np.arange(n)); k = np.real(np.fft.ifft(np.fft.fft(k) * np.exp(-fk ** 2 / 40.0)))
    k = k / (np.abs(k).max() + 1e-9)
    amp = 0.10 * min(w, h)
    pts = pts + dirv * (k[:, None] * amp)
    cr = np.clip(np.abs(pts - c) / (np.array([w, h]) / 2) - 0.72, 0, None).prod(1) ** 0.5   # round off the corners
    pts = pts - dirv * (cr[:, None] * 0.35 * min(w, h))
    if not flat:                                        # top edge sags between the two nails
        top = pts[:, 1] < h * 0.15; xs = pts[:, 0] / (w / 2)
        pts[top, 1] += 14 * (1 - xs[top] ** 2)
    ph = rng.uniform(0, 6.28, 4); lam = rng.uniform(50, 95, 4)
    def folds(u, v, d):
        if flat: return 0.8 * np.sin(u / 37 + ph[0]) * np.sin(v / 51 + ph[1])
        a = np.clip(v / h, 0, 1) ** 0.7
        z = sum(np.sin(2 * np.pi * u / lam[i] + ph[i] + 0.004 * v * i) for i in range(4)) / 4
        return 3.2 * a * z * np.clip(d / 4, 0, 1)
    draw(cv, Xf(x, y, deg), [(pts, 1)], mat_leather(rng, kind), 3.0, 1.2, rigid=False, extra=folds)
    if nails and not flat:
        for sx in (-1, 1):
            q = Xf(x, y, deg).fwd(np.array([sx * (w / 2 - 22), 20.0])) * MM
            nail(cv, rng, q[0], q[1])

def strap(cv, rng, x, y, L1, L2, kind, deg=0.0, buckle=True):
    """Leather strap draped over a nail at (x, y): two strands hanging down."""
    xf = Xf(x, y, deg); sep = 19
    arc = [(sep * np.cos(a), -6 - 12 * np.sin(a)) for a in np.linspace(np.pi, 0, 14)]
    path = [(-sep - 4, L1), (-sep - 2, L1 * 0.5)] + arc + [(sep + 2, L2 * 0.5), (sep + 5, L2)]
    holes = [(circle(sep + 5 - 0.15 * (L2 - yy) / L2 * 3, yy, 2.4, 20), 0) for yy in np.arange(L2 - 30, L2 - 160, -26)]
    draw(cv, xf, [(capsule_path_pts(path, 30, 2), 1)] + holes, mat_leather(rng, kind, crease=True), 3.4, 1.4, rigid=False)
    if buckle:
        bx, by = -sep - 4, L1 - 6
        frame = [(np.array([[bx - 22, by - 14], [bx + 22, by - 14], [bx + 22, by + 14], [bx - 22, by + 14]]), 1),
                 (np.array([[bx - 16, by - 9], [bx + 16, by - 9], [bx + 16, by + 9], [bx - 16, by + 9]]), 0)]
        draw(cv, xf, frame, mat_brass(rng), 3.0, 2.5)
        draw(cv, xf, [(capsule_path_pts([(bx, by - 9), (bx, by + 14)], 3.2), 1)], mat_brass(rng), 2.0, 1.6)
    nail(cv, rng, x, y - 2)

# ================================================================== wooden structure
def bevel_drop(mask, R_):
    d = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1].astype(np.float32) * MM
    t = np.minimum(d, R_)
    return -(R_ - np.sqrt(np.maximum(R_ ** 2 - (R_ - t) ** 2, 0)))

def fill_part(cv, rng, rect, orient, base_h, R_=5.0, tint=(1, 1, 1), stack=False, mask=None):
    """Fill rect (mm x0,y0,x1,y1) with real board wood. orient 'h' grain along x, 'v' grain along y."""
    x0, y0, x1, y1 = [int(round(c * PXMM)) for c in rect]
    w, h = x1 - x0, y1 - y0
    L, Wd = (w, h) if orient == 'h' else (h, w)        # along-grain length, across-grain width
    if stack:                                           # several full boards with real gaps between
        rows, tot = [], 0
        while tot < Wd:
            bi = int(rng.integers(0, 9)); b = board(bi)
            rows.append(wood_block(bi, int(rng.integers(0, b.shape[1])), 0, L, b.shape[0])); tot += b.shape[0]
        piece = np.concatenate(rows, 0)
        o = int(rng.integers(0, tot - Wd + 1)); piece = piece[o:o + Wd]
    else:
        bi = int(rng.integers(0, 9)); piece = wood_block(bi, int(rng.integers(0, board(bi).shape[1])), board_inner_rows(bi, Wd, rng), L, Wd)
    if orient == 'v': piece = np.ascontiguousarray(np.rot90(piece, 1))
    m = np.zeros((cv.n, cv.n), bool)
    if mask is None: m[y0:y1, x0:x1] = True
    else: m[y0:y1, x0:x1] = mask
    full = np.zeros((cv.n, cv.n, 6), np.float32); full[y0:y1, x0:x1] = piece
    bh = base_h + bevel_drop(m, R_)
    cv.put_wood(m, full, bh, tint=tint)
    return m

# ================================================================== side + top
PANEL = (150, 165, 850, 880)

def side(v, face, layout, seed):
    rng = np.random.default_rng(seed); cv = Canvas()
    cv.a[..., CH['h']] = -40.0
    tone = rng.uniform(0.9, 1.0)
    fill_part(cv, rng, PANEL, 'h', -18.0, R_=2.5, stack=True, tint=(0.93, 0.92, 0.9))
    fill_part(cv, rng, (150, 880, 850, 1000), 'h', 0.0, R_=5)                         # bottom rail
    fill_part(cv, rng, (0, 165, 150, 1000), 'v', 0.0, R_=5, tint=(tone, tone, tone))    # legs
    fill_part(cv, rng, (850, 165, 1000, 1000), 'v', 0.0, R_=5, tint=(tone, tone, tone))
    fill_part(cv, rng, (0, 0, 1000, 165), 'h', 12.0, R_=9, tint=(0.97, 0.95, 0.93))    # thick tabletop edge
    for (nx, ny) in ((75, 905), (75, 965), (925, 905), (925, 965), (40, 120), (960, 120)):
        nail(cv, rng, nx + rng.uniform(-6, 6), ny + rng.uniform(-6, 6), r=rng.uniform(4.3, 5.4))
    j = lambda a: a + rng.uniform(-18, 18)
    rust = rng.uniform(0.02, 0.2); kinds = ['tan', 'brown', 'dark']
    for item in layout:
        t = item[0]
        if t == 'hide': hide(cv, rng, j(item[1]), item[2] + rng.uniform(0, 10), item[3], item[4], kinds[int(rng.integers(0, 3))], rng.uniform(-3, 3))
        elif t == 'scissors': scissors(cv, rng, j(item[1]), item[2] + rng.uniform(-8, 8), rng.uniform(-7, 7), rust)
        elif t == 'knife': knife(cv, rng, j(item[1]), item[2] + rng.uniform(-8, 8), rng.uniform(-5, 5), rust)
        elif t == 'round': round_knife(cv, rng, j(item[1]), item[2] + rng.uniform(-8, 8), rng.uniform(-6, 6), rust)
        elif t == 'strap': strap(cv, rng, j(item[1]), item[2], item[3] + rng.uniform(-30, 30), item[4] + rng.uniform(-30, 30),
                                 kinds[int(rng.integers(0, 2))], rng.uniform(-3, 3), buckle=rng.random() < 0.6)
    return cv

def top(v, seed, items):
    rng = np.random.default_rng(seed); cv = Canvas(); cv.a[..., CH['h']] = -20.0
    F = 115; n = cv.n; Fp = int(round(F * PXMM))
    bw_ = (1000 - 2 * F) / 4.0                                                       # field: 4 tightly joined boards
    for k in range(4):
        fill_part(cv, rng, (F, F + k * bw_, 1000 - F, F + (k + 1) * bw_), 'h', -1.0, R_=1.6)
    yy, xx = np.mgrid[0:Fp, 0:n]
    # mitred frame: each board is a trapezoid
    tri_top = (yy <= xx) & (yy <= (n - 1 - xx))
    fill_part(cv, rng, (0, 0, 1000, F), 'h', 0.0, R_=3.5, mask=tri_top)
    fill_part(cv, rng, (0, 1000 - F, 1000, 1000), 'h', 0.0, R_=3.5, mask=tri_top[::-1])
    yy2, xx2 = np.mgrid[0:n, 0:Fp]
    tri_left = (xx2 < yy2) & (xx2 < (n - 1 - yy2))
    fill_part(cv, rng, (0, 0, F, 1000), 'v', 0.0, R_=3.5, mask=tri_left)
    fill_part(cv, rng, (1000 - F, 0, 1000, 1000), 'v', 0.0, R_=3.5, mask=tri_left[:, ::-1])
    # 3x3 crafting grid: grooves cut into the field, darkened by grime
    A = cv.a; g = (1000 - 2 * F) / 3.0
    yv, xv = (np.mgrid[0:n, 0:n] + 0.5) * MM
    infield = (xv > F + 4) & (xv < 1000 - F - 4) & (yv > F + 4) & (yv < 1000 - F - 4)
    dist = np.full((n, n), 1e9, np.float32)
    for k in (1, 2):
        c = F + k * g
        dist = np.minimum(dist, np.abs(xv - c + rng.uniform(-1, 1))); dist = np.minimum(dist, np.abs(yv - c + rng.uniform(-1, 1)))
    gw = 4.8; prof = np.where(dist < gw, np.sqrt(np.maximum(1 - (dist / gw) ** 2, 0)), 0) * infield
    nz = sample_wrap(noise_tex(51, 1024, 10.0), xv * PXMM, yv * PXMM)[..., 0]
    A[..., CH['h']] -= 4.2 * prof
    A[..., 0:3] *= (1 - (0.38 + 0.1 * nz) * sst(0, 0.6, prof))[..., None]
    A[..., CH['rough']] = np.clip(A[..., CH['rough']] + 0.05 * prof, 0, 1)
    # knife scores and scuffs on the working surface
    for _ in range(int(rng.integers(30, 55))):
        cx, cy = rng.uniform(F + 20, 1000 - F - 20, 2); L = rng.uniform(12, 70); a = rng.uniform(0, np.pi)
        p0 = np.array([cx, cy]) - L / 2 * np.array([np.cos(a), np.sin(a)]); p1 = p0 + L * np.array([np.cos(a), np.sin(a)])
        bb = [int(min(p0[0], p1[0]) * PXMM) - 6, int(min(p0[1], p1[1]) * PXMM) - 6, int(max(p0[0], p1[0]) * PXMM) + 6, int(max(p0[1], p1[1]) * PXMM) + 6]
        sy, sx = (np.mgrid[bb[1]:bb[3], bb[0]:bb[2]] + 0.5) * MM
        dd = np.abs((sx - p0[0]) * np.sin(a) - (sy - p0[1]) * np.cos(a))
        tt = ((sx - p0[0]) * np.cos(a) + (sy - p0[1]) * np.sin(a)) / L
        cut = np.exp(-(dd / 0.35) ** 2) * sst(0, 0.15, tt) * sst(1, 0.85, tt) * rng.uniform(0.4, 1)
        sub = A[bb[1]:bb[3], bb[0]:bb[2]]
        sub[..., CH['h']] -= 0.6 * cut; sub[..., 0:3] *= (1 + 0.12 * cut)[..., None]
    for it in items:
        t = it[0]
        if t == 'scissors': scissors(cv, rng, it[1], it[2], it[3], rng.uniform(0.05, 0.3), hang=False)
        elif t == 'knife': knife(cv, rng, it[1], it[2], it[3], rng.uniform(0.05, 0.3), hang=False)
        elif t == 'round': round_knife(cv, rng, it[1], it[2], it[3], rng.uniform(0.05, 0.3), hang=False)
        elif t == 'offcut': hide(cv, rng, it[1], it[2], it[3], it[4], it[5], it[6], nails=False, flat=True)
        elif t == 'strap': strap_flat(cv, rng, *it[1:])
    return cv

def strap_flat(cv, rng, x, y, L, deg, kind):
    path = [(0, 0), (L * 0.3, 8), (L * 0.6, 4), (L, 14)]
    draw(cv, Xf(x, y, deg), [(capsule_path_pts(path, 28, 2), 1)], mat_leather(rng, kind, crease=True), 3.2, 1.4, rigid=False)

# ================================================================== variations
# side layouts: (tool, x, y(nail), ...) inside the panel (x 150..850, y 165..880)
L_HIDE_SCISSORS = [('hide', 345, 210, 290, 330), ('scissors', 660, 225)]
L_KNIFE_STRAP = [('knife', 320, 205), ('strap', 600, 215, 400, 470)]
L_SCISSORS_STRAP_HIDE = [('hide', 300, 215, 220, 250), ('scissors', 545, 220), ('strap', 735, 210, 380, 440)]
L_ROUND_HIDE = [('round', 300, 215), ('hide', 590, 210, 300, 340)]
L_KNIFE_SCISSORS = [('knife', 330, 205), ('scissors', 620, 225)]
L_STRAP_ROUND_KNIFE = [('strap', 260, 210, 430, 500), ('round', 480, 220), ('knife', 700, 205)]
VARS = [
    dict(north=L_HIDE_SCISSORS, east=L_KNIFE_STRAP, south=L_KNIFE_SCISSORS, west=L_ROUND_HIDE,
         top=[('offcut', 640, 300, 150, 120, 'tan', 12), ('scissors', 700, 560, 72)]),
    dict(north=L_SCISSORS_STRAP_HIDE, east=L_ROUND_HIDE, south=L_KNIFE_STRAP, west=L_HIDE_SCISSORS,
         top=[('round', 500, 520, -20), ('strap', 230, 760, 330, -8, 'brown')]),
    dict(north=L_KNIFE_SCISSORS, east=L_HIDE_SCISSORS, south=L_STRAP_ROUND_KNIFE, west=L_KNIFE_STRAP,
         top=[('offcut', 360, 330, 120, 100, 'brown', -20), ('offcut', 620, 640, 90, 80, 'tan', 35), ('offcut', 700, 300, 70, 60, 'dark', 10)]),
    dict(north=L_ROUND_HIDE, east=L_STRAP_ROUND_KNIFE, south=L_HIDE_SCISSORS, west=L_SCISSORS_STRAP_HIDE,
         top=[('offcut', 380, 360, 220, 180, 'tan', -6), ('knife', 640, 450, 105)]),
    dict(north=L_STRAP_ROUND_KNIFE, east=L_KNIFE_SCISSORS, south=L_SCISSORS_STRAP_HIDE, west=L_KNIFE_STRAP,
         top=[('scissors', 600, 330, -60), ('offcut', 320, 640, 160, 130, 'dark', 25), ('strap', 520, 760, 280, 5, 'tan')]),
]

def make(v, face, outroot):
    spec = VARS[v]; seed = 5000 + v * 10 + ['top', 'north', 'east', 'south', 'west'].index(face)
    cv = top(v, seed, spec['top']) if face == 'top' else side(v, face, spec[face], seed)
    m = finalize(cv)
    save_all_res(m, outroot, f'assets/minecraft/textures/block/vibe/crafting_table_v{v + 1}_{face}')

if __name__ == '__main__':
    import sys
    make(int(sys.argv[1]), sys.argv[2], sys.argv[3])
