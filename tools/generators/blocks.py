import sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scanlib import *
OUT = sys.argv[1]; which = sys.argv[2:] or ['stone', 'cobblestone', 'log', 'stripped', 'leaves']
rng = np.random.default_rng(7)
yy, xx = (np.mgrid[0:N, 0:N] + 0.5) / N - 0.5

def sample(t, u, v):
    H, W = t.shape[:2]; x0 = np.floor(u).astype(int); y0 = np.floor(v).astype(int); fx = (u - x0)[..., None]; fy = (v - y0)[..., None]
    x0 %= W; y0 %= H; x1 = (x0 + 1) % W; y1 = (y0 + 1) % H
    return t[y0, x0] * (1 - fx) * (1 - fy) + t[y0, x1] * fx * (1 - fy) + t[y1, x0] * (1 - fx) * fy + t[y1, x1] * fx * fy

if 'stone' in which:
    S = tile(load('rock_01'), 0, 0, 4096)                                  # whole 1.5 m scan: natively seamless
    alb = desat(S[..., :3], 0.35) * 1.05                                     # Minecraft stone is a neutral grey
    save(finish(alb, height_mm(S[..., 4], 6.0), S[..., 3], S[..., 5], f0=11, por=8), OUT, 'stone'); print('stone', flush=True)

def cobble():
    C = tile(load('cobblestone_floor_06'), 300, 500, 2048, m=260)            # 1 m crop (shared by cobblestone + mossy)
    h = height_mm(C[..., 4], 28.0, hp=200)
    joint = 1 - sst(-22, -12, h)                                            # low = mortar/joints
    return C, desat(C[..., :3], 0.55) * 1.35, h, joint

if 'cobblestone' in which:
    C, alb, h, joint = cobble()
    save(finish(alb, h, np.clip(C[..., 3] + 0.06 * joint, 0, 1), C[..., 5], f0=11, por=6 + 30 * joint), OUT, 'cobblestone'); print('cobble', flush=True)

if 'mossy' in which:
    # identical cobblestone, with real moss (moss_wood scan) growing out of the joints and over the stones
    C, alb, h, joint = cobble(); r = np.clip(C[..., 3] + 0.06 * joint, 0, 1); ao = C[..., 5]
    M = tile(load('moss_wood'), 600, 900, 2048, m=260)
    g = M[..., :3]; green = sst(0.0, 0.10, g[..., 1] - np.maximum(g[..., 0], g[..., 2]))
    lum = g.mean(-1, keepdims=True); det = lum / np.maximum(ndi.gaussian_filter(lum[..., 0], 8 * K)[..., None], 1e-3)
    tone = ndi.gaussian_filter(rng.standard_normal((N, N)), 90 * K, mode='wrap'); tone /= tone.std()
    mcol = (np.array([0.13, 0.17, 0.06]) * (1 - sst(-1, 1.5, tone))[..., None] +
            np.array([0.24, 0.27, 0.10]) * sst(-1, 1.5, tone)[..., None]) * np.clip(det, 0.45, 1.7) ** 1.5   # olive moss, real cushion detail
    dry = sst(0.8, 2.0, -tone)                                                # some moss dried brownish
    mcol = mcol * (1 - 0.6 * dry[..., None]) + np.array([0.22, 0.20, 0.11]) * np.clip(det, 0.5, 1.6) * 0.6 * dry[..., None]
    # where moss grows: thick in the joints, creeping out over the stone edges, plus patches on the stones
    depth = -h                                                               # 0 = stone top .. 28 = deepest joint
    dj = ndi.distance_transform_edt(joint < 0.5).astype(np.float32) * MMP     # mm from the nearest joint
    p1 = ndi.gaussian_filter(rng.standard_normal((N, N)), 40 * K, mode='wrap'); p1 /= p1.std()
    p2 = ndi.gaussian_filter(rng.standard_normal((N, N)), 8 * K, mode='wrap'); p2 /= p2.std()
    reach = 3 + 12 * sst(-0.5, 1.8, p1)                                     # moss creeps further in damp patches
    grow = np.maximum(sst(0.2, 0.7, joint) * sst(-1.6, -0.4, p1), sst(reach, reach * 0.3, dj) * sst(-0.9, 0.6, p1))
    grow = np.maximum(grow, 0.9 * sst(1.6, 2.4, p1))                         # an occasional overgrown stone
    cov = sst(0.35, 0.8, grow + 0.3 * p2 + 0.25 * (M[..., 4] - 0.5)) * (0.75 + 0.25 * sst(-1, 1, p2))   # thin, broken edges        # fluffy, broken edge from real moss height
    thick = cov * (1.2 + 2.8 * sst(0, 20, depth)) + 0.6 * (M[..., 4] - 0.5) * cov   # mm of moss: deeper in joints
    hm = np.maximum(h, h + thick + 3.0 * joint * cov)                         # joints partly filled
    alb = alb * (1 - cov[..., None]) + mcol * cov[..., None]
    stain = sst(0.0, 0.35, ndi.gaussian_filter(cov, 10 * K)) * (1 - cov)
    alb = alb * (1 - 0.3 * stain[..., None] * np.array([0.5, 0.35, 0.8]))  # damp green stain at moss edges
    save(finish(alb, hm, r * (1 - cov) + 0.92 * cov, ao * (1 - 0.3 * cov) + 0.3 * cov * M[..., 5], f0=11,
                por=np.where(cov > 0.5, 58, 6 + 30 * joint), sss=np.where(cov > 0.6, 0.3, 0.0)), OUT, 'mossy_cobblestone'); print('mossy', flush=True)

def end_grain(bark):
    V = load('oak_veneer_01', ('Diffuse', 'Rough', 'Displacement'))     # 1.83 m flat-sawn oak, grain vertical
    p = 4.5; rho = (np.abs(xx) ** p + np.abs(yy) ** p) ** (1 / p); th = np.arctan2(yy, xx)
    wob = ndi.gaussian_filter(rng.standard_normal((N, N)), 60 * K, mode='wrap'); wob /= wob.std()
    # rings: polar remap of the real grain - grain lines (constant x) become rings (constant rho)
    u = (rho + 0.004 * wob) * 4096 * 1.05 + 900; v = 1500 * (1 - np.cos(th)) + 400                 # periodic in angle: no seam
    W_ = sample(V, u, v)
    # real ring spacing: average a straight-grain stretch of the scan along the grain -> 1D growth-ring profile
    prof = V[200:1400, :, :].mean(0)                                         # (4096, 6): across-grain profile
    prof = prof - ndi.uniform_filter1d(prof, 400, axis=0, mode='wrap') + prof.mean(0)
    ri = ((rho + 0.0008 * wob) * 4096 * 0.9 + 300) % prof.shape[0]
    i0 = np.floor(ri).astype(int); fr = (ri - i0)[..., None]; P_ = prof[i0] * (1 - fr) + prof[(i0 + 1) % prof.shape[0]] * fr
    det = W_[..., :3] - ndi.gaussian_filter(W_[..., :3], (6 * K, 6 * K, 0))          # fine pores/rays from the photo
    pm = P_[..., :3].mean(-1, keepdims=True); pc = P_[..., :3].mean((0, 1))
    ring = pc + (P_[..., :3] - pc) * 1.9                                     # crisper annual rings
    # medullary rays: oak's thin, light radial flecks
    rays = np.zeros((N, N), np.float32)
    for _ in range(260):
        a = rng.uniform(-np.pi, np.pi); r0 = rng.uniform(0.02, 0.4); L = rng.uniform(0.01, 0.07)
        da = np.angle(np.exp(1j * (th - a))) * rho
        rays += np.exp(-(da / 0.0012) ** 2) * sst(r0, r0 + 0.004, rho) * sst(r0 + L, r0 + L - 0.004, rho)
    alb = (ring + 0.3 * det) * np.array([0.86, 0.72, 0.58]) * (1 + 0.10 * np.clip(rays, 0, 1))[..., None]
    W_ = np.concatenate([alb, P_[..., 3:4], P_[..., 4:5] + 0.3 * (W_[..., 4:5] - ndi.gaussian_filter(W_[..., 4:5], (6, 6, 0))), W_[..., 5:6]], -1) if False else W_
    W_[..., 4] = P_[..., 4]                         # end grain: darker, warmer than side grain
    alb *= (1 - 0.18 * sst(0.38, 0.06, rho))[..., None]                     # heartwood darker than sapwood
    h = height_mm(W_[..., 4], 1.2, hp=0)
    rough = np.full((N, N), 0.82); por = np.full((N, N), 42.0)
    # pith + radial drying checks
    pith = np.exp(-(rho / 0.012) ** 2); alb *= (1 - 0.55 * pith)[..., None]
    for _ in range(int(rng.integers(2, 4))):
        a = rng.uniform(-np.pi, np.pi); L = rng.uniform(0.1, 0.24); r0 = rng.uniform(0.02, 0.08)
        wig = 0.06 * np.sin(rho * rng.uniform(40, 70) + rng.uniform(0, 6)) + 0.03 * wob     # checks wander along the rays
        da = np.angle(np.exp(1j * (th - a - wig))) * rho
        w = 0.0016 * (1 - np.clip((rho - r0) / L, 0, 1)) ** 0.7 * sst(r0, r0 + 0.02, rho) * (rho < r0 + L)
        cr = np.exp(-(da / np.maximum(w, 1e-5)) ** 2) * (w > 0)
        alb *= (1 - 0.5 * cr)[..., None]; h -= 2.0 * cr; rough = np.maximum(rough, 0.95 * cr)
    # faint chainsaw marks
    saw = np.sin((xx * np.cos(0.4) + yy * np.sin(0.4)) * 2 * np.pi * 38 + 2 * wob)
    h += 0.25 * saw; alb *= (1 + 0.025 * saw)[..., None]
    edge = 0.462
    if bark:
        B = tile(load('bark_brown_02'), 0, 0, 4096)
        bu = (th + np.pi) / (2 * np.pi) * 4096 * 1.5; bv = (rho - edge) * 4096 * 3.0
        Bs = sample(B, bu, bv)
        bm = sst(edge - 0.002, edge + 0.006, rho + 0.004 * wob)
        cam = np.exp(-((rho - edge + 0.004) / 0.006) ** 2)                 # cambium / inner bark line
        alb = alb * (1 - 0.35 * cam[..., None]) * (1 - bm[..., None]) + Bs[..., :3] * 0.9 * bm[..., None]
        h = h * (1 - bm) + (4.0 + height_mm(Bs[..., 4], 9.0, hp=0)) * bm
        rough = rough * (1 - bm) + Bs[..., 3] * bm; por = por * (1 - bm) + 30 * bm
    else:
        sap = sst(edge - 0.02, edge + 0.04, rho)
        alb = alb * (1 + 0.12 * sap[..., None])
        h -= 2.5 * sst(0.47, 0.5, rho)                                     # eased, drawknifed edge
    return alb, h, rough, por

if 'log' in which:
    B = tile(load('bark_brown_02'), 0, 0, 4096)                             # 1 m scan, seamless
    green = sst(0.0, 0.08, B[..., 1] - B[..., 0])                          # moss/lichen soaks up rain
    save(finish(B[..., :3], height_mm(B[..., 4], 22.0, hp=300), B[..., 3], B[..., 5], f0=10, por=28 + 26 * green), OUT, 'oak_log')
    alb, h, r, p = end_grain(True); save(finish(alb, h, r, np.ones((N, N)), f0=10, por=p), OUT, 'oak_log_top'); print('log', flush=True)

if 'stripped' in which:
    V = load('oak_veneer_01', ('Diffuse', 'Rough', 'Displacement'))
    T = tile(V, 1400, 300, 2238, m=240)                                     # 1 m of continuous oak, grain vertical
    nz = ndi.gaussian_filter(rng.standard_normal((N, N)), (220 * K, 18 * K), mode='wrap'); nz /= nz.std()
    facets = 0.6 * np.sin(xx * 2 * np.pi * 7 + 0.8 * nz)                   # drawknife facets along the log
    alb = T[..., :3] * 1.04 * (1 + 0.03 * facets[..., None])
    save(finish(alb, height_mm(T[..., 4], 1.5, hp=0) + facets, np.clip(T[..., 3] * 0.95, 0.4, 1), np.ones((N, N)), f0=10, por=14), OUT, 'stripped_oak_log')
    alb, h, r, p = end_grain(False); save(finish(alb * 1.08, h, r, np.ones((N, N)), f0=10, por=p), OUT, 'stripped_oak_log_top'); print('stripped', flush=True)

if 'leaves' in which:
    D = ld('island_leaves_leaves_diff_4k.png'); A = gray(ld('island_leaves_leaves_alpha_4k.png')); RG = gray(ld('island_leaves_leaves_rough_4k.png'))
    lab, n = ndi.label(A > 0.5); objs = ndi.find_objects(lab)
    sprites = []
    for i, sl in enumerate(objs):
        hgt, wid = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if hgt < 300: continue
        rgb = D[sl]; a = (lab[sl] == i + 1).astype(np.float32) * A[sl]; rg = RG[sl]
        # reshape to an oak outline: stretch the real leaf sideways, then cut rounded lobes
        L = int(520 * K); Wd = int(300 * K)
        rgb = np.stack([np.asarray(Image.fromarray(rgb[..., c]).resize((Wd, L), Image.LANCZOS)) for c in range(3)], -1)
        a = np.asarray(Image.fromarray(a).resize((Wd, L), Image.LANCZOS)); rg = np.asarray(Image.fromarray(rg).resize((Wd, L), Image.LANCZOS))
        vv, uu = np.mgrid[0:L, 0:Wd] / np.array([L, Wd / 2])[:, None, None]; uu = uu - 1; vt = 1 - vv     # vt: 0 base(stem) .. 1 tip
        env = np.sin(np.pi * np.clip(vt, 0, 1) ** 0.75) ** 0.6 * (0.45 + 0.55 * vt)
        lob = 0.62 + 0.38 * np.abs(np.cos(np.pi * (4.5 * vt + rng.uniform(0, 0.4)))) ** 0.55
        oak = (np.abs(uu) < env * lob * 1.05).astype(np.float32)
        a = np.minimum(a, ndi.gaussian_filter(oak, 1.2 * K))
        sprites.append((rgb, a, rg))
    print('leaf sprites', len(sprites), flush=True)
    S2 = N
    alb = np.zeros((N, N, 3), np.float32) + np.array([0.035, 0.06, 0.025]); cov = np.zeros((N, N), np.float32)
    h = np.full((N, N), -40.0, np.float32); rough = np.full((N, N), 0.6, np.float32); ao = np.full((N, N), 0.5, np.float32)
    nlv = 400; zs = np.sort(rng.random(nlv))
    for z in zs:
        rgb, a, rg = sprites[int(rng.integers(0, len(sprites)))]
        sc = rng.uniform(0.40, 0.60); ang = rng.uniform(0, 360)
        tone = np.array([0.8, 0.98, 0.62]) * rng.uniform(0.75, 1.1) if rng.random() < 0.85 else np.array([1.0, 0.95, 0.6])
        Lh, Lw = int(a.shape[0] * sc), int(a.shape[1] * sc)
        ims = [Image.fromarray(np.ascontiguousarray(rgb[..., c])).resize((Lw, Lh), Image.LANCZOS).rotate(ang, Image.BICUBIC, expand=True) for c in range(3)]
        A_ = np.asarray(Image.fromarray(a).resize((Lw, Lh), Image.LANCZOS).rotate(ang, Image.BICUBIC, expand=True))
        R_ = np.asarray(Image.fromarray(rg).resize((Lw, Lh), Image.LANCZOS).rotate(ang, Image.BICUBIC, expand=True))
        C_ = np.stack([np.asarray(i) for i in ims], -1) * tone
        hh, ww = A_.shape
        # leaf relief: cupping across the blade + midrib/veins from the photo + random tilt
        lum = C_.mean(-1); det = lum - ndi.gaussian_filter(lum, 3 * K)
        ty, tx = np.mgrid[0:hh, 0:ww] - np.array([hh / 2, ww / 2])[:, None, None]
        tilt = (rng.uniform(-1, 1) * tx + rng.uniform(-1, 1) * ty) / max(hh, ww) * 8
        lh = -35 * (1 - z) + tilt + 18 * det
        x0, y0 = int(rng.integers(0, N)), int(rng.integers(0, N))
        ys = (y0 + np.arange(hh)) % N; xs = (x0 + np.arange(ww)) % N
        sub = np.ix_(ys, xs); a_ = np.clip(A_, 0, 1)
        alb[sub] = alb[sub] * (1 - a_[..., None]) + C_ * a_[..., None]
        h[sub] = h[sub] * (1 - a_) + lh * a_; rough[sub] = rough[sub] * (1 - a_) + np.clip(R_ * 0.85, 0.3, 0.9) * a_
        ao[sub] = ao[sub] * (1 - a_) + (0.45 + 0.55 * z) * a_; cov[sub] = np.maximum(cov[sub], a_)
    print('leaf coverage', round(float((cov > 0.5).mean()), 3), flush=True)
    m = finish(np.clip(alb, 0, 1), h, rough, ao, f0=10, por=0, sss=np.where(cov > 0.5, 0.75, 0.0), alpha=cov)
    save(m, OUT, 'oak_leaves'); print('leaves', flush=True)
