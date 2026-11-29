"""Photoreal grass_block_top, grass_block_side, dirt (labPBR). Resolution from VN (scanlib)."""
import sys, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scanlib import *
OUT = sys.argv[1]; rng = np.random.default_rng(42)
# dirt
D = tile(load('forest_ground_06'), 900, 1100, 2048, m=220)
d_alb, d_h, d_r, d_ao = D[..., :3] * 1.08, height_mm(D[..., 4], 7.0), D[..., 3], D[..., 5]
save(finish(d_alb, d_h, d_r, d_ao, f0=10, por=52), OUT, 'dirt')
# grass top
G = tile(load('forrest_ground_01'), 1300, 700, 2048, m=220)
g_alb = G[..., :3]; lin = srgb2lin(g_alb); lum = lin.mean(-1, keepdims=True)
green = sst(0.02, 0.12, (g_alb[..., 1] - np.maximum(g_alb[..., 0], g_alb[..., 2])))
g_alb = lin2srgb(np.clip(lin + 0.25 * green[..., None] * (lin - lum), 0, 1))
g_h = height_mm(G[..., 4], 12.0)
save(finish(g_alb, g_h, np.clip(G[..., 3] * (1 - 0.18 * green), 0.3, 1), G[..., 5], f0=10, por=np.where(green > 0.5, 0, 34.0), sss=green * 0.55), OUT, 'grass_block_top')
# grass side: dirt + sod cap + hanging blades + roots
S2 = 2; W = N * S2
alb, h, r, ao = d_alb.copy(), d_h.copy(), d_r.copy(), d_ao.copy(); por = np.full((N, N), 52.0); sss = np.zeros((N, N))
cap = np.interp(np.arange(N), np.linspace(0, N, 33), np.r_[rng.standard_normal(32), 0][:33]) * 22 * K + 62 * K
cap = ndi.gaussian_filter1d(cap, 12 * K, mode='wrap')
yy = np.arange(N)[:, None]; under = yy > cap[None, :]; dist = (yy - cap[None, :]).astype(np.float32)
ao *= np.where(under, 1 - 0.55 * np.exp(-np.maximum(dist, 0) / (70 * K)), 1)
alb *= np.where(under, 1 - 0.12 * np.exp(-np.maximum(dist, 0) / (120 * K)), 1)[..., None]
rimg = Image.new('L', (W, W), 0); rd = ImageDraw.Draw(rimg)
for _ in range(46):
    x0 = rng.uniform(0, N); y = cap[int(x0) % N] - 4 * K; pts = [(x0, y)]; ang = np.pi / 2 + rng.uniform(-0.5, 0.5); L = rng.uniform(60, 420) * K
    for _s in range(int(L / (8 * K))):
        ang += rng.normal(0, 0.25); x0 += 8 * K * np.cos(ang); y += 8 * K * abs(np.sin(ang)); pts.append((x0, y))
    wdt = rng.uniform(2.0, 5.0) * K
    for k in range(len(pts) - 1):
        for o in (-N, 0, N):
            rd.line([((pts[k][0] + o) * S2, pts[k][1] * S2), ((pts[k + 1][0] + o) * S2, pts[k + 1][1] * S2)], fill=int(255 * (1 - 0.6 * k / len(pts))), width=max(1, int(wdt * S2 * (1 - 0.7 * k / len(pts)))))
rc = np.asarray(rimg.resize((N, N), Image.BOX), np.float32) / 255 * under
alb = alb * (1 - rc[..., None]) + np.array([0.66, 0.56, 0.43]) * rc[..., None]; h = h + 1.2 * rc; r = r * (1 - rc) + 0.7 * rc; por = np.where(rc > 0.5, 30, por)
capm = ndi.gaussian_filter((yy <= cap[None, :] + 2 * K).astype(np.float32), 1.0 * K)
gs = np.asarray(Image.fromarray((g_alb * 255).astype(np.uint8)).resize((N, N // 3), Image.LANCZOS), np.float32) / 255
gs = np.concatenate([gs, gs, gs, gs[:N - 3 * (N // 3)]], 0)[:N]
sod = gs * np.array([0.62, 0.74, 0.5]) + np.array([0.02, 0.05, 0.0]) * green[:N, :, None]
alb = alb * (1 - capm[..., None]) + np.clip(sod, 0, 1) * capm[..., None]
h = h * (1 - capm) + (9.0 + 2 * g_h / 12) * capm; r = r * (1 - capm) + 0.62 * capm; sss = np.maximum(sss, capm * 0.8); por = np.where(capm > 0.5, 0, por)
gy_, gx_ = np.nonzero(green[::4, ::4] > 0.7); gcols = g_alb[gy_ * 4, gx_ * 4]
bc = Image.new('RGB', (W, W)); bm = Image.new('L', (W, W), 0); bh = Image.new('F', (W, W), 0.0)
dc, dm, dh = ImageDraw.Draw(bc), ImageDraw.Draw(bm), ImageDraw.Draw(bh)
for z in np.sort(rng.random(1600)):
    x0 = rng.uniform(0, N); y0 = cap[int(x0) % N] - rng.uniform(0, 26) * K
    L = float(np.clip(rng.lognormal(np.log(70), 0.55), 18, 300)) * K; ang = np.pi / 2 + rng.uniform(-0.55, 0.55); bend = rng.uniform(-0.6, 0.6)
    w0 = rng.uniform(3.0, 7.5) * K; col = gcols[int(rng.integers(0, len(gcols)))] * rng.uniform(0.75, 1.1)
    t = np.linspace(0, 1, 9); a = ang + bend * t ** 1.5
    cx = x0 + np.cumsum(np.r_[0, np.cos(a[:-1]) * L / 8]); cy = y0 + np.cumsum(np.r_[0, np.sin(a[:-1]) * L / 8])
    nx, ny = -np.sin(a), np.cos(a); ww = w0 * (1 - t) ** 0.8 / 2
    poly = list(zip(cx + nx * ww, cy + ny * ww)) + list(zip(cx[::-1] - nx[::-1] * ww[::-1], cy[::-1] - ny[::-1] * ww[::-1]))
    for o in (-N, 0, N):
        if not (-50 * K < x0 + o < N + 50 * K): continue
        P = [((px + o) * S2, py * S2) for px, py in poly]
        dc.polygon(P, fill=tuple(int(c * 255) for c in np.clip(col, 0, 1))); dm.polygon(P, fill=255); dh.polygon(P, fill=6.0 + 7.0 * z)
cov = np.asarray(bm.resize((N, N), Image.BOX), np.float32) / 255
bcol = np.asarray(bc.resize((N, N), Image.BOX), np.float32) / 255 / np.maximum(cov[..., None], 1e-3)
bht = np.asarray(bh.resize((N, N), Image.BOX), np.float32) / np.maximum(cov, 1e-3)
alb = alb * (1 - cov[..., None]) + np.clip(bcol, 0, 1) * cov[..., None]
h = h * (1 - cov) + np.maximum(bht, h) * cov; r = r * (1 - cov) + 0.55 * cov; sss = np.maximum(sss, cov * 0.75); por = np.where(cov > 0.5, 0, por)
ao *= np.where(cov > 0, 1 - 0.25 * (1 - np.clip(dist / (25 * K), 0, 1)) * cov, 1)
save(finish(alb, h, r, ao, f0=10, por=por, sss=sss), OUT, 'grass_block_side')
