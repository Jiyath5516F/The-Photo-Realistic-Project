import numpy as np, json, os, sys, uuid
from PIL import Image
SRC, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])

dif = np.asarray(Image.open(f'{SRC}/owp_Diffuse.png').convert('RGB'), np.float64) / 255
rgh = np.asarray(Image.open(f'{SRC}/owp_Rough.png').convert('L'), np.float64) / 255
dsp = np.asarray(Image.open(f'{SRC}/owp_Displacement.png'), np.float64); dsp = (dsp - dsp.min()) / np.ptp(dsp)
S = dif.shape[0]
seams = [-5, 165, 318, 474, 630, 791, 951, 1126, 1291, 1429, 1569, 1727, 1912, 2043]
boards = [(seams[i] + 7, seams[i + 1] - 7) for i in range(len(seams) - 1)]
PH = N // 4
joints = [[0.156], [0.656], [0.375, 0.82], [0.47]]
rng = np.random.default_rng(5)
order = list(rng.permutation(len(boards)))

def resize(a, w, h):
    if a.ndim == 3:
        return np.stack([resize(a[..., i], w, h) for i in range(3)], -1)
    return np.asarray(Image.fromarray(a.astype(np.float32), 'F').resize((w, h), Image.LANCZOS), np.float64)

col = np.zeros((N, N, 3)); hgt = np.zeros((N, N)); rou = np.zeros((N, N)); edge = np.full((N, N), 1e9)
for row, js in enumerate(joints):
    js = sorted(int(round(f * N)) for f in js)
    for bi, j in enumerate(js):
        W = (js[(bi + 1) % len(js)] - j) % N or N
        y0, y1 = boards[order.pop()]
        sc = (y1 - y0) / PH
        sw = int(W * sc); ox = int(rng.integers(0, S))
        cols = (ox + np.arange(sw)) % S          # the scan tiles horizontally, so wrap
        sl = (slice(y0, y1), cols)
        c, r, d = resize(dif[sl], W, PH), resize(rgh[sl], W, PH), resize(dsp[sl], W, PH)
        if rng.random() < 0.5: c, r, d = c[:, ::-1], r[:, ::-1], d[:, ::-1]
        c = c * (1 + rng.uniform(-0.11, 0.08)) * np.array([1, 1 + rng.uniform(-0.03, 0.02), 1 + rng.uniform(-0.07, 0.04)])
        d = (d - d.mean()) / (d.std() + 1e-6)
        xs = (j + np.arange(W)) % N; ys = row * PH + np.arange(PH)
        lum = c.mean(-1); lz = (lum - lum.mean()) / (lum.std() + 1e-6)
        r = np.clip(0.75 - 0.05 * d - 0.05 * lz, 0.6, 0.95)   # scan rough map is flat; pores/dark grain rougher
        col[np.ix_(ys, xs)] = c; rou[np.ix_(ys, xs)] = r; hgt[np.ix_(ys, xs)] = np.clip(0.5 + 0.18 * d, 0, 1)
        vv, uu = np.mgrid[0:PH, 0:W].astype(np.float64)
        edge[np.ix_(ys, xs)] = np.minimum(np.minimum(vv + 0.5, PH - 0.5 - vv), np.minimum(uu + 0.5, W - 0.5 - uu) * 1.2)

# gentle grade from the scan's stained-floor tone towards natural, unfinished oak
m = col.reshape(-1, 3).mean(0); print('scan mean', (m * 255).round())
target = np.array([168, 128, 86]) / 255
col = col * (0.6 * target / m + 0.4)
px = N / 256.0
sst = lambda a, b, t: (lambda q: q*q*(3-2*q))(np.clip((t - a) / (b - a), 0, 1))
gap = 1 - sst(0.0, 0.9 * px, edge)             # thin dark joint
bevel = sst(0.0, 2.6 * px, edge)               # small eased edge
occl = 1 - 0.22 * (1 - sst(0.0, 4.0 * px, edge))
col = col * occl[..., None]
col = col * (1 - gap[..., None]) + np.array([0.20, 0.14, 0.08]) * gap[..., None]
hgt = bevel * (0.88 + 0.12 * hgt)
rou = np.clip(rou * (1 - gap) + gap, 0, 1)
col = np.clip(col, 0, 1)

blk = f'{OUT}/pack/textures/blocks'; os.makedirs(blk, exist_ok=True)
sv = lambda a, n, m: Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8), m).save(f'{blk}/{n}')
sv(col, 'planks_oak.png', 'RGB')
sv(np.stack([0*rou, 0*rou, rou], -1), 'planks_oak_mer.png', 'RGB')
sv(hgt, 'planks_oak_heightmap.png', 'L')
json.dump({"format_version": "1.16.100", "minecraft:texture_set": {"color": "planks_oak",
    "metalness_emissive_roughness": "planks_oak_mer", "heightmap": "planks_oak_heightmap"}},
    open(f'{blk}/planks_oak.texture_set.json', 'w'), indent=2)
json.dump({"format_version": 2,
  "header": {"name": "Realistic Oak Planks", "description": f"{N}x photoscanned PBR oak planks (Vibrant Visuals / RTX). Scan: Oak Wood Planks by Dimitrios Savva, Poly Haven (CC0)",
             "uuid": str(uuid.uuid4()), "version": [1, 1, 0], "min_engine_version": [1, 21, 0]},
  "modules": [{"type": "resources", "uuid": str(uuid.uuid4()), "version": [1, 1, 0]}],
  "capabilities": ["pbr"]}, open(f'{OUT}/pack/manifest.json', 'w'), indent=2)
Image.fromarray((col[:N//2, N//4:3*N//4] * 255).astype(np.uint8)).resize((256, 256), Image.LANCZOS).save(f'{OUT}/pack/pack_icon.png')

# preview: 2x2 tiled colour | same lit with height relief
g = hgt * 3 * (256 / N) * 2
gx = (np.roll(g, -1, 1) - np.roll(g, 1, 1)) / 2 * (N / 256); gy = (np.roll(g, -1, 0) - np.roll(g, 1, 0)) / 2 * (N / 256)
n = np.stack([-gx, gy, np.ones_like(gx)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
L = np.array([-0.45, 0.55, 0.7]); L /= np.linalg.norm(L)
lit = np.clip(col * (0.3 + 0.85 * np.clip(n @ L, 0, 1))[..., None], 0, 1)
t2 = lambda a: np.tile(a, (2, 2, 1))
pv = np.concatenate([t2(col), np.ones((2 * N, 12, 3)), t2(lit)], 1)
Image.fromarray((pv * 255).astype(np.uint8)).save(f'{OUT}/preview.png')
print('mean colour', (col.reshape(-1, 3).mean(0) * 255).round())
