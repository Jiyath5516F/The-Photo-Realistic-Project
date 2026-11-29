import numpy as np, json, os, sys, uuid
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
SRC, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
ld16 = lambda k: (np.asarray(Image.open(f'{SRC}/wp_{k}.png'), np.float32) / 65535)
dif = np.asarray(Image.open(f'{SRC}/wp_Diffuse.png').convert('RGB'), np.float32) / 255
rgh, dsp, ao = ld16('Rough'), ld16('Displacement'), ld16('AO')
S = dif.shape[0]
DBG = {'raw': {}, 'rows': [], 'rows_nojoint': []}
KEEP = 0.2
stack = np.concatenate([dif, rgh[..., None], dsp[..., None], ao[..., None]], -1)   # 6 channels
del dif, rgh, ao

# --- track every real gap across the width so boards can be cut exactly mid-gap
G = [0, 558, 1026, 1521, 1939, 2360, 2852, 3269, 3689]
xs_blk = np.arange(0, S, 128)
def track(g):
    ys = []
    for x0 in xs_blk:
        rows = (g + np.arange(-30, 31)) % S
        ys.append(g - 30 + int(np.argmin(dsp[rows, x0:x0 + 128].mean(1))))
    ys = np.array(ys, np.float64)
    ys = np.convolve(np.r_[ys[-2:], ys, ys[:2]], np.ones(5) / 5, 'valid')   # periodic smoothing
    return np.interp(np.arange(S), np.r_[xs_blk + 64 - S, xs_blk + 64, xs_blk + 64 + S], np.r_[ys, ys, ys])
T_ = [track(g) for g in G] + [track(G[0]) + S]

def board(i):
    """Rectified strip of board i, from the middle of the gap above to the middle of the gap below."""
    a, b = T_[i], T_[i + 1]
    H = int(round((b - a).mean()))
    f = (a[None, :] + (np.arange(H)[:, None] / H) * (b - a)[None, :])
    f0 = np.floor(f).astype(int); w = (f - f0)[..., None]
    cols = np.arange(S)[None, :]
    st = stack[f0 % S, cols] * (1 - w) + stack[(f0 + 1) % S, cols] * w
    # anti-repetition: flatten large worn blotches along the board, keep the board's own tone and all fine detail
    DBG['raw'][i] = st[..., :3].copy()
    lum = st[..., :3].mean(-1).astype(np.float32)
    inner = lum[30:H - 30]
    small = Image.fromarray(inner, 'F').resize((S // 96, 4), Image.BOX)
    low = np.asarray(small.resize((S, H - 60), Image.BICUBIC), np.float64)
    low = np.concatenate([np.repeat(low[:1], 30, 0), low, np.repeat(low[-1:], 30, 0)], 0)
    m = inner.mean(); fac = (m + KEEP * (low - m)) / np.maximum(low, 1e-3)
    st[..., :3] *= fac[..., None].astype(np.float32)
    return st

# gap cross-section (from a very straight gap) used for the end joints
gy = 2360; P = 30
dd = dsp[gy - P:gy + P + 1].mean(1); core = (dd < dd.min() + 0.5 * (np.median(dsp) - dd.min())).sum() / 2
print('gap half-width px', core)

rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 3)
pick = [1, 5, 3, 7]
strips = [board(i) for i in pick]
Hs = [s.shape[0] for s in strips]; T = sum(Hs); print('board heights', Hs, 'tile', T)
joints = [0.16, 0.66, 0.40, 0.88]
sst = lambda a, b, t: (lambda q: q * q * (3 - 2 * q))(np.clip((t - a) / (b - a), 0, 1))
rows = []
for r, (st, H) in enumerate(zip(strips, Hs)):
    ox = int(rng.integers(0, S)); xj = int(joints[r] * T)
    x = np.arange(T)
    row = st[:, (ox + (x - xj) % T) % S]
    DBG['rows_nojoint'].append(row[..., :3].copy())
    # end joint: a real gap, rotated to vertical, laid over the cut
    cx = int(rng.integers(0, S - H))
    patch = np.transpose(stack[gy - P:gy + P + 1, cx:cx + H], (1, 0, 2))   # H x (2P+1) x 6
    patch = patch * (row[:, max(xj - P - 12, 0):xj - P, :].mean((0, 1)) + row[:, xj + P:xj + P + 12, :].mean((0, 1))) / 2 \
            / (patch[:, [0, 1, 2, -3, -2, -1], :].mean((0, 1)) + 1e-6)   # match wood tone around the joint
    dx = np.abs(np.arange(-P, P + 1))
    ah = 1 - sst(core + 6, P, dx)
    vy = np.minimum(np.arange(H) + 0.5, H - 0.5 - np.arange(H))
    av = sst(core * 0.6, core + 4, vy)                 # keep the horizontal gaps intact where they cross
    a = (av[:, None] * ah[None, :])[..., None]
    c0, c1 = xj - P, xj + P + 1
    idx = np.arange(c0, c1) % T
    row[:, idx] = row[:, idx] * (1 - a) + patch * a
    rows.append(row)
    DBG['rows'].append(dict(board=pick[r], ox=ox, xj=xj, cx=cx, H=H))
tile = np.concatenate(rows, 0)
DBG['tile_joint'] = tile[..., :3].copy()
del stack

def rs(a, n):
    return np.asarray(Image.fromarray(a.astype(np.float32), 'F').resize((n, n), Image.LANCZOS), np.float32)
out = np.stack([rs(tile[..., k], N) for k in range(6)], -1)
col, rou, hgt, occ = out[..., :3], out[..., 3], out[..., 4], out[..., 5]
col = col * (0.8 + 0.2 * np.clip(occ, 0, 1))[..., None]    # light cavity occlusion
print('scan mean', (col.reshape(-1, 3).mean(0) * 255).round())
g = np.array([1.30, 1.31, 1.27])                      # exposure lift towards natural light oak
col = col * g; col = np.where(col > 0.7, 0.7 + 0.3 * np.tanh((col - 0.7) / 0.3), col)   # soft shoulder
print('mean colour', (col.reshape(-1, 3).mean(0) * 255).round(), 'p99.5', (np.percentile(col, 99.5) * 255).round())
lo, hi = np.percentile(hgt, [0.5, 99.5]); hgt = np.clip((hgt - lo) / (hi - lo), 0, 1)

blk = f'{OUT}/pack/textures/blocks'; os.makedirs(blk, exist_ok=True)
sv = lambda a, n, m: Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8), m).save(f'{blk}/{n}')
sv(col, 'planks_oak.png', 'RGB')
sv(np.stack([0 * rou, 0 * rou, rou], -1), 'planks_oak_mer.png', 'RGB')
sv(hgt, 'planks_oak_heightmap.png', 'L')
json.dump({"format_version": "1.16.100", "minecraft:texture_set": {"color": "planks_oak",
    "metalness_emissive_roughness": "planks_oak_mer", "heightmap": "planks_oak_heightmap"}},
    open(f'{blk}/planks_oak.texture_set.json', 'w'), indent=2)
json.dump({"format_version": 2,
  "header": {"name": f"Photoreal Oak Planks {N}x", "description": "Photoscanned PBR oak planks (Vibrant Visuals / RTX). Scan: Wood Planks, Poly Haven (CC0)",
             "uuid": str(uuid.uuid4()), "version": [1, 2, 0], "min_engine_version": [1, 21, 0]},
  "modules": [{"type": "resources", "uuid": str(uuid.uuid4()), "version": [1, 2, 0]}],
  "capabilities": ["pbr"]}, open(f'{OUT}/pack/manifest.json', 'w'), indent=2)
Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).resize((256, 256), Image.LANCZOS).save(f'{OUT}/pack/pack_icon.png')
np.save(f'{OUT}/maps.npy', np.dstack([col, rou, hgt]))
print('rough range', rou.min().round(2), rou.max().round(2))

import pickle
DBG['tracks'] = {i: (T_[i][::16].tolist(), T_[i + 1][::16].tolist()) for i in pick}
DBG['T'] = T; DBG['S'] = S; DBG['gy'] = gy; DBG['P'] = P; DBG['G'] = G
DBG['strips_flat'] = {i: s_[..., :3] for i, s_ in zip(pick, strips)}
sm = lambda a, f: np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((a.shape[1] // f, a.shape[0] // f), Image.LANCZOS))
out_d = {'rows': DBG['rows'], 'tracks': DBG['tracks'], 'T': T, 'S': S, 'gy': gy, 'P': P, 'G': G, 'pick': pick,
         'raw': {i: sm(DBG['raw'][i], 4) for i in pick}, 'flat': {i: sm(DBG['strips_flat'][i], 4) for i in pick},
         'nojoint': sm(np.concatenate(DBG['rows_nojoint'], 0), 2), 'joint': sm(DBG['tile_joint'], 2)}
pickle.dump(out_d, open(f'{OUT}/dbg.pkl', 'wb'))
