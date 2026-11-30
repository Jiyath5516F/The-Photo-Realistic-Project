import numpy as np
from common import *

PICKS = [[1, 5, 3, 7], [2, 6, 4, 8], [0, 3, 6, 1], [5, 8, 2, 4], [7, 1, 4, 6]]
P = 34                                     # half-width of the joint patch (out px)

def gap_patch(rng, H):
    """A real gap between two scanned boards (bottom of board i + top of board i+1), rotated to vertical: H x (2P+1) x 6."""
    i = int(rng.integers(1, 8)); b0, b1 = board(i), board(i + 1)
    cx = int(rng.integers(0, b0.shape[1] - H))
    g = np.concatenate([np.asarray(b0[-P:, cx:cx + H], np.float32), np.asarray(b1[:P + 1, cx:cx + H], np.float32)], 0)
    return np.transpose(g, (1, 0, 2))

def planks_tile(v, seed=None):
    rng = np.random.default_rng(1000 + v if seed is None else seed)
    picks = list(PICKS[v % len(PICKS)]); rng.shuffle(picks)   # own board order and joints per wood type
    Hs = [board(i).shape[0] for i in picks]; T = sum(Hs)
    rows = []; prev = []
    for r, (bi, H) in enumerate(zip(picks, Hs)):
        nj = 1 if rng.random() < 0.55 else 2
        for _ in range(100):                   # joints >= 35 % apart, never lined up with the row above
            j1 = rng.random(); fr = [j1] if nj == 1 else [j1, (j1 + rng.uniform(0.38, 0.62)) % 1.0]
            if all(min(abs(a - b), 1 - abs(a - b)) > 0.12 for a in fr for b in prev): break
        prev = fr
        js = sorted(int(j * T) for j in fr)
        x = np.arange(T); row = np.empty((H, T, 6), np.float32)
        Wb = board(bi).shape[1]
        for k, j in enumerate(js):            # each segment between joints is its own piece of board
            j2 = js[(k + 1) % nj] if nj > 1 else j + T
            seg = (x - j) % T < ((j2 - j) % T or T)
            ox = int(rng.integers(0, Wb))
            cols = (ox + (x[seg] - j) % T) % Wb
            row[:, seg] = np.asarray(board(bi)[:, cols], np.float32)
        for j in js:                           # real gap rotated 90 deg over each hard cut
            patch = gap_patch(rng, H)
            l = row[:, max(j - P - 14, 0):max(j - P, 1), :3].mean((0, 1)); rr = row[:, (j + P) % T:(j + P) % T + 14, :3].mean((0, 1))
            edge = patch[:, list(range(6)) + list(range(-6, 0)), :3].mean((0, 1))
            patch[..., :3] *= ((l + rr) / 2 / np.maximum(edge, 1e-4))
            dx = np.abs(np.arange(-P, P + 1)); ah = 1 - sst(10, P, dx)
            vy = np.minimum(np.arange(H) + 0.5, H - 0.5 - np.arange(H)); av = sst(8, 22, vy)
            a = (av[:, None] * ah[None, :])[..., None]
            idx = np.arange(j - P, j + P + 1) % T
            row[:, idx] = row[:, idx] * (1 - a) + patch * a
        rows.append(row)
    tile = np.concatenate(rows, 0)
    return resize(tile, R, R)

def make(v, outroot):
    t = planks_tile(v)
    cv = Canvas(); A = cv.a
    A[..., 0:3] = t[..., 0:3]; A[..., CH['rough']] = t[..., 3]; A[..., CH['h']] = t[..., 4]; A[..., CH['ao']] = t[..., 5]
    m = finalize(cv)
    name = 'oak_planks' if v == 0 else f'vibe/oak_planks_v{v + 1}'
    save_all_res(m, outroot, f'assets/minecraft/textures/block/{name}')
    return m

if __name__ == '__main__':
    import sys
    make(int(sys.argv[1]), sys.argv[2])
