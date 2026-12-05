"""Build 2048/1024/512/256 from 4096 labPBR textures (decode -> filter -> re-encode)."""
import os, sys, glob, numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
ROOT = sys.argv[1]
TRANSLUCENT = {'ice', 'slime_block', 'honey_block_top', 'honey_block_side', 'honey_block_bottom', 'tinted_glass', 'frosted_ice_0', 'frosted_ice_1', 'frosted_ice_2', 'frosted_ice_3'}
def s2l(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def l2s(x): x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
b = lambda x: (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2]) * 0.25
def one(base4k):
    try: return _one(base4k)
    except Exception as e: return f'ERROR {base4k}: {e}'
def _one(base4k):
    rel = os.path.relpath(base4k, os.path.join(ROOT, '4096'))
    C = np.asarray(Image.open(base4k + '.png')); hasA = C.shape[-1] == 4
    rgb = s2l(C[..., :3].astype(np.float32) / 255); a = C[..., 3].astype(np.float32) / 255 if hasA else None
    n = np.asarray(Image.open(base4k + '_n.png')).astype(np.float32); s = np.asarray(Image.open(base4k + '_s.png')).astype(np.float32)
    nx, ny = n[..., 0] / 127.5 - 1, n[..., 1] / 127.5 - 1; nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    N3 = np.stack([nx, ny, nz], -1); ao = n[..., 2] / 255; hl = n[..., 3]
    r = 1 - s[..., 0] / 255; f0 = s[..., 1]; bl = s[..., 2]; em = np.where(s[..., 3] >= 255, 0, s[..., 3])
    res = C.shape[1]
    while res > 256:
        res //= 2
        if hasA:
            wa = b(a); rgb = b(rgb * a[..., None]) / np.maximum(wa[..., None], 1e-4); a = wa
        else: rgb = b(rgb)
        ns = b(N3); L = np.linalg.norm(ns, axis=-1, keepdims=True); N3 = ns / np.maximum(L, 1e-6); Ls = np.clip(L[..., 0], 1e-3, 1)
        r = np.clip((b(r ** 4) + (1 - Ls) / Ls) ** 0.25, 0.02, 1)
        met = b((f0 >= 230).astype(np.float32)); f0 = np.where(met >= 0.5, 255.0, np.round(b(np.where(f0 >= 230, 10, f0))))
        sf = b((bl >= 65).astype(np.float32)); bs = b(np.where(bl >= 65, bl, 0)) / np.maximum(sf, 1e-4); bp = b(np.where(bl < 65, bl, 0)) / np.maximum(1 - sf, 1e-4)
        bl = np.where(sf >= 0.5, np.round(bs), np.round(np.clip(bp, 0, 64)))
        ao = b(ao); hl = b(hl); em = b(em)
        p = os.path.join(ROOT, str(res), rel); os.makedirs(os.path.dirname(p), exist_ok=True)
        u8 = lambda x: np.clip(np.round(x), 0, 255).astype(np.uint8)
        col = u8(l2s(rgb) * 255)
        if hasA and os.path.basename(base4k) in TRANSLUCENT:          # smooth alpha (ice), not a cut-out
            Image.fromarray(np.dstack([col, np.clip(u8(a * 255), 1, 255)]), 'RGBA').save(p + '.png')
        elif hasA:
            A_ = np.where(a >= 0.5, 255, 0).astype(np.uint8); col = np.where(A_[..., None] == 0, 0, col)
            Image.fromarray(np.dstack([col, A_]), 'RGBA').save(p + '.png')
        else: Image.fromarray(col, 'RGB').save(p + '.png')
        Image.fromarray(np.dstack([u8((N3[..., 0] * .5 + .5) * 255), u8((N3[..., 1] * .5 + .5) * 255), u8(ao * 255), np.clip(u8(hl), 1, 255)]), 'RGBA').save(p + '_n.png')
        emo = np.where(em >= 0.5, np.clip(np.round(em), 1, 254), 255)
        Image.fromarray(np.dstack([u8((1 - r) * 255), u8(f0), u8(bl), u8(emo)]), 'RGBA').save(p + '_s.png')
    return rel
if __name__ == '__main__':
    bases = sorted(f[:-6] for f in glob.glob(os.path.join(ROOT, '4096', '**', '*_n.png'), recursive=True))
    if len(sys.argv) > 2: bases = [x for x in bases if os.path.basename(x) in sys.argv[2:]]
    with ProcessPoolExecutor(2) as ex:
        for r_ in ex.map(one, bases): print('mipped', r_, flush=True)
