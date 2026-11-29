"""Scan-based 1K block builder (work at 2048, 1 block = 1 m, output 1024, labPBR 1.3)."""
import os, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from common import ld, sst, lin2srgb, srgb2lin, down2, EXAG
N = int(os.environ.get('VN', '2048')); K = N / 2048.0; MMP = 1000.0 / N
def gray(a): return a.mean(-1) if a.ndim == 3 else a
def load(name, maps=('Diffuse', 'Rough', 'Displacement', 'AO')):
    d = ld(f'{name}_Diffuse_4k.png'); r = gray(ld(f'{name}_Rough_4k.png')); h = gray(ld(f'{name}_Displacement_4k.png'))
    try: ao = gray(ld(f'{name}_AO_4k.png'))
    except FileNotFoundError: ao = np.ones_like(r)
    return np.concatenate([d, r[..., None], h[..., None], ao[..., None]], -1).astype(np.float32)
def resize(a, n):
    return np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(a[..., i], np.float32), 'F').resize((n, n), Image.LANCZOS)) for i in range(a.shape[2])], -1)
def tile(src, ox, oy, S, m=None):
    """S x S px crop made seamless by cross-fading wrap margins, resized to N. S == full size -> scan is already seamless."""
    if S >= src.shape[0]: return resize(src, N)
    m = m or S // 9; r = src[oy:oy + S + m, ox:ox + S + m].copy(); w = sst(0, 1, (np.arange(m) + 0.5) / m)
    h = r[:, :S].copy(); h[:, :m] = r[:, S:S + m] * (1 - w[None, :, None]) + r[:, :m] * w[None, :, None]
    v = h[:S].copy(); v[:m] = h[S:S + m] * (1 - w[:, None, None]) + h[:m] * w[:, None, None]
    return resize(v, N)
def height_mm(d, depth, hp=80):
    if hp: d = d - ndi.gaussian_filter(d, hp * K, mode='wrap')
    lo, hi = np.percentile(d, [0.5, 99.5]); return (np.clip((d - lo) / (hi - lo), 0, 1) - 1) * depth
def cavity(h):
    ao = np.ones_like(h)
    for s, k in ((2, 0.10), (8, 0.06), (30, 0.035), (90, 0.02)): ao *= np.exp(-k * np.maximum(ndi.gaussian_filter(h, s * K, mode='wrap') - h, 0) * EXAG)
    return ao
def desat(rgb, k):
    l = rgb.mean(-1, keepdims=True); return l + (rgb - l) * k
def finish(alb, h, rough, ao, f0=10.0, por=0.0, sss=0.0, alpha=None, emis=None):
    gy, gx = np.gradient(h * EXAG); gx /= MMP; gy /= MMP
    nrm = np.stack([-gx, -gy, np.ones_like(gx)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    full = lambda v: np.broadcast_to(np.asarray(v, np.float32), h.shape).astype(np.float32)
    m = dict(alb=np.clip(alb, 0, 1), nrm=nrm, rough=np.clip(rough, 0.05, 1), ao=np.clip(ao * cavity(h), 0.05, 1), h=h, f0=full(f0), por=full(por))
    m['sss'] = full(sss); m['alpha'] = alpha; m['emis'] = emis
    return m
def save(m, out, name):
    p = os.path.join(out, str(m['h'].shape[0]), 'assets/minecraft/textures/block', name); os.makedirs(os.path.dirname(p), exist_ok=True)
    u8 = lambda x: np.clip(np.round(x * 255), 0, 255).astype(np.uint8)
    if m['alpha'] is None: Image.fromarray(u8(m['alb']), 'RGB').save(p + '.png')
    else: Image.fromarray(np.dstack([u8(m['alb']), np.where(m['alpha'] > 0.5, 255, 0).astype(np.uint8)]), 'RGBA').save(p + '.png')
    lev = 255 - (m['h'].max() - m['h']) * EXAG / (250.0 / 255.0)
    Image.fromarray(np.dstack([u8(m['nrm'][..., 0] * .5 + .5), u8(m['nrm'][..., 1] * .5 + .5), u8(m['ao']), np.clip(np.round(lev), 1, 255).astype(np.uint8)]), 'RGBA').save(p + '_n.png')
    blue = np.where(m['sss'] >= 0.25, np.round(65 + np.clip(m['sss'], 0, 1) * 190), np.clip(m['por'], 0, 64))
    em = m.get('emis'); ea = np.full(lev.shape, 255, np.uint8) if em is None else np.where(em > 0.02, np.clip(np.round(em * 254), 1, 254), 255).astype(np.uint8)
    Image.fromarray(np.dstack([u8(1 - m['rough']), np.clip(np.round(m['f0']), 0, 255).astype(np.uint8), blue.astype(np.uint8), ea]), 'RGBA').save(p + '_s.png')
    if m['alpha'] is not None:
        C = np.array(Image.open(p + '.png')); C[..., :3] = np.where(C[..., 3:4] == 0, 0, C[..., :3]); Image.fromarray(C).save(p + '.png')
    print('saved', name, m['h'].shape[0], flush=True)
