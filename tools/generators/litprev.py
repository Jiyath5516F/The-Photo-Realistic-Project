"""Rough PBR preview straight from labPBR files: GGX sun + sky ambient, metals use albedo as F0, height-field shadows."""
import sys, numpy as np
from PIL import Image
def s2l(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def l2s(x): x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
def lit(base, sun=(-0.55, -0.45, 0.70), exposure=1.0):
    alb = s2l(np.asarray(Image.open(base + '.png').convert('RGB'), np.float32) / 255)
    n = np.asarray(Image.open(base + '_n.png'), np.float32) / 255; s = np.asarray(Image.open(base + '_s.png'), np.float32)
    N_ = n.shape[0]
    nx, ny = n[..., 0] * 2 - 1, n[..., 1] * 2 - 1; nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    Nv = np.stack([nx, ny, nz], -1)                       # image space, y down (DirectX)
    ao = n[..., 2]; depth = (1 - n[..., 3]) * 0.25 * N_   # px
    rough = (1 - s[..., 0] / 255) ** 2; metal = s[..., 1] >= 230
    f0 = np.where(metal[..., None], alb, (s[..., 1] / 255)[..., None])
    L = np.array(sun, np.float32); L /= np.linalg.norm(L); V = np.array([0, 0, 1.0], np.float32); H = (L + V) / np.linalg.norm(L + V)
    NL = np.clip(Nv @ L, 0, 1); NH = np.clip(Nv @ H, 0, 1); NV = np.clip(Nv @ V, 1e-3, 1)
    a2 = np.maximum(rough ** 2, 1e-4); D = a2 / (np.pi * (NH * NH * (a2 - 1) + 1) ** 2)
    k = (np.sqrt(a2) + 1) ** 2 / 8; G = NL / (NL * (1 - k) + k) * NV / (NV * (1 - k) + k)
    F = f0 + (1 - f0) * (1 - max(float(H @ V), 0)) ** 5
    spec = (D * G / (4 * NV * np.maximum(NL, 1e-3)))[..., None] * F
    # height-field shadows towards the sun
    hgt = -depth; sh = np.ones_like(hgt); step = max(N_ // 512, 1); slope = L[2] / np.linalg.norm(L[:2])
    for t in range(1, 64):
        dx, dy = int(round(-L[0] / np.linalg.norm(L[:2]) * t * step)), int(round(-L[1] / np.linalg.norm(L[:2]) * t * step))
        occ = np.roll(np.roll(hgt, dy, 0), dx, 1) - (hgt + slope * t * step)
        sh = np.minimum(sh, np.clip(1 - occ / 1.5, 0, 1))
    sunc = np.array([1.0, 0.95, 0.88]) * 3.0; sky = np.array([0.55, 0.65, 0.8]) * 0.55
    diff = alb * (~metal)[..., None] / np.pi * NL[..., None] * sunc * sh[..., None]
    amb = alb * (~metal)[..., None] * sky * ao[..., None] * (0.6 + 0.4 * nz[..., None])
    env = f0 * (np.array([0.5, 0.55, 0.62]) * (0.5 + 0.5 * (1 - np.sqrt(rough)))[..., None]) * ao[..., None]
    col = (diff + spec * NL[..., None] * sunc * sh[..., None] + amb + env) * exposure
    col = col / (1 + col * 0.35)                          # gentle tonemap
    return (l2s(col) * 255).astype(np.uint8)
if __name__ == '__main__':
    out = sys.argv[2]; Image.fromarray(lit(sys.argv[1])).save(out)
