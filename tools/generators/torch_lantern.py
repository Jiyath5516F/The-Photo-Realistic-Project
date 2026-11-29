"""Torch + lantern texture atlases (labPBR, 1K, emissive) and Java block models. 16 model units = 1024 px = 1 block."""
import os, sys, json, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from table import *
import scanlib
OUT = sys.argv[1]; which = sys.argv[2]
U = 62.5                                   # mm per model unit on the 4096 canvas (16 units = 1000 mm)
rng = np.random.default_rng({'torch': 21, 'lantern': 22}[which])
cv = Canvas(); n = cv.n; A = cv.a
A[..., CH['h']] = 0.0
alpha = np.zeros((n, n), np.float32); emis = np.zeros((n, n), np.float32); sss = np.zeros((n, n), np.float32)
yv, xv = (np.mgrid[0:n, 0:n] + 0.5) * MM / U        # canvas coords in model units
def rect(u0, v0, u1, v1): return (xv >= u0) & (xv < u1) & (yv >= v0) & (yv < v1)
def nz(seed, feat, sx=1.0, sy=1.0):
    return sample_wrap(noise_tex(seed, 1024, feat), xv * 64 * sx, yv * 64 * sy)[..., 0]

def wood_into(region_units, orient, tint=(1, 1, 1)):
    u0, v0, u1, v1 = region_units
    m = fill_part(cv, rng, (u0 * U, v0 * U, u1 * U, v1 * U), orient, 0.0, R_=1.0, tint=tint)
    alpha[m] = 1
    return m

def iron(m, rust=0.25, base=(0.13, 0.12, 0.11)):
    """Blackened wrought iron: dark oxide (dielectric), worn steel highlights, rust in patches."""
    n1, n2 = nz(61, 6.0), nz(62, 7.0)
    r = sample_wrap(scan_at_scale('rust_coarse_01', 2200, crop_px=1200), xv * 64 * 2.0, yv * 64 * 2.0)
    rustm = sst(1.9 - rust * 1.2, 2.4 - rust * 1.2, n2 + 0.3 * n1)
    wear = sst(2.5, 2.9, n1)
    c = np.array(base) * (1 + 0.15 * n1[..., None])
    c = c * (1 - wear[..., None]) + STEEL_SRGB * 0.85 * wear[..., None]
    c = c * (1 - rustm[..., None]) + r[..., :3] * rustm[..., None]
    A[m, 0:3] = c[m]; A[m, CH['rough']] = (0.55 - 0.2 * wear + 0.35 * rustm)[m]
    A[m, CH['f0']] = np.where(wear > 0.5, 255, np.where(rustm > 0.5, 12, 10))[m]; A[m, CH['por']] = np.where(rustm > 0.5, 8, 0)[m]
    A[m, CH['h']] += (0.3 * n1 + 0.4 * rustm * r[..., 4])[m]
    alpha[m] = 1

def bevel(m, depth, R_):
    d = ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] * MM
    A[m, CH['h']] += (-depth * (1 - np.clip(d / R_, 0, 1)) ** 2)[m]

def flame(region):
    u0, v0, u1, v1 = region; w, hgt = u1 - u0, v1 - v0
    s = (xv - (u0 + u1) / 2) / (w / 2); t = (v1 - yv) / hgt               # s across -1..1, t 0 bottom .. 1 top
    inr = rect(*region)
    turb = nz(71, 14.0, 1.0, 0.4) * 0.035 + nz(72, 6.0, 1, 0.5) * 0.012
    tongue = 0.06 * np.sin(t * 4.5 + 0.8) * t ** 1.5
    width = 0.62 * np.clip(np.sin(np.pi * np.clip(t, 0, 1) ** 0.62), 0, 1) ** 0.9 * (1 - np.clip(t, 0, 1)) ** 0.25
    d = np.abs(s + tongue + turb) / np.maximum(width, 1e-3)
    I = np.clip(1 - d, 0, 1) ** 0.75 * sst(0.0, 0.08, t) * inr
    core = sst(0.45, 0.85, I) * sst(0.75, 0.25, t)
    col = np.array([0.95, 0.28, 0.05]) * (1 - sst(0.15, 0.5, I))[..., None] + np.array([1.0, 0.62, 0.16]) * sst(0.15, 0.5, I)[..., None]
    col = col * (1 - core[..., None]) + np.array([1.0, 0.93, 0.72]) * core[..., None]
    blue = sst(0.18, 0.02, t) * sst(0.2, 0.6, I) * (1 - core)
    col = col * (1 - blue[..., None]) + np.array([0.35, 0.5, 1.0]) * blue[..., None]
    m = I > 0.13
    A[m, 0:3] = col[m]; A[m, CH['rough']] = 0.9; A[m, CH['f0']] = 10; A[m, CH['por']] = 0; A[m, CH['h']] = 0
    alpha[m] = 1; emis[m] = np.clip(0.35 + 0.75 * I, 0, 1)[m]

if which == 'torch':
    # --- handle (stick), 1.5 x 8.5 units: real oak, charred towards the head
    st = rect(0, 0, 1.5, 8.5); wood_into((0, 0, 1.5, 8.5), 'v', tint=(0.92, 0.85, 0.78))
    char = sst(3.2, 0.6, yv) * st                                           # v = 0 is the top of the face
    crack = np.abs(nz(81, 2.5, 1.0, 0.6)) < 0.18
    A[..., 0:3] = np.where(char[..., None] > 0, A[..., 0:3] * (1 - 0.88 * char[..., None]) + 0.02 * char[..., None], A[..., 0:3])
    A[..., CH['rough']] = np.where(st, A[..., CH['rough']] * (1 - char) + 0.95 * char, A[..., CH['rough']])
    A[..., CH['h']] -= 0.6 * (crack * char)
    emb = (crack & (yv < 1.0) & st).astype(np.float32) * sst(1.0, 0.1, yv)
    emis = np.maximum(emis, emb * 0.6); A[emb > 0.2, 0:3] = np.array([1.0, 0.42, 0.08])
    bevel(st, 1.2, 4)
    # --- stick bottom (end grain)
    wood_into((1.5, 0, 3, 1.5), 'h', tint=(0.7, 0.6, 0.5))
    # --- head: pitch-soaked rag wrapped round the stick, 2.5 x 3 units sides, 2.5 x 2.5 top/bottom
    L = scan_at_scale('brown_leather', 400)
    for reg in ((3, 0, 5.5, 3), (5.5, 0, 8, 2.5), (3, 3, 5.5, 5.5)):
        m = rect(*reg); s = sample_wrap(L, xv * 64, yv * 64)
        wrap = 0.5 + 0.5 * np.sin((xv * 0.6 + yv) * 2 * np.pi / 0.55)          # diagonal wraps of cloth
        pitch = sst(-0.2, 0.6, nz(82, 8.0))
        c = s[..., :3] * np.array([0.45, 0.36, 0.3]) * (0.55 + 0.45 * wrap[..., None])
        c = c * (1 - 0.75 * pitch[..., None])
        A[m, 0:3] = c[m]; A[m, CH['rough']] = (0.8 - 0.45 * pitch)[m]; A[m, CH['f0']] = 10; A[m, CH['por']] = 0
        A[m, CH['h']] = (1.6 * wrap + 0.4 * s[..., 4])[m]; alpha[m] = 1
        bevel(m, 1.5, 6)
    # embers: glowing on the head top and the upper rim of the sides
    for reg, falloff in (((5.5, 0, 8, 2.5), None), ((3, 0, 5.5, 3), 1.3)):
        m = rect(*reg); e = sst(0.9, 1.9, nz(83, 3.0) + 0.6 * nz(84, 12.0))
        if falloff: e = e * sst(falloff, 0.0, yv)
        else: e = np.maximum(e, 0.35 * sst(1.4, 0.2, np.hypot(xv - 6.75, yv - 1.25)))
        e = e * m
        A[..., 0:3] = np.where(e[..., None] > 0.05, A[..., 0:3] * (1 - e[..., None]) + np.array([1.0, 0.38, 0.06]) * e[..., None], A[..., 0:3])
        emis = np.maximum(emis, e * 0.85)
    flame((8, 0, 13, 6.5))
else:
    # --- horn panes (6 x 7): amber, mottled, lit from inside by the candle; framed by iron straps
    P = rect(0, 0, 6, 7)
    mot = nz(91, 14.0) * 0.6 + nz(92, 4.0) * 0.4
    horn = np.array([0.88, 0.62, 0.30]) * (1 + 0.12 * mot[..., None])
    A[P, 0:3] = horn[P]; A[P, CH['rough']] = (0.35 + 0.08 * mot)[P]; A[P, CH['f0']] = 10; A[P, CH['por']] = 0
    A[P, CH['h']] = 0.2 * mot[P]; alpha[P] = 1; sss[P] = 0.8
    glow = np.exp(-(((xv - 3.0) / 1.35) ** 2 + ((yv - 4.1) / 2.0) ** 2))
    fl = np.exp(-(((xv - 3.0) / 0.35) ** 2 + ((yv - 3.6) / 0.9) ** 2))      # candle flame silhouette behind the horn
    emis = np.where(P, np.clip(0.18 + 0.55 * glow + 0.35 * fl + 0.05 * mot, 0, 1), emis)
    A[P, 0:3] = (horn * (1 + 0.25 * fl[..., None]))[P]
    fr = P & ((xv < 0.4) | (xv > 5.6) | (yv < 0.45) | (yv > 6.55) | (np.abs(xv - 3) < 0.12))
    iron(fr, 0.25); A[fr, CH['h']] += 1.5; emis[fr] = 0
    for (cx, cy) in [(0.2, 0.25), (5.8, 0.25), (0.2, 6.75), (5.8, 6.75), (3, 0.25), (3, 6.75)]:
        draw(cv, Xf(cx * U, cy * U, 0), [(circle(0, 0, 0.11 * U), 1)], mat_iron_nail(rng), 1.2, 0.11 * U)
    # --- post, plates, cap, chimney: wrought iron
    for reg in ((6, 0, 6.75, 7), (0, 7, 7, 14), (0, 14, 7, 15), (7, 8, 12, 9.5), (7, 9.5, 12, 14.5), (12, 0, 15, 1), (12, 1, 15, 4)):
        m = rect(*reg); iron(m, rust=rng.uniform(0.15, 0.4)); bevel(m, 0.8, 3)
    for (cx, cy) in [(0.5, 7.5), (6.5, 7.5), (0.5, 13.5), (6.5, 13.5)]:
        draw(cv, Xf(cx * U, cy * U, 0), [(circle(0, 0, 0.16 * U), 1)], mat_iron_nail(rng), 1.5, 0.16 * U)
    ring = rect(7, 9.5, 12, 14.5) & (np.abs(np.hypot(xv - 9.5, yv - 12) - 1.6) < 0.0)
    for k in range(8):                                                       # vent holes round the cap top
        a = k * np.pi / 4; hx, hy = 9.5 + 1.55 * np.cos(a), 12 + 1.55 * np.sin(a)
        hm = np.hypot(xv - hx, yv - hy) < 0.28
        A[hm, 0:3] = np.array([0.03, 0.025, 0.02]); A[hm, CH['h']] -= 3; emis[hm] = 0.25
    hm = np.hypot(xv - 13.5, yv - 2.5) < 0.9                                 # chimney opening
    A[hm, 0:3] = np.array([0.02, 0.015, 0.01]); A[hm, CH['h']] -= 4; emis[hm] = 0.35
    # --- bail handle (4 x 4): a wire arc, cutout
    ee = np.hypot((xv - 14) / 1.72, (yv - 8.0) / 3.55); wdt = 0.26 / 1.72      # tall wire arc whose ends reach the cap
    bail = rect(12, 4, 16, 8) & (np.abs(ee - 1) < wdt) & (yv < 8.0)
    iron(bail, 0.2); A[bail, CH['h']] += 2.0 * np.sqrt(np.clip(1 - ((ee - 1) / wdt) ** 2, 0, 1))[bail]
    # --- chain (3 x 5.5): alternating face-on oval links and edge-on links
    ch = np.zeros((n, n), bool); prof = np.zeros((n, n), np.float32)
    for k in range(5):
        cy = 0.6 + k * 1.1
        if k % 2 == 0:
            e = np.hypot((xv - 8.5) / 0.75, (yv - cy) / 0.62); mk = rect(7, 0, 10, 5.5) & (np.abs(e - 1) < 0.28)
            prof = np.where(mk, np.sqrt(np.clip(1 - ((e - 1) / 0.28) ** 2, 0, 1)), prof)
        else:
            mk = rect(8.32, cy - 0.7, 8.68, cy + 0.7)
            prof = np.where(mk, np.sqrt(np.clip(1 - ((xv - 8.5) / 0.18) ** 2, 0, 1)), prof)
        ch |= mk
    iron(ch, 0.3); A[ch, CH['h']] += 2.0 * prof[ch]

# ------------------------------------------------------------------ encode (full 4096; lower resolutions come from mip.py)
m = finalize(cv); m['alpha'] = alpha; m['sss'] = sss; m['emis'] = emis
scanlib.save(m, OUT, f'vibe/{which}')
print(which, 'done', flush=True)
