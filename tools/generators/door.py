"""Doors and trapdoors from real boards with forged iron. Usage: python3 door.py OUT door_bottom|door_top|trapdoor [wood]"""
import sys, numpy as np
from table import *
import scanlib
OUT = sys.argv[1]; which = sys.argv[2]

def strap(cv, rng, x0, y0, L, w):           # forged strap hinge, tapering to a rounded end, nailed
    pts = [(0, -w / 2), (L * 0.85, -w * 0.32), (L, -w * 0.18), (L + w * 0.35, 0), (L, w * 0.18), (L * 0.85, w * 0.32), (0, w / 2)]
    draw(cv, Xf(x0, y0, 0), [(pts, 1)], mat_enamel(rng), 3.2, 3.0)
    for xx in np.linspace(40, L - 20, 4): nail(cv, rng, x0 + xx, y0 + rng.uniform(-3, 3), r=5.5)

def boards(cv, rng, orient, n, base=0.0):
    for k in range(n):
        a, b = 1000 * k / n, 1000 * (k + 1) / n
        fill_part(cv, rng, (a, 0, b, 1000) if orient == 'v' else (0, a, 1000, b), orient, base, R_=3.5)

def to_1k(cv, hole):
    m = finalize(cv); a = (~hole).astype(np.float32)          # full 4096 maps; lower resolutions come from mip.py
    m['sss'] = np.zeros_like(a); m['alpha'] = a; m['emis'] = None
    return m

WOOD = sys.argv[3] if len(sys.argv) > 3 else 'oak'
TINT = {'oak': None, 'mangrove': (0.42, 0.22, 0.17)}[WOOD]
rng = np.random.default_rng({'door_bottom': 11, 'door_top': 12, 'trapdoor': 13}[which] + (0 if WOOD == 'oak' else 100))
cv = Canvas(); cv.a[..., CH['h']] = -30.0
hole = np.zeros((cv.n, cv.n), bool)
yv, xv = (np.mgrid[0:cv.n, 0:cv.n] + 0.5) * MM
if which in ('door_bottom', 'door_top'):
    boards(cv, rng, 'v', 6)
    rails = [(110, 215), (780, 885)] if which == 'door_bottom' else [(60, 150), (800, 900)]
    for y0, y1 in rails: fill_part(cv, rng, (40, y0, 960, y1), 'h', 12.0, R_=6)
    for y0, y1 in rails:
        for xx in (110, 330, 500, 670, 890): nail(cv, rng, xx + rng.uniform(-8, 8), (y0 + y1) / 2 + rng.uniform(-10, 10))
    strap(cv, rng, 0, (rails[0][0] + rails[0][1]) / 2 if which == 'door_bottom' else (rails[1][0] + rails[1][1]) / 2, 560, 46)
    if which == 'door_bottom':
        strap(cv, rng, 0, (rails[1][0] + rails[1][1]) / 2, 560, 46)
        draw(cv, Xf(860, 330, 0), [(circle(0, 0, 34), 1)], mat_enamel(rng), 3.0, 8.0)           # ring pull backplate
        draw(cv, Xf(860, 330, 0), [(capsule_path_pts([(0, -6), (0, 26)], 12), 1)], mat_iron_nail(rng), 5.0, 6.0)
        draw(cv, Xf(860, 395, 0), [(circle(0, 0, 44), 1), (circle(0, 0, 33), 0)], mat_enamel(rng), 9.0, 5.5)
    else:                                                                                   # window: mullioned, open panes
        for r_, o_ in [((170, 220, 830, 262), 'h'), ((170, 618, 830, 660), 'h'), ((170, 420, 830, 460), 'h'),
                       ((170, 262, 212, 618), 'v'), ((788, 262, 830, 618), 'v'), ((480, 262, 520, 618), 'v')]:
            fill_part(cv, rng, r_, o_, 10.0, R_=4)                                          # window frame + mullions
        mull = 40
        for (a, b, c, d) in [(210, 260, 480, 420), (520, 260, 790, 420), (210, 460, 480, 620), (520, 460, 790, 620)]:
            hole |= (xv > a) & (xv < c) & (yv > b) & (yv < d)
        cv.a[hole, CH['h']] = -30.0
else:                                                                                       # trapdoor
    boards(cv, rng, 'h', 6)
    for x0, x1 in ((90, 190), (810, 910)): fill_part(cv, rng, (x0, 40, x1, 960), 'v', 12.0, R_=6)
    for yy in (170, 830):
        draw(cv, Xf(0, yy, 0), [([(0, -22), (1000, -22), (1000, 22), (0, 22)], 1)], mat_enamel(rng), 3.0, 3.0)
        for xx in np.linspace(60, 940, 6): nail(cv, rng, xx, yy, r=5.2)
    for (a, b, c, d) in [(300, 440, 450, 560), (550, 440, 700, 560)]:
        hole |= (xv > a) & (xv < c) & (yv > b) & (yv < d)
    cv.a[hole, CH['h']] = -30.0
m = to_1k(cv, hole)
if TINT is not None:                                   # recolour the wood only; iron keeps its own colour (f0 255 = metal)
    wood = m['f0'] < 230; lin = srgb2lin(m['alb']); mu = lin[wood].mean(0); t = srgb2lin(np.asarray(TINT, np.float32))
    m['alb'] = np.where(wood[..., None], lin2srgb(np.clip(lin * (t / np.maximum(mu, 1e-4)), 0, 1)), m['alb'])
name = {'door_bottom': f'{WOOD}_door_bottom', 'door_top': f'{WOOD}_door_top', 'trapdoor': f'{WOOD}_trapdoor'}[which]
scanlib.save(m, OUT, name); print(name, flush=True)
