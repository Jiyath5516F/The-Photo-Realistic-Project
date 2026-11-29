import numpy as np, json, os, sys
from PIL import Image
OUT = sys.argv[1]
N = 256
rng = np.random.default_rng(7)

def fnoise(sx, sy, seed):
    """Periodic (tileable) gaussian-filtered noise, anisotropic. sx,sy = feature size in px."""
    r = np.random.default_rng(seed)
    w = r.standard_normal((N, N))
    fy = np.fft.fftfreq(N)[:, None]; fx = np.fft.fftfreq(N)[None, :]
    g = np.exp(-0.5 * ((fx * sx * 2*np.pi)**2 + (fy * sy * 2*np.pi)**2))
    n = np.real(np.fft.ifft2(np.fft.fft2(w) * g))
    return (n - n.mean()) / (n.std() + 1e-9)

def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t*t*(3-2*t)

y, x = np.mgrid[0:N, 0:N].astype(np.float64)
ROWS = 4; PH = N // ROWS
# butt-joint offsets per row (Minecraft-like staggering), one or two boards per row
joints = [[40], [168], [96, 210], [120]]

color = np.zeros((N, N, 3)); height = np.zeros((N, N)); rough = np.zeros((N, N))
seam = np.zeros((N, N))

warpA = fnoise(90, 30, 1); warpB = fnoise(30, 3, 2)
fiber = fnoise(30, 0.9, 3); fiber2 = fnoise(80, 2.5, 4)
pores = fnoise(4, 0.5, 5); fleck = fnoise(3.0, 0.8, 6)
blot = fnoise(40, 25, 7); grime = fnoise(10, 10, 8); micro = fnoise(1.2, 0.35, 9); band = fnoise(50, 6, 10)

early = np.array([198, 158, 106]) / 255
late  = np.array([160, 116, 70]) / 255
pore_c = np.array([118, 82, 46]) / 255

board_id = 0
for row in range(ROWS):
    y0 = row * PH
    in_row = (y >= y0) & (y < y0 + PH)
    js = sorted(joints[row])
    for bi, j in enumerate(js):
        j2 = js[(bi + 1) % len(js)]
        W = (j2 - j) % N or N
        u = (x - j) % N
        m = in_row & (u < W)
        br = np.random.default_rng(100 + board_id); board_id += 1
        # Virtual log: pith position across the board and slicing depth along it
        pith = y0 + PH/2 + br.choice([-1, 1]) * br.uniform(1.8, 3.5) * PH
        d0 = br.uniform(0, 50)
        k = br.uniform(0.4, 1.0); ph = br.uniform(0, 6.28)
        depth = d0 + br.uniform(25, 70) * np.sin(2*np.pi*u/W*k + ph) + 4*warpA
        yy = y - pith + 1.2*warpA + 0.25*warpB
        r = np.sqrt(yy**2 + depth**2)
        ringf = br.uniform(0.09, 0.13)
        t = (r * ringf + 0.06*warpB) % 1.0
        lw = sstep(0.45, 0.88, t) * (1 - sstep(0.93, 1.0, t))   # latewood band
        ring_id = np.floor(r * ringf + 0.06*warpB)
        rs = (np.sin(ring_id * 12.9898 + board_id * 78.233) * 43758.5453) % 1.0
        lw = lw * (0.45 + 0.55*rs) * np.clip(0.8 + 0.25*band, 0.4, 1.2)
        ew = 1 - sstep(0.0, 0.3, t)                               # earlywood (pore zone)
        tint = 1 + br.uniform(-0.08, 0.06)
        hue = np.array([1.0, 1 + br.uniform(-0.03, 0.02), 1 + br.uniform(-0.06, 0.03)])
        c = early[None, None] * (1 - lw[..., None]) + late[None, None] * lw[..., None]
        c = c * (1 + 0.025*fiber[..., None] + 0.035*fiber2[..., None] + 0.04*blot[..., None])
        # ring-porous oak: dark elongated pores concentrated in earlywood
        pmask = 0.75 * sstep(1.5, 2.6, pores) * (0.25 + 0.75*ew)
        c = c * (1 - pmask[..., None]) + pore_c[None, None] * pmask[..., None]
        # ray flecks: short lighter glints
        fl = sstep(2.6, 3.3, fleck) * 0.05
        c = c + fl[..., None]
        c = c * (1 + 0.035*micro[..., None])
        c = c * tint * hue[None, None]
        # small knot on one board
        h = 0.6 + 0.05*lw - 0.12*pmask + 0.015*fiber + 0.03*fiber2
        if False:
            kx, ky = j + W*0.6, y0 + PH*0.55
            dx = ((x - kx + N/2) % N - N/2); dy = (y - ky)
            kd = np.sqrt((dx/1.9)**2 + dy**2)
            kn = np.exp(-(kd/5.5)**2)
            halo = np.exp(-(kd/14)**2)
            c = c * (1 - 0.55*kn[..., None]) * (1 - 0.15*halo[..., None]) + np.array([0.05, 0.02, 0])*halo[..., None]
            h = h - 0.15*kn
        color[m] = c[m]; height[m] = h[m]
        rough[m] = (0.78 - 0.06*lw + 0.08*pmask)[m]
        # edge geometry: distance to plank borders (rows) and butt joints
        dv = np.minimum(y - y0, y0 + PH - 1 - y)
        du = np.minimum(u, W - 1 - u)
        e = np.minimum(dv, du * 1.15)
        seam[m] = e[m]

# seams: rounded bevel, dark gap and slight grime/occlusion near edges
bevel = sstep(0.0, 3.2, seam)
gap = 1 - sstep(0.0, 1.2, seam)
ao = 1 - 0.28 * (1 - sstep(0.0, 6.0, seam)) * (0.8 + 0.2*grime)
color = color * ao[..., None]
gapc = np.array([52, 35, 20]) / 255
color = color * (1 - gap[..., None]) + gapc * gap[..., None]
height = height * bevel
rough = rough * (1 - gap) + 0.95 * gap
color = np.clip(color, 0, 1)

def save(a, name, mode):
    Image.fromarray(np.clip(np.round(a*255), 0, 255).astype(np.uint8), mode).save(os.path.join(OUT, name))

blk = os.path.join(OUT, 'pack/textures/blocks'); os.makedirs(blk, exist_ok=True)
save(color, 'pack/textures/blocks/planks_oak.png', 'RGB')
mer = np.stack([np.zeros_like(rough), np.zeros_like(rough), np.clip(rough, 0, 1)], -1)
save(mer, 'pack/textures/blocks/planks_oak_mer.png', 'RGB')
hn = (height - height.min()) / (height.max() - height.min())
save(hn, 'pack/textures/blocks/planks_oak_heightmap.png', 'L')
json.dump({"format_version": "1.16.100", "minecraft:texture_set": {
    "color": "planks_oak", "metalness_emissive_roughness": "planks_oak_mer",
    "heightmap": "planks_oak_heightmap"}},
    open(os.path.join(blk, 'planks_oak.texture_set.json'), 'w'), indent=2)

# preview: 2x2 tiling, lit with normals derived from height (to check seams and relief)
gx = (np.roll(hn, -1, 1) - np.roll(hn, 1, 1)) * 0.5 * 6
gy = (np.roll(hn, -1, 0) - np.roll(hn, 1, 0)) * 0.5 * 6
nrm = np.stack([-gx, -gy, np.ones_like(gx)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
L = np.array([-0.5, -0.6, 0.62]); L /= np.linalg.norm(L)
lit = color * (0.35 + 0.75*np.clip(nrm @ L, 0, 1))[..., None]
tile = lambda a: np.tile(a, (2, 2, 1))
prev = np.concatenate([tile(color), np.ones((2*N, 16, 3)), tile(np.clip(lit, 0, 1))], 1)
Image.fromarray((prev*255).astype(np.uint8)).resize((prev.shape[1]*2, prev.shape[0]*2), Image.NEAREST).save(os.path.join(OUT, 'preview.png'))
print('done')
