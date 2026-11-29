"""labPBR -> three.js maps: colour (RGBA), normal (RGB, z rebuilt), ORM, emissive (albedo x emission)."""
import os, sys, numpy as np
from PIL import Image
os.makedirs('tex', exist_ok=True)
for src, name in [(a.split('=')[0], a.split('=')[1]) for a in sys.argv[1:]]:
    c = np.asarray(Image.open(src + '.png').convert('RGBA')); n = np.asarray(Image.open(src + '_n.png')); s = np.asarray(Image.open(src + '_s.png'))
    Image.fromarray(c).save(f'tex/{name}_c.png')
    nx, ny = n[..., 0] / 127.5 - 1, n[..., 1] / 127.5 - 1; nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    Image.fromarray(np.dstack([n[..., 0], n[..., 1], np.round((nz * .5 + .5) * 255).astype(np.uint8)])).save(f'tex/{name}_n.png')
    Image.fromarray(np.dstack([n[..., 2], 255 - s[..., 0], np.where(s[..., 1] >= 230, 255, 0).astype(np.uint8)])).save(f'tex/{name}_orm.png')
    e = np.where(s[..., 3] == 255, 0, s[..., 3]).astype(np.float32) / 254
    Image.fromarray((c[..., :3] * e[..., None]).astype(np.uint8)).save(f'tex/{name}_e.png')
print('ok')
