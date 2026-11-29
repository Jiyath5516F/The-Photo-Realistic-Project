"""labPBR entity textures -> three.js maps (colour+alpha, normal with z, ORM)."""
import os, sys, numpy as np
from PIL import Image
os.makedirs('tex', exist_ok=True)
for src in sys.argv[1:]:
    name = os.path.basename(src)
    c = np.asarray(Image.open(src + '.png').convert('RGBA')); Image.fromarray(c).save(f'tex/{name}_c.png')
    if not os.path.exists(src + '_n.png'): continue
    n = np.asarray(Image.open(src + '_n.png')); s = np.asarray(Image.open(src + '_s.png'))
    nx, ny = n[..., 0] / 127.5 - 1, n[..., 1] / 127.5 - 1; nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    Image.fromarray(np.dstack([n[..., 0], n[..., 1], np.round((nz * .5 + .5) * 255).astype(np.uint8)])).save(f'tex/{name}_n.png')
    Image.fromarray(np.dstack([n[..., 2], 255 - s[..., 0], np.where(s[..., 1] >= 230, 255, 0).astype(np.uint8)])).save(f'tex/{name}_orm.png')
print('ok')
