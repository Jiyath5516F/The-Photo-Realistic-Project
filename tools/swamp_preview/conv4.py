"""labPBR -> three.js maps for the preview: colour (+alpha), DirectX normal, ORM (AO, roughness, metal)."""
import os, sys, numpy as np
from PIL import Image
src = sys.argv[1]; dst = sys.argv[2]; os.makedirs(dst, exist_ok=True)
for nm in sys.argv[3:]:
    b = os.path.join(src, nm); o = os.path.join(dst, os.path.basename(nm))
    Image.open(b + '.png').convert('RGBA').save(o + '_c.png')
    n = np.asarray(Image.open(b + '_n.png')); s = np.asarray(Image.open(b + '_s.png'))
    nx, ny = n[..., 0] / 127.5 - 1, n[..., 1] / 127.5 - 1; nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    Image.fromarray(np.dstack([n[..., 0], n[..., 1], np.round((nz * 0.5 + 0.5) * 255).astype(np.uint8)])).save(o + '_n.png')
    r = 255 - s[..., 0]; m = np.where(s[..., 1] >= 230, 255, 0).astype(np.uint8)
    Image.fromarray(np.dstack([n[..., 2], r, m])).save(o + '_orm.png')
print('converted', len(sys.argv) - 3)
