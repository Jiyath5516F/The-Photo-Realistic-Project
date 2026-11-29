"""labPBR -> three.js maps (perceptual roughness, metalness, AO) for the preview."""
import os, sys, numpy as np
from PIL import Image
src = sys.argv[1]; dst = 'tex'; os.makedirs(dst, exist_ok=True)
names = ['oak_planks'] + [f'vibe/oak_planks_v{v}' for v in range(2, 6)] + [f'vibe/crafting_table_v{v}_{f}' for v in range(1, 6) for f in ('top', 'north', 'east', 'south', 'west')]
for nm in names:
    b = os.path.join(src, nm); o = os.path.join(dst, nm.replace('/', '_'))
    Image.open(b + '.png').convert('RGB').save(o + '_c.png')
    n = np.asarray(Image.open(b + '_n.png')); s = np.asarray(Image.open(b + '_s.png'))
    Image.fromarray(n[..., :3].copy()).save(o + '_n.png')        # three: RG normal, B ignored for tangent normals? keep z sane:
    nx, ny = n[..., 0] / 127.5 - 1, n[..., 1] / 127.5 - 1; nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    Image.fromarray(np.dstack([n[..., 0], n[..., 1], np.round((nz * 0.5 + 0.5) * 255).astype(np.uint8)])).save(o + '_n.png')
    r = 255 - s[..., 0]; m = np.where(s[..., 1] >= 230, 255, 0).astype(np.uint8)
    Image.fromarray(np.dstack([n[..., 2], r, m])).save(o + '_orm.png')   # R=AO, G=roughness, B=metalness (glTF ORM)
print('converted', len(names))
