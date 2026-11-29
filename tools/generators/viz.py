import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
def sheet(base, out, size=360):
    c = Image.open(base + '.png').convert('RGB'); n = np.asarray(Image.open(base + '_n.png')); s = np.asarray(Image.open(base + '_s.png'))
    panels = [('albedo', c), ('normal (DirectX)', Image.fromarray(np.dstack([n[..., 0], n[..., 1], np.full(n.shape[:2], 255, np.uint8)]))),
              ('AO (n.b)', Image.fromarray(n[..., 2])), ('height (n.a)', Image.fromarray(n[..., 3])),
              ('smoothness (s.r)', Image.fromarray(s[..., 0])), ('F0 / metal (s.g)', Image.fromarray(s[..., 1])),
              ('porosity (s.b x4)', Image.fromarray(np.clip(s[..., 2].astype(int) * 4, 0, 255).astype(np.uint8)))]
    f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
    S = Image.new('RGB', (len(panels) * (size + 10), size + 30), 'white'); d = ImageDraw.Draw(S)
    for i, (t, im) in enumerate(panels):
        S.paste(im.convert('RGB').resize((size, size), Image.LANCZOS), (i * (size + 10), 0)); d.text((i * (size + 10) + 4, size + 6), t, fill='black', font=f)
    S.save(out)
if __name__ == '__main__': sheet(sys.argv[1], sys.argv[2])
