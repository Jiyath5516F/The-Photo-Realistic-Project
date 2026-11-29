import pickle, numpy as np
from PIL import Image, ImageDraw, ImageFont
Image.MAX_IMAGE_PIXELS = None
D = pickle.load(open('oak3_dbg/dbg.pkl', 'rb'))
S, T, P, gy = D['S'], D['T'], D['P'], D['gy']
F = '/usr/share/fonts/truetype/dejavu/'
f = lambda n, b=False: ImageFont.truetype(F + ('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf'), n)
INK, MUTED, BG, CARD = (28, 28, 30), (95, 95, 100), (250, 248, 244), (255, 255, 255)
COL = [(220, 60, 50), (40, 120, 220), (30, 160, 90), (200, 130, 20)]
LET = 'ABCD'
W, Hc = 2400, 3880
im = Image.new('RGB', (W, Hc), BG); d = ImageDraw.Draw(im)

def step(y, n, title, sub=None):
    d.ellipse((60, y, 112, y + 52), fill=INK); d.text((86, y + 26), str(n), font=f(30, True), fill='white', anchor='mm')
    d.text((132, y + 2), title, font=f(36, True), fill=INK)
    if sub: d.text((132, y + 48), sub, font=f(24), fill=MUTED)
def paste(a, xy, size=None, border=None):
    p = a if isinstance(a, Image.Image) else Image.fromarray(a)
    if size: p = p.resize(size, Image.LANCZOS)
    im.paste(p, xy)
    if border: d.rectangle((xy[0] - 2, xy[1] - 2, xy[0] + p.width + 1, xy[1] + p.height + 1), outline=border, width=4)
    return p.size
def tag(x, y, i, extra=''):
    d.rounded_rectangle((x, y, x + 44, y + 40), 8, fill=COL[i]); d.text((x + 22, y + 20), LET[i], font=f(26, True), fill='white', anchor='mm')
    if extra: d.text((x + 56, y + 20), extra, font=f(22), fill=INK, anchor='lm')
def arrow(x0, y0, x1, y1, c=INK, w=5):
    d.line((x0, y0, x1, y1), fill=c, width=w)
    v = np.array([x1 - x0, y1 - y0], float); v /= np.linalg.norm(v); n = np.array([-v[1], v[0]])
    tip = np.array([x1, y1]); d.polygon([tuple(tip), tuple(tip - 22 * v + 11 * n), tuple(tip - 22 * v - 11 * n)], fill=c)

# ---------- header
d.text((60, 50), 'How the photoreal oak planks texture was made', font=f(52, True), fill=INK)
d.text((60, 120), 'Source: ONE photo-scan, "Wood Planks" on Poly Haven (CC0): 4096 × 4096 px of real planks, 1.5 m × 1.5 m. Nothing is painted or procedurally drawn.', font=f(26), fill=MUTED)

# ---------- step 1: the scan with what was taken from it
step(200, 1, 'Start from one real photo-scan', 'Coloured outlines show exactly which parts of the photo were used')
SD = 900; k = SD / S; X0, Y0 = 60, 290
diff = Image.open('dl/wp_Diffuse.png').convert('RGB')
paste(diff, (X0, Y0), (SD, SD))
ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
for g in D['G']: od.line((X0, Y0 + g * k, X0 + SD, Y0 + g * k), fill=(255, 255, 255, 70), width=1)
for r, row in enumerate(D['rows']):
    top, bot = map(np.array, D['tracks'][row['board']]); xs = np.arange(0, S, 16)
    sel = ((xs - row['ox']) % S) < T
    # split wrapped selection into contiguous runs
    runs, cur = [], []
    for j, s_ in enumerate(sel):
        if s_: cur.append(j)
        elif cur: runs.append(cur); cur = []
    if cur: runs.append(cur)
    for run in runs:
        pts = [(X0 + xs[j] * k, Y0 + top[j] * k) for j in run] + [(X0 + xs[j] * k, Y0 + bot[j] * k) for j in run[::-1]]
        od.polygon(pts, fill=COL[r] + (60,), outline=COL[r] + (255,), width=4)
    lx = X0 + (((row['ox'] + T / 2) % S) * k); ly = Y0 + (top.mean() + bot.mean()) / 2 * k
    # joint source: a piece of a real horizontal gap
    jx0, jy0 = X0 + row['cx'] * k, Y0 + (gy - P) * k
    od.rectangle((jx0, jy0 - 2, jx0 + row['H'] * k, jy0 + 2 * P * k + 2), outline=COL[r] + (255,), width=3, fill=(255, 255, 255, 120))
im.paste(Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')); d = ImageDraw.Draw(im)
for r, row in enumerate(D['rows']):
    top, bot = map(np.array, D['tracks'][row['board']])
    lx = X0 + (((row['ox'] + T * 0.5) % S) * k); ly = Y0 + (top.mean() + bot.mean()) / 2 * k
    lx = min(max(lx, X0 + 30), X0 + SD - 30)
    d.rounded_rectangle((lx - 22, ly - 20, lx + 22, ly + 20), 8, fill=COL[r]); d.text((lx, ly), LET[r], font=f(26, True), fill='white', anchor='mm')
    jx = X0 + (row['cx'] + row['H'] / 2) * k
    if r % 2 == 0: d.text((jx, Y0 + (gy - P) * k - 6), f'J{LET[r]}', font=f(22, True), fill=COL[r], anchor='mb', stroke_width=3, stroke_fill='white')
    else: d.text((jx, Y0 + (gy + P) * k + 6), f'J{LET[r]}', font=f(22, True), fill=COL[r], anchor='mt', stroke_width=3, stroke_fill='white')

# legend + matching maps
LX = 1040
d.text((LX, 290), 'What was taken from the photo', font=f(30, True), fill=INK)
leg = ['A–D  four real boards, each cut through the middle of the gaps above and below it',
       'J     short pieces of a real gap between two boards, used later for the end joints',
       '—     faint lines: the 8 real gaps, found automatically in the depth map']
for i, t in enumerate(leg): d.text((LX, 345 + i * 40), t, font=f(23), fill=INK)
d.text((LX, 500), 'The scan includes 4 matching maps of the same surface:', font=f(30, True), fill=INK)
maps = [('wp_Diffuse.png', 'Colour', 'the photo itself'), ('wp_Rough.png', 'Roughness', 'how matte or shiny'),
        ('wp_Displacement.png', 'Depth', 'measured surface height'), ('wp_AO.png', 'Cavity shadow', 'darkness in cracks')]
for i, (fn, name, desc) in enumerate(maps):
    a = Image.open('dl/' + fn)
    if a.mode.startswith('I'):
        arr = np.asarray(a, np.float64); lo, hi = np.percentile(arr, [1, 99]); a = Image.fromarray((np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
    a = a.convert('RGB').crop((0, 0, 1400, 1400))
    x = LX + i * 330; paste(a, (x, 560), (300, 300), border=(200, 200, 200))
    d.text((x, 878), name, font=f(24, True), fill=INK); d.text((x, 910), desc, font=f(20), fill=MUTED)
d.text((LX, 965), 'Every map is cut and arranged with the same steps, so they stay perfectly aligned.', font=f(22), fill=MUTED)
d.text((LX, 1000), 'Colour → the texture.  Roughness → shininess map.  Depth → heightmap.  Cavity shadow → lightly applied to the colour.', font=f(22), fill=MUTED)
d.text((LX, 1035), '(All four maps shown here are the same 1.4 m corner of the scan.)', font=f(20), fill=MUTED)

# ---------- step 2: cut + straighten
y2 = 1260
step(y2, 2, 'Cut out each board and straighten it', 'Real gaps wobble a few pixels, so each board is gently straightened')
seg_of = lambda src, row: src[:, ((row['ox'] + np.arange(0, T, 4)) % S) // 4]
yy = y2 + 100
for r, row in enumerate(D['rows']):
    seg = seg_of(D['raw'][row['board']], row)
    sz = (int(seg.shape[1] * 1.8), int(seg.shape[0] * 1.8))
    tag(60, yy + sz[1] // 2 - 20, r)
    paste(seg, (122, yy), sz, border=COL[r]); yy += sz[1] + 30
d.text((122, yy + 4), 'Each strip includes half of the real gap above it and half of the gap below it.', font=f(22), fill=MUTED)

# ---------- step 3: even out
X3 = 1080
d.ellipse((X3, y2, X3 + 52, y2 + 52), fill=INK); d.text((X3 + 26, y2 + 26), '3', font=f(30, True), fill='white', anchor='mm')
d.text((X3 + 72, y2 + 2), 'Even out big stains', font=f(36, True), fill=INK)
d.text((X3 + 72, y2 + 48), "So they don't repeat on every block (fine detail untouched)", font=f(24), fill=MUTED)
row = D['rows'][0]
bef, aft = seg_of(D['raw'][row['board']], row), seg_of(D['flat'][row['board']], row)
sz = (1150, int(bef.shape[0] * 1150 / bef.shape[1]))
d.text((X3 + 72, y2 + 110), 'Before (board A)', font=f(24, True), fill=INK); paste(bef, (X3 + 72, y2 + 145), sz, border=COL[0])
d.text((X3 + 72, y2 + 175 + sz[1]), 'After', font=f(24, True), fill=INK); paste(aft, (X3 + 72, y2 + 210 + sz[1]), sz, border=COL[0])
d.text((X3 + 72, y2 + 235 + 2 * sz[1]), 'Large light/dark patches are softened to 20% of their strength;', font=f(22), fill=MUTED)
d.text((X3 + 72, y2 + 265 + 2 * sz[1]), 'grain, scratches and nail holes stay exactly as photographed.', font=f(22), fill=MUTED)

# ---------- step 4/5: stack + joints
y4 = 2430
step(y4, 4, "Stack the boards in Minecraft's four-plank layout, then add end joints", 'Each strip wraps around the block edge; where it wraps there is a hard cut (red marks)')
nj, jt = D['nojoint'], D['joint']; TS = 620; s4 = TS / nj.shape[1]
paste(nj, (60, y4 + 110), (TS, TS))
hs = [rw['H'] for rw in D['rows']]; ybase = np.cumsum([0] + hs)
for r, rw in enumerate(D['rows']):
    x = 60 + rw['xj'] / 2 * s4; ya, yb = y4 + 110 + ybase[r] / 2 * s4, y4 + 110 + ybase[r + 1] / 2 * s4
    d.line((x, ya + 6, x, yb - 6), fill=(230, 30, 30), width=4)
    tag(60 + TS + 12, int((ya + yb) / 2) - 20, r)
d.text((60, y4 + 110 + TS + 14), 'Stacked strips, hard cuts visible', font=f(24, True), fill=INK)

# step 5: joint from real gap
X5 = 790
d.ellipse((X5, y4 + 110, X5 + 52, y4 + 162), fill=INK); d.text((X5 + 26, y4 + 136), '5', font=f(30, True), fill='white', anchor='mm')
d.text((X5 + 70, y4 + 112), 'Each joint = a real gap,', font=f(28, True), fill=INK)
d.text((X5 + 70, y4 + 148), 'turned 90°', font=f(28, True), fill=INK)
rw = D['rows'][1]
g = np.asarray(diff.crop((rw['cx'], gy - P, rw['cx'] + rw['H'], gy + P + 1)))
gh = Image.fromarray(g).resize((rw['H'] // 1, (2 * P + 1)), Image.LANCZOS)
gh = gh.resize((400, int(440 * (2 * P + 1) / rw['H']) * 2), Image.LANCZOS)
d.text((X5, y4 + 215), 'Piece JB of a horizontal gap (from the photo):', font=f(21), fill=MUTED)
paste(gh, (X5, y4 + 250), border=COL[1])
arrow(X5 + 60, y4 + 250 + gh.height + 15, X5 + 60, y4 + 250 + gh.height + 75)
d.text((X5 + 90, y4 + 250 + gh.height + 22), 'rotate 90°, match the tone,', font=f(21), fill=MUTED)
d.text((X5 + 90, y4 + 250 + gh.height + 48), 'blend over the hard cut', font=f(21), fill=MUTED)
gv = gh.rotate(90, expand=True).resize((gh.height, 300), Image.LANCZOS)
GY = y4 + 250 + gh.height + 95
paste(gv, (X5 + 10, GY), border=COL[1])
# zoom insets
r = 1; rw = D['rows'][r]; cx2, cy2 = rw['xj'] // 2, (ybase[r] + rw['H'] / 2) // 2
crop = lambda a: Image.fromarray(a[int(cy2 - 60):int(cy2 + 60), int(cx2 - 60):int(cx2 + 60)]).resize((240, 240), Image.NEAREST)
X6 = 1960
XF = 1300
paste(jt, (XF, y4 + 110), (TS, TS))
arrow(X5 + 10 + gh.height + 20, GY + 150, XF - 14, GY + 150)
d.text((XF, y4 + 110 + TS + 14), 'With real-gap joints (finished layout)', font=f(24, True), fill=INK)
d.text((X6 + 40, y4 + 110), 'Zoom: before', font=f(21, True), fill=INK); paste(crop(nj), (X6 + 40, y4 + 140), border=(230, 30, 30))
d.text((X6 + 40, y4 + 410), 'Zoom: after', font=f(21, True), fill=INK); paste(crop(jt), (X6 + 40, y4 + 440), border=COL[1])

# ---------- step 6: outputs
y6 = 3300
step(y6, 6, 'Shrink to 512 × 512, brighten to a natural light oak, and export the Bedrock files', None)
outs = [('oak3/pack/textures/blocks/planks_oak.png', 'planks_oak.png', 'colour'),
        ('oak3/pack/textures/blocks/planks_oak_mer.png', 'planks_oak_mer.png', 'roughness (blue channel)'),
        ('oak3/pack/textures/blocks/planks_oak_heightmap.png', 'planks_oak_heightmap.png', 'depth')]
for i, (fn, name, desc) in enumerate(outs):
    a = Image.open(fn)
    if 'mer' in fn: a = a.split()[2]
    x = 60 + i * 440; paste(a.convert('RGB'), (x, y6 + 80), (380, 380), border=(200, 200, 200))
    d.text((x, y6 + 470), name, font=f(21, True), fill=INK); d.text((x, y6 + 500), desc, font=f(20), fill=MUTED)
rc = Image.open('oak3/render_close.png').convert('RGB').crop((200, 0, 1400, 750))
x = 60 + 3 * 440; paste(rc, (x, y6 + 80), (608, 380), border=(200, 200, 200))
d.text((x, y6 + 470), 'Test render in 3D', font=f(21, True), fill=INK); d.text((x, y6 + 500), 'computer-generated preview, not a Minecraft screenshot', font=f(20), fill=MUTED)
im.save('oak3/how_it_was_made.png', optimize=True)
print(im.size)
