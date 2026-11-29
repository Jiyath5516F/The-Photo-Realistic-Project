"""Download every source scan listed in sources.json from Poly Haven (CC0) into tools/sources/."""
import json, os, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'sources'); os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(HERE, 'sources.json')))
def files(i): return json.load(urllib.request.urlopen(f'https://api.polyhaven.com/files/{i}'))
def get(url, fn):
    p = os.path.join(OUT, fn)
    if os.path.exists(p) and os.path.getsize(p) > 0: return
    print('downloading', fn); urllib.request.urlretrieve(url, p)
for t in S['textures']:
    f = files(t['id'])
    for m in t['maps']:
        e = f[m][t['res']]; fmt = 'png' if 'png' in e else 'jpg'
        name = f"{t['prefix']}{m}.{fmt}" if 'prefix' in t else f"{t['id']}_{m}_{t['res']}.{fmt}"
        get(e[fmt]['url'], name)
for t in S['models']:
    f = files(t['id'])
    for m in t['maps']:
        e = f[m][t['res']]; fmt = 'png' if 'png' in e else 'jpg'; get(e[fmt]['url'], t['save_as'].format(map=m) + '.' + fmt)
print('done - point the generators at this folder (common.DL)')
