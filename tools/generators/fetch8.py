import os, shutil, urllib.request, sys
from concurrent.futures import ThreadPoolExecutor
UA = {'User-Agent': 'Mozilla/5.0 (texture-fetch)'}; OUT = os.path.join(sys.argv[1], 'repo4k'); os.makedirs(OUT, exist_ok=True)
RAW = 'https://raw.githubusercontent.com/Jiyath5516F/The-Photo-Realistic-Project/main/java/4K/assets/minecraft/textures/block/'
def get(fn):
    p = os.path.join(OUT, fn)
    if os.path.exists(p): return 'have ' + fn
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(RAW + fn, headers=UA), timeout=120) as r, open(p + '.part', 'wb') as f: shutil.copyfileobj(r, f)
            os.replace(p + '.part', p); return 'got ' + fn
        except Exception as e: err = e
    return f'FAIL {fn} {err}'
names = sys.argv[2:]
with ThreadPoolExecutor(6) as ex:
    for r in ex.map(get, [n + s + '.png' for n in names for s in ('', '_n', '_s')]): print(r, flush=True)
