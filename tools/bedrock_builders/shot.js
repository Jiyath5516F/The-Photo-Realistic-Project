const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1600, height: 1000 } });
  p.on('console', m => console.log('console:', m.text())); p.on('pageerror', e => console.log('err:', e.message));
  for (const v of ['wide', 'close']) {
    await p.goto(`http://localhost:8765/render.html?v=${v}`);
    await p.waitForFunction(() => document.title === 'done', null, { timeout: 120000 });
    await p.screenshot({ path: `render_${v}.png` });
  }
  await b.close();
})();
