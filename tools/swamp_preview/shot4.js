const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1800, height: 1100 } });
  p.on('pageerror', e => console.log('err:', e.message)); p.on('console', m => { if (m.type() === 'error') console.log('console:', m.text()); });
  for (const v of process.argv.slice(2)) {
    await p.goto(`http://localhost:8767/scene4.html?v=${v}`);
    await p.waitForFunction(() => document.title === 'done', null, { timeout: 600000 });
    await p.screenshot({ path: `render_${v}.png` }); console.log('shot', v);
  }
  await b.close();
})();
