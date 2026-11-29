const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1800, height: 1100 } });
  p.on('pageerror', e => console.log('err:', e.message));
  for (const v of process.argv.slice(2)) {
    await p.goto(`http://localhost:8766/scene.html?v=${v}`);
    await p.waitForFunction(() => document.title === 'done', null, { timeout: 300000 });
    await p.screenshot({ path: `render_${v}.png` });
  }
  await b.close();
})();
