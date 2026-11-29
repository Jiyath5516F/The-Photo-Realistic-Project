const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1800, height: 1100 } }); p.on('pageerror', e => console.log('err:', e.message));
  for (let i = 2; i < process.argv.length; i += 2) {
    await p.goto(`http://localhost:8768/view.html?${process.argv[i + 1]}`);
    await p.waitForFunction(() => document.title === 'done', null, { timeout: 300000 }); await p.screenshot({ path: process.argv[i] });
  }
  await b.close();
})();
