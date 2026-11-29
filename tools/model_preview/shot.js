const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  for (const m of process.argv.slice(2)) {
    const icon = m !== 'scene'; const p = await b.newPage({ viewport: { width: icon ? 1024 : 1800, height: icon ? 1024 : 1100 } });
    p.on('pageerror', e => console.log('err:', e.message));
    await p.goto(`http://localhost:8767/scene.html?m=${m}`);
    await p.waitForFunction(() => document.title === 'done', null, { timeout: 300000 });
    await p.screenshot({ path: `render_${m}.png`, omitBackground: icon }); await p.close();
  }
  await b.close();
})();
