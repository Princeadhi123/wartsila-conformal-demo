// Render the demo video frames.
//
//   node scripts/video/render.js --cap DIR --build DIR [--workers 3] [--times 5,40.5]
//
// Builds the plan (storyboard.js) from <build>/timeline.json (narrate.py) and
// <cap>/meta.json (capture.js), loads stage.html and writes one JPEG per
// frame to <build>/frames/. With --times it writes PNG stills of those
// moments to <build>/stills/ instead, for checking a layout.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const { build } = require('./storyboard');

const argv = process.argv.slice(2);
const arg = (k, d) => (argv.includes(`--${k}`) ? argv[argv.indexOf(`--${k}`) + 1] : d);
const ROOT = path.join(__dirname, '..', '..');
const BUILD = arg('build', path.join(ROOT, 'build', 'video'));
const CAP = arg('cap', path.join(BUILD, 'cap'));
const WORKERS = Number(arg('workers', 3));
const TIMES = arg('times') ? arg('times').split(',').map(Number) : null;
const FONTS = path.join(ROOT, 'app', 'static', 'fonts');

const FACES = [
  ['Barlow', 400, 'normal', 'barlow-latin-400-normal.woff2'],
  ['Barlow', 400, 'italic', 'barlow-latin-400-italic.woff2'],
  ['Barlow', 500, 'normal', 'barlow-latin-500-normal.woff2'],
  ['Barlow', 600, 'normal', 'barlow-latin-600-normal.woff2'],
  ['Barlow Semi Condensed', 500, 'normal', 'barlow-semi-condensed-latin-500-normal.woff2'],
  ['Barlow Semi Condensed', 600, 'normal', 'barlow-semi-condensed-latin-600-normal.woff2'],
];
const fontCss = FACES.map(([fam, w, style, file]) => {
  const b64 = fs.readFileSync(path.join(FONTS, file)).toString('base64');
  return `@font-face{font-family:'${fam}';font-weight:${w};font-style:${style};` +
    `src:url(data:font/woff2;base64,${b64}) format('woff2');}`;
}).join('\n');

async function openStage(browser, plan, sceneIds) {
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  await page.goto('file://' + path.join(__dirname, 'stage.html'));
  await page.addStyleTag({ content: fontCss });
  await page.evaluate(([p, ids]) => window.setup(p, ids), [plan, sceneIds]);
  return page;
}

const scenesAround = (plan, t0, t1) => plan.scenes
  .filter((s) => s.end + 0.6 >= t0 && s.start - 0.6 <= t1).map((s) => s.id);

(async () => {
  const timeline = JSON.parse(fs.readFileSync(path.join(BUILD, 'timeline.json'), 'utf8'));
  const meta = JSON.parse(fs.readFileSync(path.join(CAP, 'meta.json'), 'utf8'));
  const plan = build(timeline, meta, CAP);
  const browser = await chromium.launch();

  if (TIMES) {
    const out = path.join(BUILD, 'stills');
    fs.mkdirSync(out, { recursive: true });
    for (const t of TIMES) {
      const page = await openStage(browser, plan, scenesAround(plan, t, t));
      await page.evaluate((x) => window.render(x), t);
      await page.screenshot({ path: path.join(out, `t${t.toFixed(2)}.png`) });
      await page.close();
      console.log('still', t);
    }
    await browser.close();
    return;
  }

  const out = path.join(BUILD, 'frames');
  fs.rmSync(out, { recursive: true, force: true });
  fs.mkdirSync(out, { recursive: true });
  const n = Math.ceil(plan.duration * plan.fps);
  const per = Math.ceil(n / WORKERS);
  const t0 = Date.now();
  await Promise.all([...Array(WORKERS).keys()].map(async (w) => {
    const a = w * per, b = Math.min(n, a + per);
    const page = await openStage(browser, plan, scenesAround(plan, a / plan.fps, b / plan.fps));
    for (let i = a; i < b; i++) {
      await page.evaluate((x) => window.render(x), i / plan.fps);
      await page.screenshot({ path: path.join(out, `${String(i).padStart(5, '0')}.jpg`), type: 'jpeg', quality: 93 });
      if ((i - a) % 300 === 0) console.log(`worker ${w}: frame ${i} (${((Date.now() - t0) / 1000).toFixed(0)} s)`);
    }
    await page.close();
  }));
  await browser.close();
  console.log(`${n} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
})();
