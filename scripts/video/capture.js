// Capture the app states the demo video shows, with the boxes render.js
// highlights.
//
//   node scripts/video/capture.js [--url http://localhost:8501] [--out DIR] [--only REGEX]
//
// Needs the app running (python -m streamlit run app/app.py) with no LLM
// configured, and Playwright for Node. Writes DIR/<name>.png (viewport
// 1440 x 900 at device scale 2) and DIR/meta.json: for every capture its size
// in CSS pixels, a label and the boxes of the elements the video points at.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const argv = process.argv.slice(2);
const arg = (k, d) => (argv.includes(`--${k}`) ? argv[argv.indexOf(`--${k}`) + 1] : d);
const BASE = arg('url', 'http://localhost:8501');
const OUT = arg('out', path.join(__dirname, '..', '..', 'build', 'video', 'cap'));
const ONLY = arg('only') ? new RegExp(arg('only')) : null;
const W = 1440;
const H = 900;

async function settle(page, extra = 900) {
  await page.waitForLoadState('networkidle').catch(() => {});
  await page.waitForTimeout(1200);
  await page.waitForFunction(() => {
    const w = document.querySelector('[data-testid="stStatusWidget"]');
    return !w || w.innerText.trim() === '';
  }, null, { timeout: 60000 }).catch(() => {});
  await page.waitForFunction(
    () => [...document.querySelectorAll('.js-plotly-plot')]
      .every((g) => g._fullLayout && g.querySelector('.main-svg')),
    null, { timeout: 30000 }).catch(() => {});
  await page.waitForTimeout(extra);
}

// --- functions evaluated in the page -------------------------------------
const IN_PAGE = `
window.__ua = {
  rect(el) { const r = el.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; },
  box(sel, i = 0) { const el = document.querySelectorAll(sel)[i]; return el ? this.rect(el) : null; },
  boxes(sel) { return [...document.querySelectorAll(sel)].map((el) => this.rect(el)); },
  byText(sel, text) { return [...document.querySelectorAll(sel)].find((e) => e.textContent.trim().startsWith(text)); },
  scroller(el) {
    while (el && el !== document.body) {
      const s = getComputedStyle(el);
      if (/(auto|scroll)/.test(s.overflowY) && el.scrollHeight > el.clientHeight + 2) return el;
      el = el.parentElement;
    }
    return document.scrollingElement;
  },
  scrollTo(el, offset) { el.scrollIntoView({ block: 'start' }); this.scroller(el).scrollTop -= offset; },
  panel() {
    // The console's right-hand panel: the fixed-height block that scrolls.
    let el = document.querySelector('.ua-panel-h');
    while (el && !/(auto|scroll)/.test(getComputedStyle(el).overflowY)) el = el.parentElement;
    return el;
  },
  feeds(panel) {
    const out = [];
    let head = null;
    for (const el of panel.querySelectorAll('.ua-panel-h, .ua-feed')) {
      if (el.classList.contains('ua-panel-h')) { head = el.textContent.trim(); continue; }
      out.push({ head, box: this.rect(el), rows: [...el.querySelectorAll('.ua-row')].map((r) => this.rect(r)) });
    }
    return out;
  },
  plot(sel) {
    const gd = document.querySelector(sel + ' .js-plotly-plot');
    if (!gd || !gd._fullLayout) return null;
    const r = gd.getBoundingClientRect();
    const fl = gd._fullLayout;
    const ax = (id) => fl[id[0] + 'axis' + id.slice(1)];
    const px = (xid, v) => { const a = ax(xid); return r.left + a._offset + a.l2p(a.d2l(v)); };
    const py = (yid, v) => { const a = ax(yid); return r.top + a._offset + a.l2p(a.d2l(v)); };
    const out = { box: [r.left, r.top, r.width, r.height], areas: {}, markers: [], band: [], hlines: [], vrects: [] };
    for (const k of Object.keys(fl)) {
      const m = /^yaxis(\\d*)$/.exec(k);
      if (!m) continue;
      const ya = fl[k];
      const xa = ax('x' + m[1]) || ax('x');
      if (!ya._length || !xa) continue;
      out.areas['y' + m[1]] = [r.left + xa._offset, r.top + ya._offset, xa._length, ya._length];
    }
    for (const t of gd._fullData) {
      if (!t.x || !t.x.length) continue;
      if (t.fill === 'toself') {
        const n = t.x.length / 2;
        const pts = [];
        for (let i = 0; i < n; i++) {
          pts.push([t.x[i], px(t.xaxis, t.x[i]), py(t.yaxis, t.y[i]), py(t.yaxis, t.y[t.y.length - 1 - i])]);
        }
        out.band.push({ yaxis: t.yaxis, pts });
      } else if (t.mode === 'markers') {
        t.x.forEach((x, i) => {
          if (x == null || t.y[i] == null) return;
          out.markers.push({ name: t.name, yaxis: t.yaxis, x, y: t.y[i], px: px(t.xaxis, x), py: py(t.yaxis, t.y[i]) });
        });
      }
    }
    for (const s of fl.shapes || []) {
      const yref = String(s.yref || '').split(' ')[0];
      const xref = String(s.xref || '').split(' ')[0];
      if (s.type === 'line' && s.y0 === s.y1 && /^y\\d*$/.test(yref)) {
        out.hlines.push({ yaxis: yref, y: s.y0, py: py(yref, s.y0) });
      } else if (s.type === 'rect' && /^x\\d*$/.test(xref)) {
        out.vrects.push({ x0: px(xref, s.x0), x1: px(xref, s.x1), yref });
      }
    }
    out.yAt = (id, v) => py(id, v);
    return out;
  },
};`;

async function goto(page, url) {
  await page.goto(BASE + url, { waitUntil: 'domcontentloaded' });
  await settle(page);
  await page.addScriptTag({ content: IN_PAGE });
}

const ev = (page, fn, a) => page.evaluate(fn, a);

// --- what each capture records ---------------------------------------------
async function marineInfo(page) {
  return ev(page, () => {
    const U = window.__ua;
    const panel = U.panel();
    return {
      transport: U.box('.st-key-m_transport'),
      status: U.box('.st-key-m_replay_status'),
      readouts: U.boxes('.st-key-m_replay_status .ua-ros > *'),
      chart: U.box('.st-key-m_main_chart'),
      plot: U.plot('.st-key-m_main_chart'),
      feeds: panel ? U.feeds(panel) : [],
      panel: panel ? U.rect(panel) : null,
      mode: (U.byText('.st-key-m_replay_status .ua-ros > *', 'Advisory mode') || {}).textContent,
    };
  });
}

async function panelShot(page, file, { openSources = false } = {}) {
  if (openSources) {
    const exp = page.locator('[data-testid="stExpander"] summary', { hasText: 'Sources' }).first();
    await exp.click();
    await page.waitForTimeout(800);
  }
  // Show the whole advisory panel instead of its scrolling 760 px window.
  await ev(page, () => {
    const el = window.__ua.panel();
    el.setAttribute('id', 'ua-adv-panel');
    for (const e of [el, el.parentElement]) {
      e.style.height = 'auto';
      e.style.maxHeight = 'none';
      e.style.overflow = 'visible';
    }
  });
  const h = await ev(page, () => document.getElementById('ua-adv-panel').getBoundingClientRect().height);
  await page.setViewportSize({ width: W, height: Math.ceil(Math.max(H, h + 400)) });
  await page.waitForTimeout(700);
  const info = await ev(page, () => {
    const U = window.__ua;
    const p = document.getElementById('ua-adv-panel');
    const o = p.getBoundingClientRect();
    const rel = (el) => { if (!el) return null; const r = el.getBoundingClientRect(); return [r.left - o.left, r.top - o.top, r.width, r.height]; };
    const q = (s) => p.querySelector(s);
    const all = (s) => [...p.querySelectorAll(s)];
    const label = (t) => all('.ua-label').find((e) => e.textContent.trim().startsWith(t));
    const after = (el) => { let n = el && el.closest('[data-testid="stElementContainer"], .element-container'); n = n && n.nextElementSibling; return n; };
    const caption = all('[data-testid="stCaptionContainer"], .stCaption, small, p').find((e) => e.textContent.trim().startsWith('Generator:'));
    return {
      size: [o.width, o.height],
      heading: rel(all('.ua-panel-h').find((e) => e.textContent.trim().startsWith('Advisory'))),
      headline: rel(q('h4')),
      confidence: rel(q('.ua-confidence')),
      why: rel(label('Why')),
      whyList: rel(after(label('Why'))),
      actions: rel(label('Recommended')),
      actionList: rel(after(label('Recommended'))),
      sources: rel(q('[data-testid="stExpander"]')),
      generator: rel(caption),
      generatorText: caption ? caption.textContent.trim() : null,
    };
  });
  await page.locator('#ua-adv-panel').screenshot({ path: file });
  return info;
}

async function energyInfo(page) {
  return ev(page, () => {
    const U = window.__ua;
    const s = document.querySelector('.st-key-e_transport [role="slider"]');
    return {
      step: s ? Number(s.getAttribute('aria-valuenow')) : null,
      transport: U.box('.st-key-e_transport'),
      status: U.box('.st-key-e_replay_status'),
      readouts: U.boxes('.st-key-e_replay_status .ua-ros > *'),
      target: ((U.byText('.st-key-e_replay_status .ua-ros > *', 'Target hour') || {}).textContent || '').replace('Target hour', '').trim(),
      chart: U.box('.st-key-e_main_chart'),
      plot: U.plot('.st-key-e_main_chart'),
      reserve: U.box('.st-key-e_reserve_chart'),
      reservePlot: U.plot('.st-key-e_reserve_chart'),
      feed: U.box('.ua-feed'),
    };
  });
}

async function noiseMarineInfo(page) {
  return ev(page, () => {
    const U = window.__ua;
    const ros = document.querySelectorAll('.ua-ros.wide')[0];
    return {
      level: U.box('.st-key-n_level'),
      scen: U.box('.st-key-n_scen'),
      readouts: [...ros.children].map((e) => U.rect(e)),
      voyage: U.box('.st-key-n_voyage'),
      plot: U.plot('.st-key-n_voyage'),
    };
  });
}

async function shoot(page, file, full = false) {
  if (full) {
    const h = await ev(page, () => {
      const m = document.querySelector('[data-testid="stMain"]') || document.body;
      return m.scrollHeight;
    });
    await page.setViewportSize({ width: W, height: Math.ceil(h + 40) });
    await page.waitForTimeout(900);
  }
  await ev(page, () => document.activeElement && document.activeElement.blur());
  await page.mouse.move(W - 4, 4);
  await page.screenshot({ path: file });
}

// --- the capture list --------------------------------------------------------
function captures(energyDefault) {
  const c = [];
  c.push({
    name: 'overview', url: '/', full: true,
    info: (p) => ev(p, () => {
      const U = window.__ua;
      return {
        hero: U.box('.st-key-o_hero'), plot: U.plot('.st-key-o_hero'),
        stats: U.boxes('.ua-stats > *'), statsAll: U.box('.ua-stats'),
        steps: U.boxes('.ua-steps > *'), stepsAll: U.box('.ua-steps'),
      };
    }),
  });
  for (const h of [...range(318, 347), ...range(422, 435)]) {
    c.push({ name: `marine_h${h}`, url: `/marine_console?hour=${h}`, label: `Hour ${h}`, info: marineInfo });
  }
  for (const x of [0, 5]) {
    c.push({
      name: `advisory_x${x}`, url: `/marine_console?hour=435&extra=${x}`, label: 'Hour 435',
      custom: async (p, file) => ({ ...(await marineInfo(p)), panelInfo: await panelShot(p, file) }),
    });
  }
  c.push({
    name: 'advisory_sources', url: '/marine_console?hour=435', label: 'Hour 435',
    custom: async (p, file) => ({ panelInfo: await panelShot(p, file, { openSources: true }) }),
  });
  if (energyDefault != null) {
    for (let s = energyDefault - 8; s <= energyDefault + 16; s++) {
      // taller viewport: the reserve chart sits below the first 900 px
      c.push({ name: `energy_s${s}`, url: `/energy_console?hour=${s}`, vh: 1150, info: energyInfo });
    }
  }
  c.push({
    name: 'energy_rollcov', url: '/energy_console',
    before: (p) => ev(p, () => window.__ua.scrollTo(
      window.__ua.byText('h3', 'Does the stated'), 90)),
    info: (p) => ev(p, () => {
      const U = window.__ua;
      const pl = U.plot('.st-key-e_rollcov_chart');
      return { chart: U.box('.st-key-e_rollcov_chart'), plot: pl, y90: pl.yAt('y', 0.9), heading: U.rect(U.byText('h3', 'Does the stated')) };
    }),
  });
  c.push({
    name: 'noise_top', url: '/stress_test',
    info: (p) => ev(p, () => {
      const U = window.__ua;
      return { title: U.box('h1'), stats: U.boxes('.ua-stats > *'), statsAll: U.box('.ua-stats') };
    }),
  });
  const toLevel8 = async (p) => {
    const thumb = p.locator('.st-key-n_level [role="slider"]');
    for (let i = 0; i < 2; i++) {
      await thumb.focus();
      await p.keyboard.press('ArrowRight');
      await settle(p, 600);
    }
  };
  const marineView = (p) => ev(p, () => window.__ua.scrollTo(window.__ua.byText('h3', 'Marine: noisier'), 84));
  c.push({
    name: 'noise_m8_matched', url: '/stress_test',
    before: async (p) => { await toLevel8(p); await marineView(p); }, info: noiseMarineInfo,
    extraShots: [{ name: 'crop_voyage', sel: '.st-key-n_voyage' }, { name: 'crop_bias', sel: '.st-key-n_bias' },
      { name: 'crop_fault', sel: '.st-key-n_fault' }],
  });
  c.push({
    name: 'noise_m8_stale', url: '/stress_test',
    before: async (p) => {
      await toLevel8(p);
      await p.locator('.st-key-n_scen button', { hasText: 'Not recalibrated' }).click();
      await settle(p, 800);
      await marineView(p);
    },
    info: noiseMarineInfo,
  });
  c.push({
    name: 'noise_energy', url: '/stress_test',
    before: (p) => ev(p, () => window.__ua.scrollTo(window.__ua.byText('h3', 'Energy: frozen'), 84)),
    info: (p) => ev(p, () => {
      const U = window.__ua;
      const ros = document.querySelectorAll('.ua-ros.wide')[1];
      return { heading: U.rect(U.byText('h3', 'Energy: frozen')), readouts: [...ros.children].map((e) => U.rect(e)),
        fault: U.box('.st-key-n_fault'), plot: U.plot('.st-key-n_fault') };
    }),
  });
  return c;
}

function range(a, b) { const r = []; for (let i = a; i <= b; i++) r.push(i); return r; }

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const metaPath = path.join(OUT, 'meta.json');
  const meta = fs.existsSync(metaPath) ? JSON.parse(fs.readFileSync(metaPath, 'utf8')) : {};
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2 });

  let page = await ctx.newPage();
  await goto(page, '/energy_console');
  const energyDefault = (await energyInfo(page)).step;
  await page.close();
  console.log('energy default step', energyDefault);
  meta._energyDefault = energyDefault;

  for (const cap of captures(energyDefault)) {
    if (ONLY && !ONLY.test(cap.name)) continue;
    page = await ctx.newPage();
    await page.setViewportSize({ width: W, height: cap.vh || H });
    await goto(page, cap.url);
    if (cap.before) { await cap.before(page); await page.waitForTimeout(700); }
    const file = path.join(OUT, `${cap.name}.png`);
    let info;
    if (cap.custom) {
      info = await cap.custom(page, file);
    } else {
      if (cap.full) await shoot(page, file, true);
      info = cap.info ? await cap.info(page) : {};
      if (!cap.full) await shoot(page, file);
    }
    const vp = page.viewportSize();
    const size = info.panelInfo ? info.panelInfo.size : [vp.width, vp.height];
    meta[cap.name] = { file: `${cap.name}.png`, size, label: cap.label || null, info };
    for (const x of cap.extraShots || []) {
      const f = path.join(OUT, `${x.name}.png`);
      await page.locator(x.sel).scrollIntoViewIfNeeded();
      await page.waitForTimeout(400);
      const r = await page.locator(x.sel).boundingBox();
      await page.locator(x.sel).screenshot({ path: f });
      meta[x.name] = { file: `${x.name}.png`, size: [r.width, r.height], label: null, info: {} };
    }
    console.log('captured', cap.name);
    await page.close();
    fs.writeFileSync(metaPath, JSON.stringify(meta, null, 1));
  }
  await browser.close();
})();
