// Capture the app states the demo video shows, with the boxes render.js
// highlights.
//
//   node scripts/video/capture.js [--url http://localhost:8501] [--out DIR] [--only REGEX]
//
// Needs the app running (python -m streamlit run app/app.py) with no LLM
// configured, and Playwright for Node. Writes DIR/<name>.png (1440 CSS px wide
// at device scale 2) and DIR/meta.json: for every capture its size in CSS
// pixels, a label and the boxes of the elements the video points at.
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
  visible(el) { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; },
  box(sel, i = 0) { const el = [...document.querySelectorAll(sel)].filter((e) => this.visible(e))[i]; return el ? this.rect(el) : null; },
  boxes(sel) { return [...document.querySelectorAll(sel)].filter((e) => this.visible(e)).map((el) => this.rect(el)); },
  byText(sel, text) {
    return [...document.querySelectorAll(sel)].find((e) => this.visible(e) && e.textContent.trim().startsWith(text));
  },
  scroller(el) {
    while (el && el !== document.body) {
      const s = getComputedStyle(el);
      if (/(auto|scroll)/.test(s.overflowY) && el.scrollHeight > el.clientHeight + 2) return el;
      el = el.parentElement;
    }
    return document.scrollingElement;
  },
  scrollTo(el, offset) { el.scrollIntoView({ block: 'start' }); this.scroller(el).scrollTop -= offset; },
  wideReadouts() {
    const ros = [...document.querySelectorAll('.ua-ros.wide')].find((e) => this.visible(e));
    return ros ? [...ros.children].map((e) => this.rect(e)) : [];
  },
  // Alert feeds in page order: [{head, box, rows: [{box, text}]}]
  feeds() {
    const out = [];
    let head = null;
    for (const el of document.querySelectorAll('.ua-panel-h, .ua-feed')) {
      if (!this.visible(el)) continue;
      if (el.classList.contains('ua-panel-h')) { head = el.textContent.trim(); continue; }
      out.push({ head, box: this.rect(el),
        rows: [...el.querySelectorAll('.ua-row')].map((r) => ({ box: this.rect(r), text: r.textContent.replace(/\\s+/g, ' ').trim() })) });
    }
    return out;
  },
  // The right-hand column that holds the advisory, from its heading to the
  // provenance caption at its end ("Text: ... Advisory only ...").
  advisory() {
    const h = this.byText('.ua-panel-h', 'Advisory');
    if (!h) return null;
    const col = h.closest('[data-testid="stColumn"]') || h.parentElement;
    const c = col.getBoundingClientRect();
    const top = h.getBoundingClientRect().top;
    const end = [...col.querySelectorAll('[data-testid="stCaptionContainer"]')]
      .filter((e) => this.visible(e)).pop();
    const bottom = end ? end.getBoundingClientRect().bottom : top + 400;
    return [c.left, top, c.width, bottom - top];
  },
  plot(sel) {
    const gd = [...document.querySelectorAll(sel + ' .js-plotly-plot')].find((g) => this.visible(g));
    if (!gd || !gd._fullLayout) return null;
    const r = gd.getBoundingClientRect();
    const fl = gd._fullLayout;
    const ax = (id) => fl[id[0] + 'axis' + id.slice(1)];
    const px = (xid, v) => { const a = ax(xid); return r.left + a._offset + a.l2p(a.d2l(v)); };
    const py = (yid, v) => { const a = ax(yid); return r.top + a._offset + a.l2p(a.d2l(v)); };
    const out = { box: [r.left, r.top, r.width, r.height], areas: {}, markers: [], band: [], lines: {}, hlines: [], vrects: [] };
    for (const k of Object.keys(fl)) {
      const m = /^yaxis(\\d*)$/.exec(k);
      if (!m) continue;
      const ya = fl[k];
      const xa = ax('x' + m[1]) || ax('x');
      if (!ya._length || !xa) continue;
      out.areas['y' + m[1]] = [r.left + xa._offset, r.top + ya._offset, xa._length, ya._length];
    }
    const X = (x) => (typeof x === 'number' ? x : String(x).replace('T', ' '));
    for (const t of gd._fullData) {
      if (!t.x || !t.x.length) continue;
      if (t.fill === 'toself') {
        const n = t.x.length / 2;
        const pts = [];
        for (let i = 0; i < n; i++) {
          pts.push([X(t.x[i]), px(t.xaxis, t.x[i]), py(t.yaxis, t.y[i]), py(t.yaxis, t.y[t.y.length - 1 - i])]);
        }
        out.band.push({ yaxis: t.yaxis, pts });
      } else if (t.mode === 'markers') {
        t.x.forEach((x, i) => {
          if (x == null || t.y[i] == null) return;
          out.markers.push({ name: t.name, yaxis: t.yaxis, x: X(x), y: t.y[i], px: px(t.xaxis, x), py: py(t.yaxis, t.y[i]) });
        });
      } else if (t.mode === 'lines' && t.name && t.x.length <= 400) {
        out.lines[t.name] = [...t.x].map((x, i) => [X(x), px(t.xaxis, x), py(t.yaxis, t.y[i])]);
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
  // every page shows readouts or figures once its script has run
  await page.waitForSelector('.ua-ros, .ua-stats', { timeout: 120000 });
  await settle(page);
  await page.addScriptTag({ content: IN_PAGE });
}

const ev = (page, fn, a) => page.evaluate(fn, a);

// --- what each capture records ---------------------------------------------
async function marineInfo(page) {
  return ev(page, () => {
    const U = window.__ua;
    return {
      transport: U.box('.st-key-m_transport'),
      status: U.box('.st-key-m_replay_status'),
      readouts: U.boxes('.st-key-m_replay_status .ua-ros > *'),
      notice: U.box('.ua-notice'),
      chart: U.box('.st-key-m_main_chart'),
      plot: U.plot('.st-key-m_main_chart'),
      sparks: U.box('.st-key-m_sparks'),
      feeds: U.feeds(),
      advisory: U.advisory(),
      headline: U.box('.ua-adv-h'),
      mode: (U.byText('.st-key-m_replay_status .ua-ros > *', 'Advisory mode') || {}).textContent,
    };
  });
}

// The advisory column on its own, clipped from the full page.
async function panelShot(page, file, { openSources = false } = {}) {
  await page.setViewportSize({ width: W, height: 2200 });
  await page.waitForTimeout(900);
  if (openSources) {
    const exp = page.locator('[data-testid="stExpander"] summary', { hasText: 'Sources' }).first();
    await exp.click();
    await page.waitForTimeout(900);
  }
  await ev(page, () => document.activeElement && document.activeElement.blur());
  await page.mouse.move(W - 4, 2190);
  const pad = 14;
  const info = await ev(page, (pad) => {
    const U = window.__ua;
    const a = U.advisory();
    const o = [a[0] - pad, a[1] - pad, a[2] + 2 * pad, a[3] + 2 * pad];
    const rel = (el) => { if (!el) return null; const r = el.getBoundingClientRect(); return [r.left - o[0], r.top - o[1], r.width, r.height]; };
    const col = U.byText('.ua-panel-h', 'Advisory').closest('[data-testid="stColumn"]');
    const all = (s) => [...col.querySelectorAll(s)].filter((e) => U.visible(e));
    const label = (t) => all('.ua-label').find((e) => e.textContent.trim().startsWith(t));
    const next = (el) => el && el.nextElementSibling;
    const caption = all('[data-testid="stCaptionContainer"]').find((e) => e.textContent.trim().startsWith('Text:'));
    return {
      clip: o,
      size: [o[2], o[3]],
      heading: rel(U.byText('.ua-panel-h', 'Advisory')),
      headline: rel(col.querySelector('.ua-adv-h')),
      confidence: rel(col.querySelector('.ua-confidence')),
      why: rel(label('Why')),
      whyList: rel(next(label('Why'))),
      actions: rel(label('Recommended')),
      actionList: rel(next(label('Recommended'))),
      sources: rel(col.querySelector('[data-testid="stExpander"]')),
      generator: rel(caption),
      generatorText: caption ? caption.textContent.trim() : null,
    };
  }, pad);
  const [x, y, w, h] = info.clip;
  await page.screenshot({ path: file, clip: { x, y, width: w, height: h } });
  return info;
}

async function energyInfo(page) {
  return ev(page, () => {
    const U = window.__ua;
    const s = document.querySelector('.st-key-e_transport input[type="range"]');
    return {
      step: s ? Number(s.value) : null,
      transport: U.box('.st-key-e_transport'),
      status: U.box('.st-key-e_replay_status'),
      readouts: U.boxes('.st-key-e_replay_status .ua-ros > *'),
      target: (() => { const e = U.byText('.st-key-e_replay_status .ua-ros > *', 'Target hour'); const v = e && e.querySelector('.ua-ro-v'); return v ? v.textContent : ''; })(),
      chart: U.box('.st-key-e_main_chart'),
      plot: U.plot('.st-key-e_main_chart'),
      reserve: U.box('.st-key-e_reserve_chart'),
      feeds: U.feeds(),
    };
  });
}

async function noiseMarineInfo(page) {
  return ev(page, () => {
    const U = window.__ua;
    return {
      heading: U.rect(U.byText('h3', 'Marine: noisier')),
      level: U.box('.st-key-n_level'),
      scen: U.box('.st-key-n_scen'),
      readouts: U.wideReadouts(),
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
  // the watch scene shows the top of the console; the confirmed scene pans
  // down to the two alert feeds, with ground truth on
  for (const h of range(318, 347)) {
    c.push({ name: `marine_h${h}`, url: `/marine_console?hour=${h}`, vh: 1150, label: `Hour ${h}`, info: marineInfo });
  }
  for (const h of range(422, 435)) {
    c.push({ name: `marine_t${h}`, url: `/marine_console?hour=${h}&truth=1`, vh: 1500, label: `Hour ${h}`, info: marineInfo });
  }
  // the same Watch at hour 347, without and with five alerts from other assets
  for (const x of [0, 5]) {
    c.push({
      name: `advisory_x${x}`, url: `/marine_console?hour=347&extra=${x}`, label: 'Hour 347',
      custom: async (p, file) => ({ ...(await marineInfo(p)), panelInfo: await panelShot(p, file) }),
    });
  }
  c.push({
    name: 'advisory_sources', url: '/marine_console?hour=435', label: 'Hour 435',
    custom: async (p, file) => ({ panelInfo: await panelShot(p, file, { openSources: true }) }),
  });
  c.push({
    name: 'validation_top', url: '/trust_validation',
    info: (p) => ev(p, () => {
      const U = window.__ua;
      const note = [...document.querySelectorAll('[data-testid="stCaptionContainer"]')]
        .find((e) => U.visible(e) && e.textContent.trim().startsWith('The 90%'));
      const texts = [...document.querySelectorAll('.ua-stats > *')].map((e) => [
        e.querySelector('.ua-stat-v').textContent.trim(), e.querySelector('.ua-stat-l').textContent.trim()]);
      return { title: U.box('h1'), stats: U.boxes('.ua-stats > *'), statsAll: U.box('.ua-stats'), texts,
        note: note ? U.rect(note) : null };
    }),
  });
  if (energyDefault != null) {
    for (let s = energyDefault; s <= energyDefault + 16; s++) {
      c.push({ name: `energy_s${s}`, url: `/energy_console?hour=${s}`, vh: 1150, info: energyInfo });
    }
  }
  c.push({
    name: 'energy_rollcov', url: '/energy_console', full: true,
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
      return { title: U.box('h1'), stats: U.boxes('.ua-stats > *'), statsAll: U.box('.ua-stats'),
        tabs: U.box('[role="tablist"]') };
    }),
  });
  const toLevel8 = async (p) => {
    const thumb = p.locator('.st-key-n_level input[type="range"]');
    for (let i = 0; i < 8; i++) {
      const v = await thumb.getAttribute('aria-valuetext');
      if (v && v.startsWith('8')) break;
      await thumb.focus();
      await p.keyboard.press('ArrowRight');
      await settle(p, 600);
    }
  };
  const marineView = (p) => ev(p, () => window.__ua.scrollTo(window.__ua.byText('h3', 'Marine: noisier'), 84));
  c.push({
    name: 'noise_m8_matched', url: '/stress_test', vh: 1000,
    before: async (p) => { await toLevel8(p); await marineView(p); }, info: noiseMarineInfo,
  });
  c.push({
    name: 'noise_m8_stale', url: '/stress_test', vh: 1000,
    before: async (p) => {
      await toLevel8(p);
      await p.locator('.st-key-n_scen button', { hasText: 'Not recalibrated' }).click();
      await settle(p, 800);
      await marineView(p);
    },
    info: noiseMarineInfo,
  });
  c.push({
    name: 'noise_energy', url: '/stress_test', vh: 1000,
    before: async (p) => {
      await p.getByRole('tab', { name: 'Frozen grid feeds' }).click();
      await settle(p, 900);
      await ev(p, () => window.__ua.scrollTo(window.__ua.byText('h3', 'Energy: frozen'), 84));
    },
    info: (p) => ev(p, () => {
      const U = window.__ua;
      return { heading: U.rect(U.byText('h3', 'Energy: frozen')), readouts: U.wideReadouts(),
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
    console.log('captured', cap.name);
    await page.close();
    fs.writeFileSync(metaPath, JSON.stringify(meta, null, 1));
  }
  await browser.close();
})();
