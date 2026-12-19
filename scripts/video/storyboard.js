// What each scene of the demo video shows and when: panes of app captures,
// the boxes drawn over them, the notes beside them. Times come from the
// narration timeline, boxes from the capture metadata (capture.js), and the
// few numbers in the side notes from the pipeline artifacts.
const fs = require('fs');
const path = require('path');

const ART = path.join(__dirname, '..', '..', 'artifacts');
const COL = {
  INK: '#E7EDF3', INK2: '#93A4B5', INK3: '#6B7D8F', BAND: '#4C9BE8',
  WATCH: '#F2A93B', ALARM: '#EF5350', ACCENT: '#FF7A1A',
};
const SHOT = [80, 150, 1248, 780];   // pane beside the notes column (aspect 1.6)
const WIDE = [80, 150, 1760, 780];   // full-width pane
const SIDE = [1392, 168, 448];       // notes column: x, y, width

function build(timeline, meta, capDir) {
  const T = Object.fromEntries(timeline.scenes.map((s) => [s.id, s]));
  const st = (id, k) => T[id].sentences[k].start;
  const en = (id, k) => T[id].sentences[k].end;
  const at = (id, k, u) => st(id, k) + u * (en(id, k) - st(id, k)); // a point inside a sentence
  const A = (id) => T[id].start;
  const Z = (id) => T[id].end;
  const cap = (name) => {
    if (!meta[name]) throw new Error(`missing capture ${name}`);
    return meta[name];
  };
  const frame = (name) => {
    const m = cap(name);
    return { src: 'file://' + path.resolve(capDir, m.file), w: m.size[0], h: m.size[1] };
  };
  const info = (name) => cap(name).info;
  const crop = (rect, x, y, w) => [x, y, w, (w * rect[3]) / rect[2]];
  const union = (...rs) => {
    const x0 = Math.min(...rs.map((r) => r[0])), y0 = Math.min(...rs.map((r) => r[1]));
    const x1 = Math.max(...rs.map((r) => r[0] + r[2])), y1 = Math.max(...rs.map((r) => r[1] + r[3]));
    return [x0, y0, x1 - x0, y1 - y0];
  };
  const marker = (inf, name, x, s = 30) => {
    const m = inf.plot.markers.find((k) => k.name === name && String(k.x) === String(x));
    if (!m) throw new Error(`no ${name} marker at ${x}`);
    return [m.px - s / 2, m.py - s / 2, s, s];
  };
  const band = (inf, x0, x1, yaxis = 'y') => {
    const b = inf.plot.band.find((k) => k.yaxis === yaxis);
    const pts = b.pts.filter((p) => Number(p[0]) >= x0 && Number(p[0]) <= x1);
    const xs = pts.map((p) => p[1]);
    const ys = pts.flatMap((p) => [p[2], p[3]]);
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)];
  };
  const feed = (inf, head) => {
    const f = inf.feeds.find((k) => k.head === head);
    if (!f) throw new Error(`no feed ${head}`);
    return f;
  };
  const feedRow = (inf, head, ...words) => {
    const r = feed(inf, head).rows.find((k) => words.every((w) => k.text.includes(w)));
    if (!r) throw new Error(`no row ${words} in ${head}`);
    return r.box;
  };
  const linePt = (inf, name, prefix) => {
    const p = (inf.plot.lines[name] || []).find((k) => String(k[0]).startsWith(prefix));
    if (!p) throw new Error(`no ${name} point at ${prefix}`);
    return p;
  };
  const area = (inf, id = 'y') => inf.plot.areas[id];
  const ro = (r) => [r[0] - 8, r[1], r[2] - 8, r[3]]; // a readout cell minus its 1rem right padding
  const modeOf = (name) => (info(name).mode || '').replace('Advisory mode', '').trim();
  const range = (a, b, f) => { const r = []; for (let i = a; i <= b; i++) r.push(f(i)); return r; };
  const pct = (v, d = 1) => `${(100 * v).toFixed(d)}%`;

  const mm = JSON.parse(fs.readFileSync(path.join(ART, 'marine_metrics.json'), 'utf8'));
  const em = JSON.parse(fs.readFileSync(path.join(ART, 'energy_metrics.json'), 'utf8'));
  const ep = mm.targets.kMc.voyage.episodes;
  const ecov = Object.fromEntries((em.coverage_steps || []).map((s) => [s.step, s.coverage]));

  const scenes = [];
  const add = (id, spec) => scenes.push({ id, title: T[id].title, start: A(id), end: Z(id), ...spec });

  // 1 -- title card over the real kMc band from the overview chart
  const motif = motifFrom(info('overview'));
  add('intro', {
    card: {
      title: 'When should an operator<br>trust an AI alert?', titleAt: A('intro') + 0.1,
      lines: [
        { text: 'Uncertainty-aware decision agent', top: 488, t: st('intro', 1) - 0.3, strong: true },
        { text: 'Independent research demo, University of Turku', top: 546, t: st('intro', 1) + 0.2 },
      ],
      motif,
    },
  });

  // 2 -- overview page: the hero chart, the coverage figure, how it works
  {
    const ov = info('overview');
    const r0 = [40, ov.hero[1] - 84, 1360, 850];
    const r1 = [40, Math.min(cap('overview').size[1] - 850, ov.stepsAll[1] + ov.stepsAll[3] + 40 - 850), 1360, 850];
    add('method', {
      panes: [{
        rect: SHOT, frames: [frame('overview')], t0: A('method') - 1, t1: Z('method') + 1,
        crops: [{ t: 0, r: r0 }, { t: st('method', 2) - 0.1, r: r0 }, { t: st('method', 2) + 1.0, r: r1 }],
        boxes: [
          { t0: st('method', 0) + 0.4, t1: st('method', 1), r: area(ov), color: COL.BAND },
          { t0: st('method', 1) + 0.2, t1: st('method', 2) + 1.0, r: ov.stats[1], color: COL.BAND },
          { t0: st('method', 2) + 1.1, t1: Z('method') + 1, r: ov.steps[1], color: COL.ACCENT },
        ],
      }],
      side: {
        rect: SIDE, ctx: { label: 'Overview', value: 'Hours 300 to 470' },
        notes: [
          { t: st('method', 0) + 0.4, text: 'Health and load estimates', color: COL.BAND, mark: 'square' },
          { t: st('method', 1) + 0.2, text: '90% interval: true value inside in about 9 of 10 cases', color: COL.BAND, mark: 'square' },
          { t: st('method', 2) + 1.1, text: 'Alerts that cite procedures', color: COL.ACCENT, mark: 'square' },
        ],
      },
    });
  }

  // 3 -- marine replay up to the Watch on compressor health at hour 347
  {
    const names = range(318, 347, (h) => `marine_h${h}`);
    const last = info('marine_h347');
    const view = [40, last.readouts[0][1] - 12, 1360, 850];
    add('watch', {
      panes: [{
        rect: SHOT, frames: names.map(frame), flip: { t0: A('watch') + 0.2, t1: st('watch', 1) + 0.2 },
        ctxSource: true, t0: A('watch') - 1, t1: Z('watch') + 1, crops: [{ t: 0, r: view }],
        boxes: [
          { t0: st('watch', 1) + 0.3, t1: st('watch', 2) + 0.4, r: band(last, 290, 347), color: COL.BAND },
          { t0: at('watch', 2, 0.25), t1: Z('watch') + 1, r: marker(last, 'Watch', 347), color: COL.WATCH, pad: 4 },
          { t0: at('watch', 2, 0.4), t1: Z('watch') + 1, r: ro(last.readouts[2]), color: COL.WATCH, pad: 3 },
          { t0: at('watch', 2, 0.6), t1: Z('watch') + 1, r: last.notice, color: COL.INK2, pad: 4 },
        ],
      }],
      side: {
        rect: SIDE, ctx: { label: 'Marine console', values: names.map((n) => cap(n).label) },
        notes: [
          { t: st('watch', 1) + 0.3, text: '90% interval', color: COL.BAND, mark: 'square' },
          { t: at('watch', 2, 0.25), text: 'Watch: the interval reaches the threshold', color: COL.WATCH, mark: 'ring' },
          { t: at('watch', 2, 0.6), text: 'Gather evidence, no action yet', color: COL.INK2, mark: 'square' },
        ],
      },
    });
  }

  // 4 -- the Confirmed alert at hour 432 (ground truth on), the two feeds,
  //      then the false-alarm figure from the Validation page
  {
    const names = range(422, 435, (h) => `marine_t${h}`);
    const last = info('marine_t435');
    const view = [40, last.readouts[0][1] - 12, 1360, 850];
    const ua = feed(last, 'Uncertainty-aware agent');
    const nv = feed(last, 'Conventional alarms');
    const fb = union(ua.box, nv.box);
    const down = [40, Math.min(cap('marine_t435').size[1] - 850, fb[1] + fb[3] + 30 - 850), 1360, 850];
    const val = info('validation_top');
    const range95 = /about ([\d.]+×) to ([\d.]+×)/.exec(val.texts[0][1]);
    const swap = st('confirmed', 3) - 0.3;
    add('confirmed', {
      panes: [
        {
          rect: SHOT, frames: names.map(frame), flip: { t0: A('confirmed') + 0.2, t1: st('confirmed', 0) + 1.2 },
          ctxSource: true, t0: A('confirmed') - 1, t1: swap + 0.2,
          crops: [{ t: 0, r: view }, { t: st('confirmed', 2) - 0.1, r: view }, { t: st('confirmed', 2) + 1.0, r: down }],
          boxes: [
            { t0: st('confirmed', 0) + 1.3, t1: st('confirmed', 1) + 0.1,
              r: union(marker(last, 'Confirmed', 432), band(last, 430, 434)), color: COL.ALARM, pad: 5 },
            { t0: st('confirmed', 0) + 1.5, t1: st('confirmed', 1) + 0.1, r: ro(last.readouts[2]), color: COL.ALARM, pad: 3 },
            ...[361, 387].map((x) => ({
              t0: st('confirmed', 1) + 0.3, t1: st('confirmed', 2) - 0.1, r: marker(last, 'False alarm', x, 26),
              color: COL.INK2, pad: 3 })),
            { t0: st('confirmed', 2) + 1.1, t1: swap + 0.2, r: feedRow(last, 'Uncertainty-aware agent', 'Watch', 'Hour 405'),
              color: COL.WATCH, pad: 3 },
            { t0: st('confirmed', 2) + 1.4, t1: swap + 0.2, r: feedRow(last, 'Uncertainty-aware agent', 'Confirmed', 'Hour 432'),
              color: COL.ALARM, pad: 3 },
          ],
        },
        {
          rect: SHOT, frames: [frame('validation_top')], t0: swap, t1: Z('confirmed') + 1,
          crops: [{ t: 0, r: [40, val.title[1] - 34, 1360, 850] }],
          boxes: [{ t0: st('confirmed', 3) + 0.3, t1: Z('confirmed') + 1, r: val.stats[0], color: COL.ACCENT, pad: 8 }],
        },
      ],
      side: {
        rect: SIDE,
        ctx: { label: 'Marine console', values: names.map((n) => cap(n).label),
          after: { t: swap, label: 'Validation', value: 'Held-out test data' } },
        notes: [
          { t: st('confirmed', 0) + 1.3, text: 'Confirmed: the whole interval is past the threshold', color: COL.ALARM, mark: 'diamond' },
          { t: st('confirmed', 1) + 0.3, text: 'Conventional alarm while the compressor was healthy', color: COL.INK2, mark: 'tri' },
          { t: st('confirmed', 2) + 1.1,
            text: `Watch ${ep.ua_watch.detection_delay_steps} h after the fault, Confirmed after ${ep.ua_confirmed.detection_delay_steps} h`,
            color: COL.WATCH, mark: 'square' },
          { t: st('confirmed', 3) + 0.3, text: `${val.texts[0][0]} fewer false alarms on test data`, color: COL.ACCENT, mark: 'square' },
          ...(range95 ? [{ t: at('confirmed', 3, 0.45), text: `Range ${range95[1]} to ${range95[2]}: few events`,
            color: COL.ACCENT, mark: 'square' }] : []),
        ],
      },
    });
  }

  // 5 -- the same Watch with no other alerts and with five more from other assets
  {
    const L = [150, 214, 760, 700];
    const R = [1010, 214, 760, 700];
    const p0 = info('advisory_x0').panelInfo;
    const p5 = info('advisory_x5').panelInfo;
    const top0 = crop(L, 0, 0, p0.size[0]);
    const end0 = crop(L, 0, Math.max(0, p0.size[1] - top0[3]), p0.size[0]);
    const top5 = crop(R, 0, 0, p5.size[0]);
    const end5 = crop(R, 0, Math.max(0, p5.size[1] - top5[3]), p5.size[0]);
    const s0 = st('overload', 0), s1 = st('overload', 1), s2 = st('overload', 2);
    add('overload', {
      panes: [
        {
          rect: L, frames: [frame('advisory_x0')], t0: A('overload') - 1, t1: Z('overload') + 1,
          label: `<b>${modeOf('advisory_x0')}</b>no other alerts`,
          crops: [{ t: 0, r: top0 }, { t: s0 + 0.3, r: top0 }, { t: s0 + 2.2, r: end0 },
            { t: s2 - 0.3, r: end0 }, { t: s2 + 0.6, r: top0 }],
          boxes: [{ t0: s2 + 0.7, t1: Z('overload') + 1, r: p0.confidence, color: COL.BAND, pad: 4 }],
        },
        {
          rect: R, frames: [frame('advisory_x5')], t0: A('overload') - 1, t1: Z('overload') + 1,
          label: `<b>${modeOf('advisory_x5')}</b>five more alerts from other assets`,
          crops: [{ t: 0, r: top5 }, { t: at('overload', 2, 0.35), r: top5 }, { t: at('overload', 2, 0.6), r: end5 }],
          boxes: [
            { t0: s1 + 0.6, t1: s2 - 0.1, r: union(p5.actions, p5.actionList), color: COL.ACCENT, pad: 4 },
            { t0: s2 + 0.7, t1: Z('overload') + 1, r: p5.confidence, color: COL.BAND, pad: 4 },
            { t0: at('overload', 2, 0.62), t1: Z('overload') + 1, r: p5.generator, color: COL.ACCENT, pad: 4 },
          ],
        },
      ],
    });
  }

  // 6 -- energy console played from 09 May: a Confirmed shortfall risk, then
  //      a real shortfall; then the rolling coverage chart
  {
    const d = meta._energyDefault;
    const dw = em.demo_window || {};
    const all = range(d, d + 16, (s) => `energy_s${s}`).filter((n) => meta[n]);
    const shortAt = String(dw.shortfall_time || '').slice(0, 16).replace('T', ' ');
    const lastPt = (n) => { const a = info(n).plot.lines.Actual; return a[a.length - 1]; };
    let k = all.findIndex((n) => String(lastPt(n)[0]).startsWith(shortAt));
    if (k < 0) k = all.length - 1;
    const names = all.slice(0, k + 1);
    // the Confirmed shortfall-risk alert before the shortfall: its target hour,
    // the first frame that shows it, its marker and its feed row
    const tgt = new Date(Date.parse(String(dw.alert_time).replace(' ', 'T')) + (em.horizon_h || 0) * 3600e3);
    const alertAt = tgt.toISOString().slice(0, 16).replace('T', ' ');
    const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    const alertLabel = `${String(tgt.getUTCDate()).padStart(2, '0')} ${MON[tgt.getUTCMonth()]} ${alertAt.slice(11)}`;
    const confM = (inf) => inf.plot.markers.find((q) => q.name === 'Confirmed' && String(q.x).startsWith(alertAt));
    const c = names.findIndex((n) => confM(info(n)));
    if (c < 0) throw new Error(`no Confirmed marker at ${alertAt}`);
    const fc = info(names[c]);
    const fs_ = info(names[k]);
    const confBox = (inf) => { const m = confM(inf); return [m.px - 15, m.py - 15, 30, 30]; };
    const confRow = (inf) => feedRow(inf, 'Uncertainty-aware agent', 'Confirmed', alertLabel);
    const act = linePt(fs_, 'Actual', shortAt);
    const com = linePt(fs_, 'Committed capacity', shortAt);
    const gap = [act[1] - 14, act[2] - 14, 28, com[2] - act[2] + 28];
    const view = [40, fs_.readouts[0][1] - 12, 1360, 850];
    // frames up to the alert across the first sentence and a bit, a hold,
    // then the hours up to the shortfall
    const tA = A('energy') + 0.3, tC = st('energy', 1) + 0.9, tH = at('energy', 1, 0.5);
    const times = names.map((_, i) => (i <= c ? tA + (i / Math.max(1, c)) * (tC - tA) : tH + (i - c) * 0.35));
    const tS = tH + (k - c) * 0.35;
    const rc = info('energy_rollcov');
    const swap = st('energy', 2) - 0.2;
    const ra = area(rc);
    add('energy', {
      panes: [
        {
          rect: SHOT, frames: names.map(frame), flip: { times }, ctxSource: true,
          t0: A('energy') - 1, t1: swap + 0.2, crops: [{ t: 0, r: view }],
          boxes: [
            { t0: st('energy', 0) + 0.8, t1: tC - 0.1, r: area(fs_), color: COL.BAND },
            { t0: tC + 0.05, t1: tH - 0.05, r: confBox(fc), color: COL.ALARM, pad: 4 },
            { t0: tC + 0.2, t1: tH - 0.05, r: confRow(fc), color: COL.ALARM, pad: 5 },
            { t0: tS + 0.1, t1: swap + 0.2, r: confBox(fs_), color: COL.ALARM, pad: 4 },
            { t0: tS + 0.2, t1: swap + 0.2, r: gap, color: COL.ACCENT, pad: 4,
              label: 'Load above committed capacity', right: true },
          ],
        },
        {
          rect: SHOT, frames: [frame('energy_rollcov')], t0: swap, t1: Z('energy') + 1,
          crops: [{ t: 0, r: [40, Math.min(rc.heading[1] - 40, cap('energy_rollcov').size[1] - 850), 1360, 850] }],
          boxes: [
            { t0: swap + 0.4, t1: at('energy', 2, 0.5), r: ra, color: COL.BAND },
            { t0: at('energy', 2, 0.5), t1: Z('energy') + 1, r: [ra[0], rc.y90 - 7, ra[2], 14], color: COL.ACCENT, pad: 2 },
          ],
        },
      ],
      side: {
        rect: SIDE,
        ctx: { label: 'Energy console, target hour', values: names.map((n) => info(n).target),
          after: { t: swap, label: 'Energy console', value: '2019 to 2020' } },
        notes: [
          { t: st('energy', 0) + 0.8, text: 'Residual load, 3 hours ahead', color: COL.BAND, mark: 'square' },
          { t: tC + 0.05, text: 'Confirmed: shortfall risk', color: COL.ALARM, mark: 'diamond' },
          { t: tS + 0.2, text: 'Load above committed capacity', color: COL.ACCENT, mark: 'square' },
          { t: at('energy', 2, 0.5),
            text: ecov.adaptive != null
              ? `Drift-adaptive band: ${pct(ecov.adaptive)} over ${(em.by_month || []).length} months, stated 90%`
              : 'Stated 90%, across many hours',
            color: COL.ACCENT, mark: 'square' },
        ],
      },
    });
  }

  // 7 -- the noise stress test page
  {
    const top = info('noise_top');
    const m8 = info('noise_m8_matched');
    const s8 = info('noise_m8_stale');
    const ne = info('noise_energy');
    const cm = crop(WIDE, 20, m8.heading[1] - 40, 1400);       // from the 'Marine: noisier sensors' heading
    const cEn = crop(WIDE, 20, ne.readouts[0][1] - 17, 1400);  // the readouts and the coverage and width charts
    const fa = area(ne);
    const vr = ne.plot.vrects.find((v) => v.yref === 'y') || ne.plot.vrects[0];
    const leave = st('noise', 1) - 0.2;
    add('noise', {
      panes: [
        { rect: SHOT, frames: [frame('noise_top')], t0: A('noise') - 1, t1: leave, crops: [{ t: 0, r: [0, 0, 1440, 900] }],
          boxes: [{ t0: at('noise', 0, 0.3), t1: leave, r: top.tabs || top.statsAll, color: COL.INK2, pad: 6 }] },
        {
          rect: WIDE, frames: [frame('noise_m8_matched')], t0: leave, t1: st('noise', 2) + 0.15, crops: [{ t: 0, r: cm }],
          boxes: [
            { t0: leave + 0.4, t1: st('noise', 2) + 0.2, r: m8.level, color: COL.ACCENT, label: '8 × normal sensor noise',
              right: true, pad: 2 },
            { t0: at('noise', 1, 0.05), t1: st('noise', 2) + 0.2, r: m8.scen, color: COL.ACCENT, pad: 2 },
            { t0: at('noise', 1, 0.4), t1: st('noise', 2) + 0.2, r: ro(m8.readouts[0]), color: COL.BAND, pad: 3 },
            { t0: at('noise', 1, 0.78), t1: st('noise', 2) + 0.2, r: ro(m8.readouts[4]), color: COL.WATCH, pad: 3 },
          ],
        },
        {
          rect: WIDE, frames: [frame('noise_m8_stale')], t0: st('noise', 2) - 0.1, t1: st('noise', 3) - 0.1, crops: [{ t: 0, r: cm }],
          boxes: [
            { t0: st('noise', 2) - 0.1, t1: st('noise', 3), r: s8.scen, color: COL.ACCENT, pad: 2 },
            { t0: st('noise', 2) + 0.7, t1: st('noise', 3), r: ro(s8.readouts[0]), color: COL.ACCENT, pad: 3 },
          ],
        },
        {
          rect: WIDE, frames: [frame('noise_energy')], t0: st('noise', 3) - 0.1, t1: Z('noise') + 1, crops: [{ t: 0, r: cEn }],
          boxes: [
            { t0: st('noise', 3) + 0.3, t1: Z('noise') + 1, r: [vr.x0, fa[1], vr.x1 - vr.x0, fa[3]], color: COL.ACCENT,
              label: 'Six weeks of frozen, noisy feeds', pad: 2 },
            { t0: at('noise', 3, 0.45), t1: Z('noise') + 1, r: ro(ne.readouts[4]), color: COL.BAND, pad: 3 },
            { t0: at('noise', 3, 0.7), t1: Z('noise') + 1, r: ro(ne.readouts[3]), color: COL.BAND, pad: 3 },
          ],
        },
      ],
      side: {
        rect: SIDE, t0: A('noise') - 1, t1: leave, ctx: { label: 'Noise stress test', value: 'Both use cases' },
        notes: [
          { t: at('noise', 0, 0.4), text: 'Sensor noise up to 8 × normal', color: COL.INK2, mark: 'square' },
          { t: at('noise', 0, 0.62), text: 'One transmitter off by 1%', color: COL.INK2, mark: 'square' },
          { t: at('noise', 0, 0.85), text: 'Grid feeds frozen for six weeks', color: COL.INK2, mark: 'square' },
        ],
      },
    });
  }

  // 8 -- the advisory text, its computed confidence statement and its sources
  {
    const P = [300, 150, 700, 780];
    const pi = info('advisory_sources').panelInfo;
    const w = pi.size[0];
    const c0 = crop(P, 0, 0, w);
    const c1 = crop(P, 0, pi.sources[1] - 30, w);
    const c2 = crop(P, 0, Math.max(0, pi.size[1] - c0[3]), w);
    add('llm', {
      panes: [{
        rect: P, frames: [frame('advisory_sources')], t0: A('llm') - 1, t1: Z('llm') + 1,
        crops: [{ t: 0, r: c0 }, { t: st('llm', 2) + 0.1, r: c0 }, { t: st('llm', 2) + 1.0, r: c1 },
          { t: at('llm', 2, 0.5), r: c1 }, { t: at('llm', 2, 0.72), r: c2 }],
        boxes: [
          { t0: st('llm', 0) + 0.6, t1: st('llm', 1), r: pi.headline, color: COL.INK2, pad: 4 },
          { t0: st('llm', 1) + 0.1, t1: st('llm', 2) + 0.3, r: pi.confidence, color: COL.BAND, pad: 4 },
          { t0: st('llm', 2) + 1.05, t1: at('llm', 2, 0.55), r: [pi.sources[0], pi.sources[1], pi.sources[2], 44], color: COL.ACCENT, pad: 3 },
          { t0: at('llm', 2, 0.75), t1: Z('llm') + 1, r: pi.generator, color: COL.ACCENT, pad: 3 },
        ],
      }],
      side: {
        rect: [1110, 168, 700], ctx: { label: 'Marine advisory', value: 'Hour 432 alert' },
        notes: [
          { t: st('llm', 0) + 0.6, text: 'Text: an optional language model, when one is set up', color: COL.INK2, mark: 'square' },
          { t: st('llm', 1) + 0.1, text: 'Confidence statement computed by the app', color: COL.BAND, mark: 'square' },
          { t: st('llm', 2) + 1.05, text: 'Cited knowledge-base sources', color: COL.ACCENT, mark: 'square' },
          { t: at('llm', 2, 0.75), text: 'Shown here: the offline composer. Advisory only', color: COL.ACCENT, mark: 'square' },
        ],
      },
    });
  }

  // 9 -- closing card
  add('close', {
    card: {
      title: 'From prediction to an<br>informed decision', titleAt: A('close') + 0.1,
      items: [
        { text: 'Calibrated uncertainty', t: st('close', 0) + 0.3, color: COL.BAND },
        { text: 'Inspectable evidence', t: st('close', 0) + 0.9, color: COL.INK2 },
        { text: 'The operator decides', t: st('close', 0) + 1.5, color: COL.INK2 },
      ],
      itemsTop: 488,
      lines: [{
        text: 'Research demo on public datasets and a synthetic knowledge base. Not a Wärtsilä product; no Wärtsilä data.',
        top: 572, t: st('close', 1),
      }],
      motif: { ...motif, opacity: 0.7 },
    },
  });

  scenes.forEach((s, i) => { s.index = i; s.count = scenes.length; s.panes = s.panes || []; });
  const sents = timeline.scenes.flatMap((s) => s.sentences);
  const captions = sents.map((s, i) => ({
    text: s.text, start: s.start,
    until: i + 1 < sents.length ? Math.min(sents[i + 1].start - 0.06, s.end + 0.9) : timeline.duration,
  }));
  return { fps: timeline.fps, duration: timeline.duration, scenes, captions };
}

// The overview chart's kMc band, markers and threshold, scaled to a strip
// across the lower part of a title card.
function motifFrom(ov) {
  const b = ov.plot.band.find((k) => k.yaxis === 'y') || ov.plot.band[0];
  const [ax, , aw] = ov.plot.areas.y;
  const ys = b.pts.flatMap((p) => [p[2], p[3]]);
  const y0 = Math.min(...ys), y1 = Math.max(...ys);
  const X = (px) => 160 + ((px - ax) / aw) * 1600;
  const Y = (py) => 690 + ((py - y0) / (y1 - y0)) * 190;
  const thr = (ov.plot.hlines.find((h) => h.yaxis === 'y') || ov.plot.hlines[0]).py;
  return {
    band: b.pts.map((p) => [X(p[1]), Y(p[2]), Y(p[3])]),
    x0: 160, x1: 1760, thr: Y(thr),
    markers: ov.plot.markers.filter((m) => m.name === 'Watch' || m.name === 'Confirmed').map((m) => ({
      x: X(m.px), y: Y(m.py),
      fill: m.name === 'Watch' ? 'none' : COL.ALARM, stroke: m.name === 'Watch' ? COL.WATCH : COL.ALARM,
    })),
  };
}

module.exports = { build };
