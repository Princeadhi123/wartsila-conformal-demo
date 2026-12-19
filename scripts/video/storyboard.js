// What each scene of the demo video shows and when: panes of app captures,
// the boxes drawn over them, the notes beside them. Times come from the
// narration timeline, boxes from the capture metadata (capture.js).
const path = require('path');

const COL = {
  INK: '#E7EDF3', INK2: '#93A4B5', INK3: '#6B7D8F', BAND: '#4C9BE8',
  WATCH: '#F2A93B', ALARM: '#EF5350', ACCENT: '#FF7A1A',
};
const SHOT = [80, 150, 1248, 780];   // pane beside the notes column (1440 x 900 at 0.867)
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
    return { src: 'file://' + path.join(capDir, m.file), w: m.size[0], h: m.size[1] };
  };
  const info = (name) => cap(name).info;
  const crop = (rect, x, y, w) => [x, y, w, (w * rect[3]) / rect[2]];
  const union = (...rs) => {
    const x0 = Math.min(...rs.map((r) => r[0])), y0 = Math.min(...rs.map((r) => r[1]));
    const x1 = Math.max(...rs.map((r) => r[0] + r[2])), y1 = Math.max(...rs.map((r) => r[1] + r[3]));
    return [x0, y0, x1 - x0, y1 - y0];
  };
  const marker = (inf, name, x, s = 30) => {
    const m = inf.plot.markers.find((k) => k.name === name && k.x === x);
    if (!m) throw new Error(`no ${name} marker at ${x}`);
    return [m.px - s / 2, m.py - s / 2, s, s];
  };
  const band = (inf, x0, x1, yaxis = 'y') => {
    const b = inf.plot.band.find((k) => k.yaxis === yaxis);
    const pts = b.pts.filter((p) => p[0] >= x0 && p[0] <= x1);
    const xs = pts.map((p) => p[1]);
    const ys = pts.flatMap((p) => [p[2], p[3]]);
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)];
  };
  const feed = (inf, head) => {
    const f = inf.feeds.find((k) => k.head === head);
    if (!f) throw new Error(`no feed ${head}`);
    return f;
  };
  const area = (inf, id = 'y') => inf.plot.areas[id];
  const ro = (r) => [r[0] - 8, r[1], r[2] - 8, r[3]]; // a readout cell minus its 1rem right padding
  const modeOf = (name) => (info(name).mode || '').replace('Advisory mode', '').trim();
  const range = (a, b, f) => { const r = []; for (let i = a; i <= b; i++) r.push(f(i)); return r; };

  const scenes = [];
  const add = (id, spec) => scenes.push({ id, title: T[id].title, start: A(id), end: Z(id), ...spec });

  // 1 -- title card over the real kMc band from the overview chart
  const motif = motifFrom(info('overview'));
  add('intro', {
    card: {
      title: 'When should an operator<br>trust an AI alert?', titleAt: A('intro') + 0.1,
      lines: [
        { text: 'Uncertainty-aware decision agent', top: 488, t: st('intro', 1) - 0.3, strong: true },
        { text: 'Research demo, University of Turku', top: 546, t: st('intro', 1) + 0.2 },
      ],
      motif,
    },
  });

  // 2 -- overview page
  {
    const ov = info('overview');
    const r0 = [0, 0, 1440, 900];
    const r1 = [0, cap('overview').size[1] - 900, 1440, 900];
    add('method', {
      panes: [{
        rect: SHOT, frames: [frame('overview')], t0: A('method') - 1, t1: Z('method') + 1,
        crops: [{ t: 0, r: r0 }, { t: st('method', 2) + 0.3, r: r0 }, { t: st('method', 2) + 1.5, r: r1 }],
        boxes: [
          { t0: st('method', 0) + 0.4, t1: st('method', 1), r: area(ov), color: COL.BAND },
          { t0: st('method', 1) + 0.2, t1: st('method', 2) + 0.3, r: ov.stats[1], color: COL.BAND },
          { t0: st('method', 2) + 1.6, t1: Z('method') + 1, r: ov.steps[1], color: COL.ACCENT },
        ],
      }],
      side: {
        rect: SIDE, ctx: { label: 'Overview', value: 'Hours 300 to 470' },
        notes: [
          { t: st('method', 0) + 0.4, text: 'Health and load estimates', color: COL.BAND, mark: 'square' },
          { t: st('method', 1) + 0.2, text: 'Intervals with a stated coverage', color: COL.BAND, mark: 'square' },
          { t: st('method', 2) + 1.6, text: 'Alerts that cite procedures', color: COL.ACCENT, mark: 'square' },
        ],
      },
    });
  }

  // 3 -- marine replay up to the first watch on compressor decay
  {
    const names = range(318, 347, (h) => `marine_h${h}`);
    const last = info('marine_h347');
    const ua = feed(last, 'Uncertainty-aware agent');
    add('watch', {
      panes: [{
        rect: SHOT, frames: names.map(frame), flip: { t0: A('watch') + 0.2, t1: st('watch', 1) + 1.0 },
        ctxSource: true, t0: A('watch') - 1, t1: Z('watch') + 1, crops: [{ t: 0, r: [0, 0, 1440, 900] }],
        boxes: [
          { t0: st('watch', 1) + 1.0, t1: st('watch', 2) + 0.4, r: band(last, 290, 347), color: COL.BAND },
          { t0: at('watch', 2, 0.25), t1: Z('watch') + 1, r: marker(last, 'Watch', 347), color: COL.WATCH, pad: 4 },
          { t0: at('watch', 2, 0.45), t1: Z('watch') + 1, r: ua.rows[0], color: COL.WATCH, pad: 3 },
          { t0: at('watch', 2, 0.45), t1: Z('watch') + 1, r: ro(last.readouts[2]), color: COL.WATCH, pad: 3 },
        ],
      }],
      side: {
        rect: SIDE, ctx: { label: 'Marine console', values: names.map((n) => cap(n).label) },
        notes: [
          { t: st('watch', 1) + 1.0, text: '90% interval', color: COL.BAND, mark: 'square' },
          { t: at('watch', 2, 0.25), text: 'Watch: the interval reaches the threshold', color: COL.WATCH, mark: 'ring' },
          { t: at('watch', 2, 0.75), text: 'Gather evidence before acting', color: COL.INK2, mark: 'square' },
        ],
      },
    });
  }

  // 4 -- the confirmed alert at hour 432
  {
    const names = range(422, 435, (h) => `marine_h${h}`);
    const last = info('marine_h435');
    add('confirmed', {
      panes: [{
        rect: SHOT, frames: names.map(frame), flip: { t0: A('confirmed') + 0.2, t1: st('confirmed', 0) + 1.6 },
        ctxSource: true, t0: A('confirmed') - 1, t1: Z('confirmed') + 1, crops: [{ t: 0, r: [0, 0, 1440, 900] }],
        boxes: [
          { t0: st('confirmed', 0) + 1.7, t1: st('confirmed', 1) + 0.2,
            r: union(marker(last, 'Confirmed', 432), band(last, 430, 434)), color: COL.ALARM, pad: 5 },
          { t0: st('confirmed', 0) + 1.9, t1: st('confirmed', 1) + 0.2, r: ro(last.readouts[2]), color: COL.ALARM, pad: 3 },
          ...[361, 387, 407].map((x) => ({
            t0: st('confirmed', 1) + 0.3, t1: st('confirmed', 2), r: marker(last, 'Conventional alarm', x, 26),
            color: COL.INK2, pad: 3 })),
          { t0: at('confirmed', 2, 0.2), t1: Z('confirmed') + 1, r: last.panel, color: COL.ACCENT, pad: 2 },
        ],
      }],
      side: {
        rect: SIDE, ctx: { label: 'Marine console', values: names.map((n) => cap(n).label) },
        notes: [
          { t: st('confirmed', 0) + 1.7, text: 'Confirmed: the whole interval is past the threshold', color: COL.ALARM, mark: 'diamond' },
          { t: st('confirmed', 1) + 0.3, text: 'Conventional alarm: the point estimate alone', color: COL.INK2, mark: 'tri' },
          { t: at('confirmed', 2, 0.2), text: 'Both feeds stay in view', color: COL.ACCENT, mark: 'square' },
        ],
      },
    });
  }

  // 5 -- the same alert under normal and high alert pressure
  {
    const L = [150, 214, 760, 700];
    const R = [1010, 214, 760, 700];
    const p0 = info('advisory_x0').panelInfo;
    const p5 = info('advisory_x5').panelInfo;
    const top0 = crop(L, 0, p0.heading[1] + 4, 439);
    const top5 = crop(R, 0, p5.heading[1] + 4, 439);
    // Standard: the long action list runs past the pane; Focus: the short list fits
    const end0 = crop(L, 0, p0.actions[1] - 8, 439);
    const end5 = crop(R, 0, p5.size[1] - top5[3] + 10, 439); // the panel's end, from the last 'Why' line
    const s1 = st('overload', 1), s2 = st('overload', 2);
    add('overload', {
      panes: [
        {
          rect: L, frames: [frame('advisory_x0')], t0: A('overload') - 1, t1: Z('overload') + 1,
          label: `<b>${modeOf('advisory_x0')}</b>no other alerts`,
          crops: [{ t: 0, r: top0 }, { t: st('overload', 0) + 0.5, r: top0 }, { t: st('overload', 0) + 2.4, r: end0 },
            { t: s2 - 0.3, r: end0 }, { t: s2 + 0.7, r: top0 }],
          boxes: [{ t0: s2 + 0.8, t1: Z('overload') + 1, r: p0.confidence, color: COL.BAND, pad: 4 }],
        },
        {
          rect: R, frames: [frame('advisory_x5')], t0: A('overload') - 1, t1: Z('overload') + 1,
          label: `<b>${modeOf('advisory_x5')}</b>five more alerts from other assets`,
          crops: [{ t: 0, r: top5 }, { t: s1 + 0.2, r: top5 }, { t: s1 + 1.4, r: end5 },
            { t: s2 - 0.3, r: end5 }, { t: s2 + 0.7, r: top5 }],
          boxes: [
            { t0: s1 + 1.5, t1: s2 - 0.2, r: union(p5.actions, p5.actionList), color: COL.ACCENT, pad: 4 },
            { t0: s2 + 0.8, t1: Z('overload') + 1, r: p5.confidence, color: COL.BAND, pad: 4 },
          ],
        },
      ],
    });
  }

  // 6 -- energy console, then the rolling coverage chart
  {
    const d = meta._energyDefault;
    const names = range(d - 8, d + 16, (s) => `energy_s${s}`);
    const last = info(names[names.length - 1]);
    const rc = info('energy_rollcov');
    const swap = at('energy', 1, 0.47);
    const ra = area(rc);
    add('energy', {
      panes: [
        {
          rect: SHOT, frames: names.map(frame), flip: { t0: A('energy') + 0.2, t1: st('energy', 0) + 3.8 },
          ctxSource: true, t0: A('energy') - 1, t1: swap,
          // pan down to the reserve chart below the forecast
          crops: [{ t: 0, r: [0, 0, 1440, 900] }, { t: st('energy', 1) - 0.1, r: [0, 0, 1440, 900] },
            { t: st('energy', 1) + 0.9, r: [0, cap(names[0]).size[1] - 900, 1440, 900] }],
          boxes: [
            { t0: st('energy', 0) + 1.2, t1: st('energy', 1) + 0.1, r: area(last), color: COL.BAND },
            { t0: st('energy', 1) + 1.0, t1: swap + 0.3, r: last.reserve, color: COL.ACCENT, pad: 2 },
          ],
        },
        {
          rect: SHOT, frames: [frame('energy_rollcov')], t0: swap, t1: Z('energy') + 1,
          crops: [{ t: 0, r: [0, 0, 1440, 900] }],
          boxes: [
            { t0: swap + 0.4, t1: st('energy', 2) + 0.2, r: ra, color: COL.BAND },
            { t0: st('energy', 2) + 0.3, t1: Z('energy') + 1, r: [ra[0], rc.y90 - 7, ra[2], 14], color: COL.ACCENT, pad: 2 },
          ],
        },
      ],
      side: {
        rect: SIDE,
        ctx: { label: 'Energy console', values: names.map((n) => info(n).target), after: { t: swap, value: '2019 to 2020' } },
        notes: [
          { t: st('energy', 0) + 1.2, text: 'Residual load, 3 hours ahead', color: COL.BAND, mark: 'square' },
          { t: st('energy', 1) + 1.0, text: 'Reserve from the 95% upper bound', color: COL.ACCENT, mark: 'square' },
          { t: swap + 0.4, text: 'Rolling 30-day coverage', color: COL.BAND, mark: 'square' },
          { t: st('energy', 2) + 0.3, text: 'Stated 90%, across cases', color: COL.ACCENT, mark: 'square' },
        ],
      },
    });
  }

  // 7 -- the noise stress test page
  {
    const m8 = info('noise_m8_matched');
    const s8 = info('noise_m8_stale');
    const ne = info('noise_energy');
    const cm = crop(WIDE, 20, m8.level[1] - 146, 1400);      // from the 'Marine: noisier sensors' heading
    const cEn = crop(WIDE, 20, ne.readouts[0][1] - 17, 1400); // below the lede, down to the width chart
    const fa = area(ne);
    const vr = ne.plot.vrects.find((v) => v.yref === 'y') || ne.plot.vrects[0];
    const leave = st('noise', 2) - 0.2;
    add('noise', {
      panes: [
        { rect: SHOT, frames: [frame('noise_top')], t0: A('noise') - 1, t1: leave, crops: [{ t: 0, r: [0, 0, 1440, 900] }],
          boxes: [{ t0: st('noise', 1) + 0.2, t1: leave, r: info('noise_top').statsAll, color: COL.INK2, pad: 6 }] },
        {
          rect: WIDE, frames: [frame('noise_m8_matched')], t0: leave, t1: st('noise', 3) + 0.15, crops: [{ t: 0, r: cm }],
          boxes: [
            { t0: leave + 0.4, t1: st('noise', 3) + 0.2, r: m8.level, color: COL.ACCENT, label: '8 × normal sensor noise',
              right: true, pad: 2 },
            { t0: at('noise', 2, 0.15), t1: st('noise', 3) + 0.2, r: m8.scen, color: COL.ACCENT, pad: 2 },
            { t0: at('noise', 2, 0.45), t1: st('noise', 3) + 0.2, r: ro(m8.readouts[0]), color: COL.BAND, pad: 3 },
          ],
        },
        {
          rect: WIDE, frames: [frame('noise_m8_stale')], t0: st('noise', 3) - 0.1, t1: st('noise', 4) - 0.1, crops: [{ t: 0, r: cm }],
          boxes: [
            { t0: st('noise', 3) - 0.1, t1: st('noise', 4), r: s8.scen, color: COL.ACCENT, pad: 2 },
            { t0: st('noise', 3) + 0.5, t1: st('noise', 4), r: ro(s8.readouts[0]), color: COL.ACCENT, pad: 3 },
          ],
        },
        {
          rect: WIDE, frames: [frame('noise_energy')], t0: st('noise', 4) - 0.1, t1: Z('noise') + 1, crops: [{ t: 0, r: cEn }],
          boxes: [
            { t0: st('noise', 4) + 0.4, t1: Z('noise') + 1, r: [vr.x0, fa[1], vr.x1 - vr.x0, fa[3]], color: COL.ACCENT,
              label: 'Six weeks of frozen, noisy feeds', pad: 2 },
            { t0: at('noise', 4, 0.4), t1: Z('noise') + 1, r: ro(ne.readouts[4]), color: COL.BAND, pad: 3 },
            { t0: at('noise', 4, 0.7), t1: Z('noise') + 1, r: ro(ne.readouts[3]), color: COL.BAND, pad: 3 },
          ],
        },
      ],
      side: {
        rect: SIDE, t0: A('noise') - 1, t1: leave, ctx: { label: 'Noise stress test', value: 'Both use cases' },
        notes: [
          { t: at('noise', 1, 0.3), text: 'Sensor noise up to 8 × normal', color: COL.INK2, mark: 'square' },
          { t: at('noise', 1, 0.55), text: 'One transmitter off by 1%', color: COL.INK2, mark: 'square' },
          { t: at('noise', 1, 0.8), text: 'Grid feeds frozen for six weeks', color: COL.INK2, mark: 'square' },
        ],
      },
    });
  }

  // 8 -- the advisory text, its computed confidence line and its sources
  {
    const P = [300, 150, 700, 780];
    const pi = info('advisory_sources').panelInfo;
    const h = cap('advisory_sources').size[1];
    const c0 = crop(P, 0, pi.heading[1] + 4, 439);
    const c1 = crop(P, 0, pi.sources[1] - 24, 439);
    const c2 = crop(P, 0, h - c0[3], 439);
    add('llm', {
      panes: [{
        rect: P, frames: [frame('advisory_sources')], t0: A('llm') - 1, t1: Z('llm') + 1,
        crops: [{ t: 0, r: c0 }, { t: st('llm', 2) + 0.1, r: c0 }, { t: st('llm', 2) + 1.3, r: c1 },
          { t: at('llm', 2, 0.62), r: c1 }, { t: at('llm', 2, 0.82), r: c2 }],
        boxes: [
          { t0: st('llm', 0) + 0.8, t1: st('llm', 1), r: union(pi.why, pi.whyList), color: COL.INK2, pad: 4 },
          { t0: st('llm', 1) + 0.1, t1: st('llm', 2) + 0.4, r: pi.confidence, color: COL.BAND, pad: 4 },
          { t0: st('llm', 2) + 1.4, t1: at('llm', 2, 0.66), r: [pi.sources[0], pi.sources[1], pi.sources[2], 44], color: COL.ACCENT, pad: 3 },
          { t0: at('llm', 2, 0.86), t1: Z('llm') + 1, r: pi.generator, color: COL.ACCENT, pad: 3 },
        ],
      }],
      side: {
        rect: [1110, 168, 700], ctx: { label: 'Marine advisory', value: 'Hour 432 alert' },
        notes: [
          { t: st('llm', 0) + 0.8, text: 'Text: optional GPT-OSS on CSC Aitta', color: COL.INK2, mark: 'square' },
          { t: st('llm', 1) + 0.1, text: 'Confidence line computed by the app', color: COL.BAND, mark: 'square' },
          { t: st('llm', 2) + 1.4, text: 'Cited knowledge-base sources', color: COL.ACCENT, mark: 'square' },
          { t: at('llm', 2, 0.86), text: 'Shown here: the offline composer', color: COL.ACCENT, mark: 'square' },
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
        { text: 'Operator control', t: st('close', 0) + 1.5, color: COL.INK2 },
      ],
      itemsTop: 488,
      lines: [{
        text: 'Research demo on public datasets and a synthetic knowledge base. No Wärtsilä data.',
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
