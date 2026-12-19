# Meeting script — Wärtsilä Corporate Corner 1-on-1 (30 min)

Start the demo before the meeting: double-click `run_demo.bat`, open http://localhost:8501,
and click through every page once so everything is cached. Works fully offline.

All numbers below come from `artifacts/*_metrics.json` (seeded, reproducible with
`python scripts/run_pipeline.py`). If you re-run the pipeline, re-check them on the
"Validation" page before quoting.

## Timing (from the organiser's guidelines)

| Slot | Minutes | What |
|---|---|---|
| Introductions | 2–5 | Who you are, TRILA / University of Turku, one line on your PhD |
| Presentation | ≤ 10 | 3 min framing + 5 min live demo + 2 min pilot ask |
| Discussion | 10–15 | Their needs — ask the open questions, listen |
| Next steps | 2–5 | Follow-up action, contact person, date |

## Presentation (10 min)

### 1. Framing — Overview page (2–3 min)

- "Operators cannot safely act on an AI that never says how sure it is. My research is about
  models that know — and state — their own uncertainty. I built a small end-to-end demo on
  public data to show what that looks like for marine and energy operations."
- Say this up front: **independent university research on public data, not a Wärtsilä
  product** — it is a mock-up of the idea. The marine data is a public gas-turbine frigate
  simulator. The caption under the chart gives the bridge to 4-stroke engines: compressor
  fouling stands in for turbocharger-compressor and charge-air-cooler fouling, turbine decay
  for turbocharger-turbine or nozzle wear.
- Point at the four numbers, with their uncertainty:
  - False confirmations on healthy held-out points: **5.0 % → 0.26 %**, about **19× fewer**.
    Say plainly that 0.26 % is 3 events out of 1,133, so the honest range is **about 6× to 60×**.
  - The 90 % interval delivers **88.7 %** on held-out test points (95 % CI 87.4–90.0 %) — in
    line with the target.
  - Energy: an ordinary quantile model *claims* 90 % and delivers **77 %**; calibrated once it
    delivers **86.5 %**; drift-adaptive calibration delivers **90.0 %**.
  - On the replay voyage the Watch tier flagged the compressor **1 h** after it truly crossed
    its limit.

### 2. Live demo — Marine console (3 min)

Open `http://localhost:8501/marine_console?hour=340` (or press **Restart**, which lands on
hour 340), set **Replay speed** to **4 h/s**, press **Play**. The "What to notice" line above
the chart says what matters at each moment.

1. "The band is the 90 % interval: in about 9 of 10 hours the true health value is inside it.
   Watch it widen when the ship slows down — health is harder to observe at low load." The
   first small chart is ship speed, so the link is visible.
2. Around hour 347–361: the agent raises **Watch** while the conventional alarm fires. Switch
   on **Ground truth**: the conventional alarms at hours 361 and 387 were **false** (hollow
   triangles); the compressor only truly crossed the threshold at hour 404.
3. Hour 432: **Confirmed** — the whole interval is below the threshold. Auto mode is now
   **Focus**, because conventional alarms count toward operator load. Read the advisory: the
   tier line with its expected response, the confidence sentence ("in about 9 of 10 comparable
   cases…", and the honest note that at 6 kn it has held about 82 of 100 times), and the cited
   steps. At this low speed it says to verify at higher load first.
4. Open **Settings** and set the advisory mode to **Deep dive** to show the reasons and the
   similar past case. "Same evidence, more or less text depending on how busy the operator is."
5. **Wash** (jumps to hour 590): after the wash at hour 560 the estimate recovers and alerts
   clear.

Be straight about the trade-off if asked: the confirmed alert came 28 h after the true
crossing versus 3 h for the conventional alarm — but the Watch tier flagged it 1 h after,
and no confirmed alert was false. The advisory is advisory only: the ship's own alarm system
stays in charge.

### 3. Energy console (1–2 min)

Open `http://localhost:8501/energy_console` and press **Play** (4 h/s by default).

- "Same idea on Finnish residual load (demand minus wind), 3 hours ahead: forecast, calibrated
  band, committed capacity, and a reserve recommendation in fast-start units."
- After about two seconds the agent raises a **Confirmed shortfall risk** for 10 May 2019
  01:00; at 05:00 load really does exceed committed capacity, by about 780 MW.
- Be honest about how good that alert is: in Watch hours load ran short **13.7 %** of the time
  against **4.7 %** otherwise (2.6× the usual chance), but Watch catches only about one in six
  shortfall hours. It is a heads-up, not a guarantee.
- On the Validation page, energy tab: the uncalibrated band sinks well below 90 % in places;
  the drift-adaptive band averages **90.0 %**. Say plainly that the long-run 90 % is close to
  guaranteed by how the method updates itself, so the real evidence is week by week: **9 of 90
  weeks** below 85 % (worst week 75.6 %) against **33 of 90** for the band calibrated once. Its
  misses are now balanced: 5.0 % below and 5.0 % above.
- Do **not** claim reserve savings. Measured result: the dynamic reserve cuts the
  99th-percentile shortfall (**143 vs 201 MW**) but holds *more* reserve on average (**389 vs
  286 MW**) than a fixed reserve tuned in hindsight. Say: "with public data only, the intervals
  are honest but not yet sharp — sharper inputs are what a pilot would add."

### 4. Noise stress test (1 min, or keep it for "real data is messier")

- "Public datasets are clean; field data is not. This page injects the mess on purpose."
- **Noisier sensors** tab: set **Sensor noise** to **8×** and **Calibration** to
  **Not recalibrated**: coverage of the stated 90 % falls to **32 %** and the agent's own false
  alarms climb to **15.2 %**. "An uncertainty layer nobody re-checks becomes overconfident too."
- Switch to **Retrained + recalibrated**: coverage back to **90.3 %** — expected by
  construction once the calibration data are as noisy as the live data — with the interval
  **4.2×** wider and agent false alarms **0.6 %** against **21.0 %** for the conventional alarm.
- Be straight about the cost: at 8× Confirmed catches only **22 %** of degraded compressor
  points and **2.5 %** of turbine points; Watch-or-confirmed still catches about **99 %**.
  Noise costs speed of confirmation, not honesty.
- **A drifting sensor** tab: a **+1 %** offset on T2 drives compressor false alarms to
  **12.6 %**. The interval cannot see a sensor that is confidently wrong — that is why the
  advisories cite sensor validation first. In service, ship health labels need a dry-dock or
  expert inspection, so a pilot would watch label-free signals (disagreement between redundant
  sensors) plus occasional checks such as post-wash recovery.
- **Frozen grid feeds** tab: six weeks of frozen and noisy feeds from 7 October 2019. The band
  calibrated once falls to **68 %** coverage; the drift-adaptive band holds **89 %** by
  widening (681 → 1,479 MW), and 61 % of those hours raise the uncertain-forecast flag, against
  1 % with clean feeds. A simple check for values that stop changing would probably catch the
  freeze within hours.

### 5. The ask — Pilot page (2 min)

- Calibrated triage that feeds existing expert services, not a competing detector.
- Months 1–6 scoping → months 7–24 prototype on historical data (CSC/LUMI), replayed against
  alarm logs → Year 3 shadow-mode trial beside the existing alarms plus a simulator study
  (for example Aboa Mare's engine-room simulator in Turku). Not a production trial.
- Success is measured: false raises per 1,000 healthy hours, detection lead time against
  maintenance-confirmed events, coverage per operating regime, and trust and workload in a
  simulator study with about 16–24 engineers.
- What we would need: telemetry plus alarm and event logs and maintenance work orders (these
  are the labels). Funding route: a Business Finland co-research or co-innovation project.
- Then stop talking and go to the open questions.

## Discussion — questions to ask them

1. Which subsystem suffers most from alert fatigue or low trust in predictions today?
2. What false-alarm rate would make an operator actually act on an AI alert?
3. Where do remote-operations / expertise-centre engineers lose the most time per incident?
4. Is historical telemetry with maintenance outcomes available for a non-production pilot?
5. Who would be the right technical contact, and does this fit an existing Veturi work package?

## Likely questions and honest answers

- **"Is this real data?"** Marine: public simulator of a frigate gas-turbine plant (UCI,
  Coraddu et al. 2014) with sensor noise I added at typical instrument accuracy. Energy: real
  Finnish load and wind 2015–2020 (Open Power System Data). Manuals and logs: synthetic.
- **"Our sensor data is much messier than this."** Agreed — see the Noise stress test page:
  with recalibration the stated coverage holds up to 8× instrument noise and the agent never
  confirms a false alarm on the replay voyage; without it, coverage collapses. Sensor offsets
  need redundancy checks on top, and in service marine health labels are rare, so monitoring
  would rely on label-free signals.
- **"Isn't Confirmed just a conventional alarm with a lower threshold?"** Partly, yes — the
  Validation page shows it: moved to the same false-alarm rate, a conventional alarm detects
  about as much (compressor 85.1 % vs 85.1 %). What the interval adds is a principled way to
  set that margin from a stated confidence, a margin that adapts to the operating state (wider
  at low speed), and the Watch tier. At a realistic 5 % share of degraded points, 94 % of
  Confirmed alerts are real against 50 % for the conventional alarm.
- **"Our engines are not gas turbines."** Correct — the method is model-agnostic: it wraps any
  predictor and needs only a held-out calibration set from the same asset family. The
  simulator's compressor and turbine decay stand in for turbocharger and air-path degradation.
- **"What does the 90 % guarantee mean exactly?"** On average over cases like the calibration
  data, about 9 in 10 intervals contain the true value. It is an average, not a per-case
  promise, and it assumes the test data behave like the calibration data. Some groups do worse:
  compressor intervals at 6 kn held about 82 % of the time. That is why the advisory says so at
  low speed and why the energy track adapts as conditions drift.
- **"Why did the marine interval deliver 88.7 %, not 90 %?"** Finite-sample variation with
  ~1 700 calibration and ~2 300 test points; the constant-width variant gives 90.1 % overall
  but drops to ~80 % at 3 kn, where the adaptive one holds 94 %.
- **"Is there an LLM?"** The demo runs offline with a deterministic extractive composer so
  nothing is hallucinated. An LLM endpoint can be plugged in; it is only asked when the replay
  is paused and "Ask LLM" is pressed. Its text is checked: links and images are stripped,
  any number not in the computed data is rejected, and the headline and confidence sentence
  are always computed, never generated. Every advisory says where its text came from.
- **"What is new here?"** Conformal prediction, RAG and ACI are published methods. The research
  contribution would be combining them into an operator-facing agent and validating the effect
  on decisions with real operational data.

## Confidentiality reminder (from the organiser's IPR note)

This is a non-confidential meeting. The demo uses only published methods and public data, so it
is safe to show. Do not describe unpublished details of your own research (e.g. your
metacognitive-architecture work) beyond a general introduction; propose an NDA for a deeper
follow-up.

## Next steps to propose

- Send the one-page summary and a link/recording of the demo within a week.
- A 45-minute technical follow-up under NDA with the person who owns the candidate dataset.
- Agree who is the contact on each side and a date.
