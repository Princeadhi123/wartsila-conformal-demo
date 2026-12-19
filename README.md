# Uncertainty-Aware Decision Agent — demo

An operator assistant that says how sure it is. This research demo puts a
calibrated uncertainty interval around every machine-learning estimate,
raises alerts only as strongly as the evidence allows, and explains each
alert with steps drawn from a small knowledge base.

It is an independent university research demo on public data. It is not a
Wärtsilä product or service, and it uses no Wärtsilä data.

- **Marine propulsion health:** compressor and turbine health on a
  simulated frigate replay voyage (1 = as new).
- **Finnish residual load:** demand minus wind, forecast 3 hours ahead and
  used to size fast reserve.
- **Noise stress test:** synthetic sensor noise, a drifting sensor and
  frozen grid feeds, injected into both use cases to show what still holds
  when the data gets messy.

The app has six pages: Overview, Marine console, Energy console,
Validation, Noise stress test and Pilot. A **Glossary** button at the top
right of every page explains the terms. Replay settings (advisory mode,
concurrent alerts, fuel price, replay window) sit in each console's
**Settings** menu.

## Demo

![Animated preview of the uncertainty-aware demo](deliverables/demo_preview.gif)

- [Watch the full narrated demo (MP4, 2 min 21 s)](deliverables/project_demo_tighter_transitions.mp4)
- [Live app](https://wartsila-conformal-demo.streamlit.app/)

The video, GIF and poster are rendered from the running app by
`scripts/video/build.sh`; the narration script is in
[deliverables/project_demo_polished_script.md](deliverables/project_demo_polished_script.md).
The meeting walkthrough is [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

## How to read it

- **The band** is a 90% interval: in about 9 of 10 cases the true value
  lies inside it. That is an average over many cases, not a promise for
  each one (see the limits below).
- **Watch:** the band reaches the limit, so degradation is possible but not
  proven. Expected response: keep an eye on it and compare readings; no
  intervention yet.
- **Confirmed:** the whole band is past the limit. Expected response: plan
  an inspection or wash at the next convenient stop (marine), or consider
  committing extra fast-start capacity (energy).
- **Conventional alarm:** fires when the point estimate alone crosses the
  limit, for comparison.
- The agent is **advisory only**. The ship's or control room's own alarm
  system stays in charge. For alarm engineers: Watch plays the role of a
  silent caution and Confirmed of a low-priority maintenance warning; the
  agent never raises an alarm by itself.

## Results

All figures are recomputed from `artifacts/` when the app loads, and the
Validation page shows how each is measured.

| What | Result |
|---|---|
| False confirmations on healthy held-out marine points (compressor) | **0.26%** (3 of 1,133; 95% CI 0.09–0.78%) against 5.0% for the conventional alarm: about **19× fewer**, with a wide range of about 6× to 60× because there are only 3 events |
| Marine 90% interval, held-out test points | **88.7%** (95% CI 87.4–90.0%), in line with the 90% target |
| Energy 90% band, 21 months of 2019–2020 | uncalibrated **77%** → calibrated once on 2018 **86.5%** → drift-adaptive **90.0%** |
| Energy band, week by week | drift-adaptive: 9 of 90 weeks below 85% (worst 75.6%); calibrated once: 33 of 90 (worst 63.7%) |
| Energy misses below / above the band | drift-adaptive 5.0% / 5.0%; calibrated once 11.2% / 2.3% |
| Marine voyage, compressor | Watch 1 h after the true crossing, Confirmed after 28 h; no Confirmed alert while healthy, 2 false conventional alarms |
| Energy shortfall-risk Watch | load ran short in 13.7% of flagged hours against 4.7% otherwise (2.6×); it flags about 1 in 6 shortfall hours |

**What the interval adds, honestly stated.** Moved to the same false-alarm
rate, a conventional alarm detects about as much as Confirmed (compressor
85.1% vs 85.1%; turbine 77.2% vs 75.4%), so Confirmed is in effect a
well-placed threshold. The contribution is a principled way to set that
margin from a stated confidence, a margin that adapts to the operating
state (wider at low ship speed), and the Watch tier. At a realistic 5%
share of degraded points, 94% of Confirmed alerts are real against 50% for
the conventional alarm.

**Reserve sizing.** The dynamic reserve (top of the band minus the median)
cuts the 99th-percentile shortfall to 143 MW against 201 MW for a fixed
reserve tuned in hindsight, but holds more reserve on average (389 vs
286 MW). With public data the intervals are honest but not yet sharp.

## Methods in brief

- **Marine:** an ensemble estimates compressor (kMc) and turbine (kMt)
  health from 12 sensors. A speed-adaptive split-conformal interval
  (ensemble mean ± q·σ̂, calibrated on held-out rows) widens where health is
  harder to observe. Alerts need 3 hours in a row to raise.
- **Energy:** LightGBM quantile models (deterministic) forecast residual
  load 3 hours ahead. The drift-adaptive band runs two one-sided adaptive
  conformal processes, one per side, and each outcome enters only once it
  would have been published (5 hours after the decision). Its long-run 90%
  is close to guaranteed by the update rule (within about ±1.2 points), so
  the weekly figures above are the real evidence. Committed capacity is the
  median forecast plus a fixed 279 MW reserve. The shortfall-risk alert is
  a small model of the chance that load exceeds committed capacity, fitted
  on 2018 only: Watch at about 2× the usual chance, Confirmed at 3×.
- **Advisories:** a deterministic composer retrieves steps from the
  knowledge base in `kb/` and cites them. Confidence sentences are always
  computed, never generated.

## Limits

- **The 90% is marginal.** It holds on average over cases like the
  calibration data and assumes the test data behave like them. Some groups
  do worse: compressor intervals at 6 kn held 81.9% of the time, and energy
  coverage varies by hour of day and wind conditions. Advisories at low
  ship speed say so.
- **The marine test measures interpolation.** Test rows come from a random
  split of a steady-state simulator grid, so most health states also appear
  at other speeds in training. The replay voyage's 53 health states are
  held out at every speed.
- **One seed, one voyage.** The 720-hour voyage is built by stepping
  through the simulator's operating points. Zero false raises in 564 healthy
  hours only says the rate is probably below 5.3 per 1,000 hours.
- **Energy data are dated.** Open Power System Data ends in 2020; Finnish
  wind capacity and market time units have changed since. Inputs for the
  shortfall alert were chosen after looking at both 2018 and the test
  period, so its test figures are indicative.
- **Marine labels are rare in service.** Health labels need a dry-dock or
  expert inspection, so a pilot would monitor label-free signals (for
  example disagreement between redundant sensors) plus occasional checks
  such as post-wash recovery.
- **The noise stress test is stylised:** seeded noise up to 8× instrument
  level, ±0.5–2% offsets on one sensor, six weeks of frozen and noisy grid
  feeds. It is not measured field data. Coverage restored after
  recalibration is expected by construction.
- Fast-start unit size and fuel prices are illustrative inputs. This is a
  research demonstration, not a production safety system.

## Run locally

Python 3.13 (see `.python-version`).

```bash
git clone https://github.com/Princeadhi123/wartsila-conformal-demo.git
cd wartsila-conformal-demo
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1    # Windows PowerShell
```

```bash
source .venv/bin/activate       # macOS / Linux
```

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py --server.port 8501
```

then open <http://localhost:8501>, or use `run_demo.sh` / `run_demo.bat`.
The prebuilt pipeline artifacts are already in `artifacts/`, so nothing
needs regenerating to run the demo.

To rebuild them from the raw data, run `python scripts/run_pipeline.py`
(a few minutes; `--only marine|energy|noise` runs one track). The first run
downloads the UCI dataset and about 130 MB from Open Power System Data,
with retries; the UCI file is checked against a SHA-256 checksum.

Development tools and tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Checks and deployment

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull
request: a lint pass, the tests with coverage, `pip-audit` on the runtime
dependencies, and an app smoke test. The live app on Streamlit Community
Cloud redeploys from `master`. Set Python 3.13 in the app's advanced
settings there, and consider protecting `master` so only changes that pass
CI reach it. The app hides error details from visitors
(`showErrorDetails = "none"`), and malformed links such as `?hour=abc`
fall back to safe defaults.

## Optional LLM advisory (CSC Aitta)

Every advisory can be generated by the offline deterministic composer; no
configuration is needed. When an LLM is configured, the offline advisory
still shows at once, and the LLM is asked only when the replay is paused
and **Ask LLM** is pressed. Its output is checked before it is shown:

- the response must match a strict schema, and every cited source must
  exist;
- links, images and HTML are stripped;
- any number that is not in the computed data or the cited sources is
  rejected;
- the headline and the confidence sentence are always computed;
- every advisory says where its text came from ("Text: deterministic
  composer" or "Text: LLM (model)").

Requests have a 10-second deadline (`UAA_LLM_TIMEOUT`, at most 15 s).
After a failure, LLM calls pause for 3 minutes. There are at most 12
requests a minute per process. Endpoints other than localhost must use
https. Anything rejected falls back to the offline advisory with a short
reason.

The default endpoint is CSC's **Aitta** research inference service:

- base URL `https://aitta-api.csc.fi/openai/v1`
- model `openai/gpt-oss-120b`

Get a token per the [Aitta documentation](https://docs.lumi-supercomputer.eu/laif/inference/aitta/)
and set it for the current session:

```powershell
$env:UAA_LLM_API_KEY = "<your token>"
```

Alternatives: root-level entries in Streamlit secrets (see
`.streamlit/secrets.toml.example`) or a single-line token in
`~/.aitta_token`. `UAA_LLM_BASE_URL` / `UAA_LLM_MODEL` can point at any
other OpenAI-compatible server. Latency notes are in
[docs/LLM_LATENCY.md](docs/LLM_LATENCY.md).

**Never commit API keys** — keep tokens out of git, issues and chat.

## Data

- **Marine:** UCI Condition Based Maintenance (CBM) dataset — a numerical
  simulator of a naval frigate gas-turbine propulsion plant, 11,934
  steady-state points. Coraddu, A., Oneto, L., Ghio, A., Savio, S.,
  Anguita, D., Figari, M. (2014), UCI Machine Learning Repository.
  Compressor fouling stands in for turbocharger-compressor and
  charge-air-cooler fouling, and turbine decay for turbocharger-turbine or
  nozzle wear.
- **Energy:** Open Power System Data, `time_series` package (2020-10-06
  release), Finland — hourly load and wind generation. Wiese, F. et al.
  (2019). Licence: CC-BY-4.0 (data), MIT (code). The source data contain
  frozen stretches (for example 23 hours on 17–18 September 2019); the
  energy console marks them.
- Marine sensor noise is injected synthetically and the knowledge base is
  written for this demo — no Wärtsilä proprietary or manufacturer data is
  used anywhere.
