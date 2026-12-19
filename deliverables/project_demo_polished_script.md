# Project demo video — narration script (editable)

Narration is read by a local Kokoro ONNX voice (af_heart, en-US, 24 kHz).
The video is rebuilt from the current app (Streamlit 1.68): nine scenes,
about 2 min 26 s. Figures are spoken with their uncertainty where it matters
(for example the wide 6× to 60× range behind "about nineteen times fewer
false alarms"), and the advisory is described as advisory only.

To change the video, edit the sentences in `scripts/video/narration.json`
and run `scripts/video/build.sh MODELS_DIR [APP_URL]` (see its header). It
rebuilds the narration, subtitles, both MP4s, the GIF, the poster and the
contact sheet from the running app.

## Scene 1 · 0:00–0:09 — "When should an operator trust an AI alert?"

> A prediction only helps an operator who knows when to trust it. This research demo shows the uncertainty and the evidence behind every alert.

On screen: Title card over the overview chart's compressor-health band.

## Scene 2 · 0:09–0:23 — "Predict. Calibrate. Explain."

> Machine learning estimates equipment health and electricity demand. Each estimate gets an interval that holds the true value in about nine of ten cases. Alerts come from that interval, and each one cites its procedures.

On screen: Overview page: hero chart, the 88.7% coverage tile (95% CI 87.4–90.0%), then step 2 of How it works.

## Scene 3 · 0:23–0:37 — "Marine: watch before acting"

> A public gas turbine simulator stands in for a ship's engine. The blue band is the ninety percent interval around compressor health. When it reaches the threshold, the agent raises a watch: gather evidence, no action yet.

On screen: Marine console flipping from hour 318 to 347: the 90% band, the Watch marker, the Compressor readout and the What to notice line.

## Scene 4 · 0:37–1:02 — "Confirmed means stronger evidence"

> A confirmed alert needs the whole interval past the threshold. Conventional alarms use the point estimate alone; two came while the compressor was still healthy. The price is time: the watch came within an hour of the fault, but confirmation took over a day. On test data, the agent raised about nineteen times fewer false alarms, with a wide range, six to sixty, because there were only three such events.

On screen: Hours 422 to 435 with Ground truth on: the Confirmed alert at hour 432, the two false conventional alarms (hollow triangles at 361 and 387), the two alert feeds (Watch at 405, Confirmed at 432), then the Validation summary (~19×, range about 6× to 60×).

## Scene 5 · 1:02–1:14 — "Same evidence. Less overload."

> Operators do not always have time to read. When other alerts pile up, the advisory shrinks to a short list of actions. The alert itself stays the same, and the advice is advisory only.

On screen: The same hour-347 Watch advisory side by side: Standard with no other alerts, Focus with five more alerts from other assets; the computed confidence statement and the Advisory only caption.

## Scene 6 · 1:14–1:33 — "Energy: plan with uncertainty"

> The energy console forecasts Finland's residual load three hours ahead. Played from the ninth of May, it confirms a shortfall risk, and a few hours later load really does exceed committed capacity. Coverage holds across many hours, not for each forecast: ninety percent over twenty-one months of drift.

On screen: Energy console played from 09 May 2019: the Confirmed shortfall-risk alert for 10 May 01:00, then actual load above committed capacity at 10 May 05:00; then the rolling 30-day coverage chart (drift-adaptive band 90.0% over 21 months).

## Scene 7 · 1:33–2:01 — "Messy data: what still holds"

> Field data is messier, so the stress test adds sensor noise, a drifting transmitter and frozen grid feeds. Retrained and recalibrated, the marine band keeps about ninety percent coverage at eight times normal noise, but confirms far fewer faults. Without recalibration, coverage falls to about a third, so coverage is what to monitor in the field. With frozen grid feeds, the drift-adaptive band widens and keeps about eighty-nine percent.

On screen: Noise stress test: the three tabs; 8× noise retrained and recalibrated (coverage about 90%, far fewer degraded points confirmed); Not recalibrated (coverage 32%); frozen grid feeds (drift-adaptive band 89.3%, wider band).

## Scene 8 · 2:01–2:15 — "Optional language model. Computed numbers."

> An optional language model can write the advisory text. The numbers and the confidence statement are always computed by the app. Sources are cited, and without a model, as here, an offline composer writes the text.

On screen: The hour-432 advisory: headline, computed confidence statement, the cited sources, and the provenance caption (deterministic composer, advisory only).

## Scene 9 · 2:15–2:26 — "From prediction to an informed decision"

> A research demonstration, not a production safety system. Public data and synthetic manuals; the next step is validation with real operators.

On screen: Closing card.
