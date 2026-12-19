"""Synthesize the demo narration and lay out the video timeline.

    python scripts/video/narrate.py --models DIR [--build DIR]

Reads scripts/video/narration.json, reads every sentence with the local
Kokoro ONNX voice (af_heart, en-US, 24 kHz; kokoro-v1.0.onnx and
voices-v1.0.bin in DIR, from the kokoro-onnx GitHub releases) and places the
sentences on one timeline with the pacing of the first video: 0.45 s before
the first sentence, 0.12 s between sentences, 0.8 s between scenes.

Writes <build>/narration.wav (24 kHz mono), <build>/timeline.json (scene
and sentence times, used by render.js) and the subtitles next to the video,
deliverables/project_demo_tighter_transitions.srt.

Needs: pip install kokoro-onnx soundfile
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SRT_OUT = ROOT / "deliverables" / "project_demo_tighter_transitions.srt"

FIRST_LEAD = 0.45   # silence before the first sentence
LEAD = 0.35         # scene start -> first sentence
GAP = 0.12          # between sentences of a scene
TAIL = 0.45         # last sentence -> scene end
FINAL_TAIL = 1.4    # hold the closing card


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, type=Path)
    ap.add_argument("--build", type=Path, default=ROOT / "build" / "video")
    args = ap.parse_args()
    args.build.mkdir(parents=True, exist_ok=True)

    from kokoro_onnx import Kokoro

    spec = json.loads((HERE / "narration.json").read_text(encoding="utf-8"))
    tts = Kokoro(str(args.models / "kokoro-v1.0.onnx"),
                 str(args.models / "voices-v1.0.bin"))

    clips, sr = [], None
    for scene in spec["scenes"]:
        for text in scene["sentences"]:
            audio, sr = tts.create(text, voice=spec["voice"], speed=spec["speed"],
                                   lang=spec["lang"])
            clips.append(np.asarray(audio, dtype=np.float32))

    t, k = 0.0, 0
    scenes, placed = [], []
    for i, scene in enumerate(spec["scenes"]):
        start = t
        t += FIRST_LEAD if i == 0 else LEAD
        sentences = []
        for j, text in enumerate(scene["sentences"]):
            if j:
                t += GAP
            dur = len(clips[k]) / sr
            sentences.append({"text": text, "start": round(t, 3),
                              "end": round(t + dur, 3)})
            placed.append((t, clips[k]))
            t += dur
            k += 1
        t += FINAL_TAIL if i == len(spec["scenes"]) - 1 else TAIL
        scenes.append({"id": scene["id"], "title": scene["title"],
                       "start": round(start, 3), "end": round(t, 3),
                       "sentences": sentences})

    total = t
    track = np.zeros(int(np.ceil(total * sr)) + 1, dtype=np.float32)
    for at, clip in placed:
        i0 = int(round(at * sr))
        track[i0:i0 + len(clip)] += clip
    sf.write(args.build / "narration.wav", track, sr, subtype="PCM_16")
    (args.build / "timeline.json").write_text(json.dumps(
        {"duration": round(total, 3), "fps": 30, "scenes": scenes}, indent=2))

    lines, n = [], 0
    for scene in scenes:
        for s in scene["sentences"]:
            n += 1
            wrapped = "\n".join(textwrap.wrap(s["text"], 78))
            lines.append(f"{n}\n{srt_time(s['start'])} --> {srt_time(s['end'])}\n"
                         f"{wrapped}\n")
    SRT_OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{n} sentences, {total:.2f} s -> {args.build / 'narration.wav'}")


if __name__ == "__main__":
    main()
