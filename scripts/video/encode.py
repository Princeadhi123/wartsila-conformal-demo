"""Encode the rendered demo video into the files in deliverables/.

    python scripts/video/encode.py [--build DIR] [--cap DIR]

Reads <build>/frames/ (render.js), <build>/narration.wav and
<build>/timeline.json (narrate.py). Writes:

    project_demo_tighter_transitions.mp4  1920 x 1080, 30 fps, AAC 48 kHz stereo
    project_demo_readme_upload.mp4        1280 x 720, under 10 MB for a GitHub upload
    demo_preview.gif                      8 s at 960 x 540, 12 fps: scene 3 into 4
    poster_polished.png                   the confirmed alert, scene 4
    contact_sheet_polished.jpg            one frame per scene, 3 x 3

The narration is normalized to -18 LUFS (true peak -2 dBTP), the loudness of
the first video. The poster is rendered as a lossless still by render.js.

Needs: ffmpeg, Pillow, and Node with Playwright for the poster.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "deliverables"
README_LIMIT = 9_500_000  # bytes; GitHub takes video uploads up to 10 MB


def ffmpeg(*args: str) -> str:
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stderr


def normalize(src: Path, dst: Path) -> None:
    """Two-pass loudnorm to -18 LUFS, resampled to 48 kHz stereo."""
    target = "I=-18:TP=-2:LRA=7"
    log = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(src),
         "-af", f"loudnorm={target}:print_format=json", "-f", "null", "-"],
        check=True, capture_output=True, text=True).stderr
    m = json.loads(log[log.rindex("{"):log.rindex("}") + 1])
    af = (f"loudnorm={target}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
          f"offset={m['target_offset']}:linear=true,aresample=48000")
    ffmpeg("-i", str(src), "-af", af, "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(dst))


def encode_video(frames: Path, audio: Path, dst: Path, *, scale: str | None, crf: int, abr: str) -> None:
    vf = ["-vf", f"scale={scale}:flags=lanczos"] if scale else []
    ffmpeg("-framerate", "30", "-i", str(frames / "%05d.jpg"), "-i", str(audio),
           "-map", "0:v", "-map", "1:a", *vf,
           "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-c:a", "aac", "-b:a", abr, "-ar", "48000", "-ac", "2",
           "-movflags", "+faststart",
           "-metadata", "title=Uncertainty-aware decision agent - narrated demo", str(dst))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, default=ROOT / "build" / "video")
    ap.add_argument("--cap", type=Path, default=None, help="captures (default <build>/cap)")
    a = ap.parse_args()
    build, cap = a.build, a.cap or a.build / "cap"
    frames = build / "frames"
    tl = json.loads((build / "timeline.json").read_text())
    scenes = {s["id"]: s for s in tl["scenes"]}
    fps = tl["fps"]

    audio = build / "narration_48k.wav"
    normalize(build / "narration.wav", audio)
    print("narration normalized")

    encode_video(frames, audio, OUT / "project_demo_tighter_transitions.mp4", scale=None, crf=20, abr="192k")
    print("1080p video done")

    crf = 19
    small = OUT / "project_demo_readme_upload.mp4"
    while True:
        encode_video(frames, audio, small, scale="1280:720", crf=crf, abr="96k")
        if small.stat().st_size <= README_LIMIT:
            break
        crf += 2
    print(f"720p video done (crf {crf}, {small.stat().st_size / 1e6:.1f} MB)")

    # 8 s preview: the end of the watch scene into the confirmed alert
    gif_start = scenes["confirmed"]["start"] - 3.25
    ffmpeg("-framerate", str(fps), "-start_number", str(round(gif_start * fps)), "-t", "8",
           "-i", str(frames / "%05d.jpg"),
           "-vf", "fps=12,scale=960:540:flags=lanczos,split[a][b];"
                  "[a]palettegen=max_colors=192:stats_mode=diff[p];"
                  "[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle",
           "-loop", "0", str(OUT / "demo_preview.gif"))
    print("gif done")

    # poster: the confirmed alert, boxed, 3.5 s into its sentence
    t = round(scenes["confirmed"]["sentences"][0]["start"] + 3.5, 2)
    subprocess.run(["node", str(HERE / "render.js"), "--cap", str(cap), "--build", str(build),
                    "--times", str(t)], check=True)
    Image.open(build / "stills" / f"t{t:.2f}.png").convert("RGB").save(OUT / "poster_polished.png", optimize=True)
    print("poster done")

    # contact sheet: each scene halfway through its last sentence
    sheet = Image.new("RGB", (1920, 1080))
    nframes = len(list(frames.glob("*.jpg")))
    for i, s in enumerate(tl["scenes"][:9]):
        last = s["sentences"][-1]
        n = min(round((last["start"] + last["end"]) / 2 * fps), nframes - 1)
        im = Image.open(frames / f"{n:05d}.jpg").convert("RGB").resize((640, 360), Image.LANCZOS)
        sheet.paste(im, ((i % 3) * 640, (i // 3) * 360))
    sheet.save(OUT / "contact_sheet_polished.jpg", quality=88, optimize=True, progressive=True)
    print("contact sheet done")


if __name__ == "__main__":
    main()
