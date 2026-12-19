"""Regenerate all pipeline artifacts: python scripts/run_pipeline.py

Runs the marine track (ensemble + conformal on the UCI naval propulsion
dataset), the energy track (quantile regression + CQR/ACI on Finnish
residual load) and the synthetic-noise stress test of both. Each takes
roughly 1-2 minutes; pass --skip-noise to leave the stress test out, or
--only marine|energy|noise to run a single track.
Artifacts land in `artifacts/` and are consumed by the demo app and the
tests.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uaagent import energy, marine, noise  # noqa: E402


def _tracks(argv: list[str]) -> set[str]:
    if "--only" in argv:
        i = argv.index("--only")
        if i + 1 >= len(argv) or argv[i + 1] not in ("marine", "energy", "noise"):
            sys.exit("usage: run_pipeline.py [--skip-noise] [--only marine|energy|noise]")
        return {argv[i + 1]}
    return {"marine", "energy"} | (set() if "--skip-noise" in argv else {"noise"})


def main() -> None:
    t0 = time.time()
    tracks = _tracks(sys.argv[1:])
    if "marine" in tracks:
        print("== marine track ==")
        mm = marine.run()
        for tgt, tm in mm["targets"].items():
            s = tm["test"]
            print(
                f"{tgt}: coverage {s['coverage_adaptive']:.3f} adaptive "
                f"({s['coverage_split']:.3f} split), "
                f"false alarms naive {s['naive_false_alarm_rate']:.3f} -> "
                f"ua {s['ua_false_alarm_rate']:.4f}"
            )
    if "energy" in tracks:
        print("== energy track ==")
        em = energy.run()
        c, ms = em["coverage"], em["misses"]["adaptive"]
        print(
            f"energy coverage: raw {c['raw_quantile_regression']:.3f} -> "
            f"static conformal {c['cqr_static']:.3f} -> drift-adaptive {c['cqr_aci']:.3f} "
            f"(target {1 - em['alpha']:.0%}); misses below {ms['below']:.3f} / above {ms['above']:.3f}"
        )
        r = em["reserve"]["conformal_dynamic"]
        print(
            f"dynamic reserve: mean {r['mean_reserve_mw']:.0f} MW, "
            f"shortfall freq {r['shortfall_frequency']:.3f}"
        )
        w = em["reserve_alert"]["test"]["watch"]
        print(
            f"shortfall-risk watch: load exceeded committed capacity in {w['precision']:.3f} of "
            f"flagged hours vs {w['shortfall_rate_when_not_flagged']:.3f} otherwise "
            f"(recall {w['recall']:.3f})"
        )
    if "noise" in tracks:
        print("== noise stress test ==")
        nm = noise.run()
        for scen in ("matched", "stale"):
            r = next(x for x in nm["marine"]["targets"]["kMc"]["test"][scen]
                     if x["level"] == 8.0)
            print(f"kMc at 8x sensor noise, {scen}: coverage {r['coverage']:.3f}, "
                  f"ua false alarms {r['ua_false_alarm_rate']:.4f}")
        f = nm["energy"]["fault"]["during"]
        print(f"energy feed fault: static coverage {f['coverage_static']:.3f}, "
              f"ACI {f['coverage_aci']:.3f}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
