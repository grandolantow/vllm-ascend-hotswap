"""Preview the stock/lazy, Plan A/B and native SwiGLU transactions. Use --live under RSI_JOB."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.v2_950dt_verify.run_stage_a import plan, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--live", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("demo_950dt"))
    args = parser.parse_args()
    tracks = []
    for track in ("t1_lazy_plan_ab", "t3_ascendc_so"):
        item = plan(track, args.out)
        tracks.append(run(item, args.out, False) if args.live else item)
        if tracks[-1].get("status") == "FAILED":
            break
    ok = all(t.get("status") != "FAILED" for t in tracks)
    print(
        json.dumps(
            dict(
                ok=ok,
                dry_run=not args.live,
                tracks=tracks,
                steps=[
                    "Vanilla vs lazy install(adopt_stock)",
                    "apply Plan A then rollback",
                    "apply recapture_clean_graph=True then rollback",
                    "bisheng build.sh",
                    "NativeArtifactRef v1_exact / v2_causal_scale apply, witness, rollback",
                ],
            ),
            indent=None if args.json else 2,
        )
    )
    return int(not ok)


if __name__ == "__main__":
    sys.exit(main())
