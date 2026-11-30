from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import dataset, material_package
from .tiling import TilingConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--staged", action="store_true", help="use the tracks staged alongside the captures")
    parser.add_argument("--tiling-window-size", nargs=2, type=int, default=(100, 200), metavar=("H", "W"))
    parser.add_argument("--tiling-shift", type=int, default=20)
    parser.add_argument("--tiling-interp-dist", type=int, default=2)
    args = parser.parse_args()

    runs = dataset.discover_runs(args.project)
    if not runs:
        parser.error(f"no measurement runs in {args.project}")

    track_files = (
        {run.name: run.path / "cowtracker-results" / args.run_id / "tracks.json" for run in runs}
        if not args.staged
        else None
    )
    untiled = args.output / "untiled"
    tiled = args.output / "tiled"
    report = material_package.build(
        args.project,
        tiled,
        untiled,
        TilingConfig(tuple(args.tiling_window_size), args.tiling_shift, args.tiling_interp_dist),
        track_files=track_files,
        manifest_name="processing.json",
    )
    # Keep one report for the whole processing result, including orientations that failed.
    report["run_id"] = args.run_id
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (untiled / "build_report.json").unlink()
    (tiled / "build_report.json").unlink()
    paired = {
        orientation
        for orientation, branches in dataset.discover_orientations(args.project).items()
        if all(branch in branches for branch in dataset.BRANCHES)
    }
    failed = not paired
    for orientation, entry in report["orientations"].items():
        if entry["status"] != "built":
            failed |= orientation in paired
            print(f"{orientation}: {entry['reason']}", file=sys.stderr)
            continue
        for key in ("ps_skipped", "tiling_skipped"):
            if key in entry:
                print(f"{orientation}: {key.replace('_', ' ')}: {entry[key]}", file=sys.stderr)
        for warning in entry["warnings"]:
            print(f"{orientation}: {warning}", file=sys.stderr)

    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
