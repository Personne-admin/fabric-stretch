from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from synthetic_project import COLS, ROWS, make_project

REPO = Path(__file__).resolve().parents[2]
SERVER = REPO / "server"


@pytest.mark.parametrize("mode", ["local", "ssh"])
def test_process_tracks_and_generates_press_outputs(tmp_path, mode):
    if mode == "ssh" and not shutil.which("rsync"):
        pytest.skip("rsync is needed for the fake SSH integration test")
    if not shutil.which("flock"):
        pytest.skip("the processing frontend requires flock")

    project = make_project(tmp_path / "fabric")
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    for run in project.iterdir():
        (run / "tracks.json").rename(fixtures / f"{run.name}.json")

    env = {
        **os.environ,
        "FABSIM_ADAPTER": str(SERVER / "tests/fake_adapter.py"),
        "TRACKER_ROOT": str(tmp_path / "tracker"),
        "FABSIM_DATA_ROOT": str(tmp_path),
        "TRACKER_PYTHON": sys.executable,
        "TRACKER_LOCAL_PYTHON": sys.executable,
        "TRACKER_SSH_HOST": "fakehost",
        "FAKE_ADAPTER_TRACKS": str(fixtures),
        "PATH": f"{SERVER / 'tests/fakebin'}:{os.environ['PATH']}",
    }
    config = tmp_path / "tracker.env"
    config.touch()
    command = [
        str(SERVER / "fabsim-track"),
        "--env",
        str(config),
        "--mode",
        mode,
        "process",
        str(project),
        "--run-id",
        "test",
        "--grid-cols",
        str(COLS),
        "--grid-rows",
        str(ROWS),
        "--tiling-window-size",
        "8",
        "16",
        "--tiling-shift",
        "3",
        "--tiling-interp-dist",
        "1",
    ]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    output = project / "processed"
    report = json.loads((output / "report.json").read_text())
    assert report["run_id"] == "test"
    assert report["orientations"]["warp"]["status"] == "built"
    for variant in ("untiled", "tiled"):
        directory = output / variant / "warp"
        manifest = json.loads((directory / "processing.json").read_text())
        state = manifest["branches"]["loading"][0]
        assert all((directory / state[key]).is_file() for key in ("texture", "albedo", "normal"))
    assert (output / "tiled/warp/tiling_seams.npz").is_file()
    assert (project / "warp_loading/tracks.json").is_file()
    assert not (project / "material_package_v3").exists()
    assert not list((tmp_path / "tracker").glob("process.*"))

    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "already present and valid" in result.stdout


@pytest.mark.parametrize("recovery", ["clean-path", "v7", "unrelated"])
def test_cuda_retry_is_scoped_to_cudnn_mismatches(recovery):
    result = subprocess.run(
        [
            "bash",
            "-c",
            r"""
source "$1"
export LD_LIBRARY_PATH=/inherited
unset TORCH_CUDNN_V8_API_DISABLED
tracker_cuda_paths
fake_tracker() {
    echo "attempt ${LD_LIBRARY_PATH:-clean} ${TORCH_CUDNN_V8_API_DISABLED:-v8}"
    if [[ $2 == unrelated ]]; then
        return 7
    elif [[ $2 == clean-path && -z ${LD_LIBRARY_PATH:-} ]] ||
         [[ ${TORCH_CUDNN_V8_API_DISABLED:-0} == 1 ]]; then
        return 0
    fi
    echo CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH >&2
    return 1
}
tracker_cuda_run fake_tracker unused "$2"
""",
            "bash",
            str(SERVER / "lib/cuda.sh"),
            recovery,
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "TRACKER_CUDNN_PREFIX": "", "TRACKER_LD_LIBRARY_PATH": ""},
        timeout=15,
    )
    expected = {
        "clean-path": ["attempt /inherited v8", "attempt clean v8"],
        "v7": ["attempt /inherited v8", "attempt clean v8", "attempt clean 1"],
        "unrelated": ["attempt /inherited v8"],
    }
    assert result.returncode == (7 if recovery == "unrelated" else 0)
    assert [line for line in result.stdout.splitlines() if line.startswith("attempt ")] == expected[recovery]
