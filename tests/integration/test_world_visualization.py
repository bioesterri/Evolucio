"""Render archived simulator output through the versioned loaders."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image
from typer.testing import CliRunner

from evolucio.cli.main import app
from evolucio.persistence.local.artifacts import sha256_file
from evolucio.visualization.animation import AnimationConfig
from evolucio.visualization.export import open_visualization_run, select_animation

ARCHIVE = Path(__file__).resolve().parents[1] / "fixtures/persistence/recorded-run-pr41.zip"


@pytest.fixture
def source(tmp_path: Path) -> Path:
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    (run_dir,) = tmp_path.iterdir()
    return run_dir


@pytest.mark.functional_e2e
def test_exports_preserve_all_run_bytes(source: Path) -> None:
    def hashes() -> dict[Path, str]:
        return {path: sha256_file(path) for path in source.rglob("*") if path.is_file()}

    original = hashes()
    runner = CliRunner()
    directory = str(source)
    listing = runner.invoke(app, ["visualize", "list", directory])
    assert listing.exit_code == 0, listing.output
    steps = json.loads(listing.stdout)["state_steps"]
    assert steps == [3]
    missing = runner.invoke(app, ["visualize", "world", directory, "--state-step", "999999"])
    assert missing.exit_code != 0
    assert "available state_steps" in str(missing.exception)
    inside = runner.invoke(
        app, ["visualize", "world", directory, "--output", str(source / "invalid.png")]
    )
    assert inside.exit_code != 0
    assert "outside the source run" in str(inside.exception)

    for command, filename, selected, options in (
        ("world", "initial.png", steps[:1], ["--first", "--mode", "environment"]),
        ("world", "latest.png", steps[-1:], ["--latest", "--mode", "agent-energy"]),
        ("animate", "sequence.gif", steps[::2], ["--snapshot-stride", "2"]),
    ):
        target = source.parent / filename
        args = ["visualize", command, directory, "--output", str(target), *options]
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output or result.exception
        assert runner.invoke(app, args).exit_code != 0
        report = json.loads(target.with_name(f"{filename}.manifest.json").read_bytes())
        assert report["source_run_id"] == source.name
        assert report["source_snapshot_steps"] == selected
        assert report["source_snapshot_hashes"] == {
            str(record.state_step): record.sha256
            for record in open_visualization_run(source).list_snapshots()
            if record.state_step in selected
        }
        assert report["files"] == {filename: sha256_file(target)}
        with Image.open(target) as image:
            assert getattr(image, "n_frames", 1) == len(selected)
    assert hashes() == original


def test_corrupt_snapshot_rejected(source: Path) -> None:
    run = open_visualization_run(source)
    record = run.list_snapshots()[0]
    file = next((source / record.relative_path).rglob("zarr.json"))
    file.write_bytes(file.read_bytes() + b" ")
    result = CliRunner().invoke(app, ["visualize", "world", str(source), "--first"])
    assert result.exit_code != 0
    assert record.relative_path in str(result.exception)


def test_core_and_cli_import_without_graphics() -> None:
    script = """
import sys
from dataclasses import replace
from importlib.abc import MetaPathFinder

class BlockGraphics(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'matplotlib', 'PIL'}:
            raise ModuleNotFoundError(fullname, name=fullname)

sys.meta_path.insert(0, BlockGraphics())
from evolucio.cli.main import main
from evolucio.core.actions.contract import action_deltas
import jax.numpy as jnp
assert action_deltas(jnp.asarray([1, 2])).tolist() == [[0, -1], [0, 1]]
assert main(['--version']) == 0
assert main(['visualize', '--help']) == 0
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True)


@pytest.mark.parametrize("status", ["failed", "stopped"])
def test_terminal_partial_run_keeps_lifecycle(source: Path, status: str) -> None:
    path = source / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["status"] = status
    manifest["artifacts"] = [
        record for record in manifest["artifacts"] if record["relative_path"] != "summary.json"
    ]
    if status == "failed":
        manifest["error"] = {
            "error_type": "EventBufferIntegrityError",
            "message": "uncommitted telemetry",
            "occurred_at_utc": manifest["finished_at_utc"],
        }
    else:
        manifest["stop"] = {
            "reason": "requested",
            "requested_at_utc": None,
            "stopped_at_utc": manifest["finished_at_utc"],
            "ordered": True,
            "last_confirmed_state_step": 3,
            "last_committed_telemetry_step": 2,
            "last_valid_checkpoint_step": 3,
        }
    path.write_text(json.dumps(manifest))
    target = source.parent / "partial.png"
    result = CliRunner().invoke(
        app, ["visualize", "world", str(source), "--latest", "--output", str(target)]
    )
    assert result.exit_code == 0, result.output or result.exception
    report = json.loads(target.with_name("partial.png.manifest.json").read_bytes())
    assert report["source_run_status"] == status
    assert report["source_snapshot_steps"] == [3]


def test_capture_stride_and_bounds_use_index_positions(source: Path) -> None:
    run = open_visualization_run(source)
    assert run.zarr is not None
    (template,) = run.list_snapshots()
    captures = [template.model_copy(update={"state_step": step}) for step in (3, 4, 8, 15, 20)]
    run = replace(run, zarr=run.zarr.model_copy(update={"snapshots": captures}))
    animation = AnimationConfig(start_step=4, end_step=20, snapshot_stride=2, max_frames=2)
    assert [record.state_step for record in select_animation(run, animation)] == [4, 15]
    with pytest.raises(ValueError, match=r"available state_steps: \[3, 4, 8, 15, 20\]"):
        select_animation(run, AnimationConfig(start_step=22))
