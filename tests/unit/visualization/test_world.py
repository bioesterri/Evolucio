"""Spatial geometry, fixed scales, and headless rendering."""

from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from matplotlib import pyplot
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

from evolucio.host.dto import PopulationSnapshotDTO, SimulationSnapshotDTO, WorldSnapshotDTO
from evolucio.visualization import (
    WorldMetadata,
    WorldMode,
    WorldVisualizationConfig,
    render_world,
    save_world_frame,
)
from evolucio.visualization.animation import AnimationConfig, save_world_animation

METADATA = WorldMetadata("test-run", 10, 2, 20)


def snapshot(step: int = 0, *, extinct: bool = False) -> SimulationSnapshotDTO:
    count = 0 if extinct else 3
    ids = np.arange(count)
    position = np.array([[3, 1], [3, 1], [1, 2]], dtype=int)[:count]
    occupancy = np.zeros((3, 5), dtype=int)
    np.add.at(occupancy, (position[:, 1], position[:, 0]), 1)
    population = PopulationSnapshotDTO(
        8,
        count,
        ids,
        ids,
        np.full(count, -1),
        np.array([4, 2, 7])[:count],
        ids,
        np.zeros(count, dtype=int),
        position,
        np.array([3.0, 7.0, 19.0])[:count],
        np.zeros(count, dtype=int),
        np.zeros(count, dtype=int),
    )
    resources = np.zeros((3, 5))
    resources[1, 3] = 8 if step == 0 else 0.8
    world = WorldSnapshotDTO(5, 3, resources, np.full((3, 5), 0.2), occupancy)
    return SimulationSnapshotDTO(1, step, 3, 3, 8, population, world)


def test_rectangular_geometry_and_resource_scale() -> None:
    for step in (0, 1):
        source = snapshot(step)
        figure = render_world(source, metadata=METADATA)
        axis = figure.axes[0]
        image = axis.images[0]
        assert isinstance(figure.canvas, FigureCanvasAgg)
        assert axis.get_xlim() == (-0.5, 4.5)
        assert axis.get_ylim() == (2.5, -0.5)
        assert axis.get_aspect() == 1
        assert image.origin == "upper"
        assert image.get_interpolation() == "nearest"
        assert image.get_clim() == (0, 10)
        np.testing.assert_array_equal(image.get_array(), source.world.resources)
        value = 8 if step == 0 else 0.8
        assert image.get_array()[1, 3] == value
        np.testing.assert_array_equal(axis.collections[0].get_offsets(), source.population.position)
        assert source.world.resources[1, 3] == value
        assert not source.world.resources.flags.writeable
        assert not source.population.position.flags.writeable
        figure.clear()


def test_other_layers_and_fixed_lineages() -> None:
    source = snapshot()
    config = WorldVisualizationConfig(highlighted_lineage_ids=(4, 2))
    first = render_world(source, metadata=METADATA, config=config)
    colors = first.axes[0].collections[0].get_facecolors().copy()
    first.clear()
    occupation = render_world(
        source, metadata=METADATA, config=replace(config, mode=WorldMode.OCCUPANCY)
    )
    image = occupation.axes[0].images[0]
    np.testing.assert_array_equal(image.get_array(), source.world.occupancy)
    assert image.get_array()[1, 3] == 2
    assert len(set(image.norm([0, 1, 2]))) == 3
    assert [tick.get_text() for tick in occupation.axes[1].get_yticklabels()] == ["0", "1", "2+"]
    occupation.clear()

    reordered = replace(source.population, lineage_id=np.array([2, 4, 7]))
    shifted = replace(source, state_step=4, population=reordered)
    energy = render_world(
        shifted, metadata=METADATA, config=replace(config, mode=WorldMode.AGENT_ENERGY)
    )
    scatter = energy.axes[0].collections[0]
    assert not energy.axes[0].images
    assert scatter.get_clim() == (2, 20)
    np.testing.assert_array_equal(scatter.get_array(), shifted.population.energy)
    np.testing.assert_allclose(scatter.get_edgecolors()[:2], colors[[1, 0]])
    energy.clear()

    for environment in (source.world.environment, np.arange(15).reshape(3, 5) / 14):
        frame = replace(source, world=replace(source.world, environment=environment))
        figure = render_world(
            frame, metadata=METADATA, config=replace(config, mode=WorldMode.ENVIRONMENT)
        )
        np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), environment)
        assert figure.axes[0].images[0].get_clim() == (0, 1)
        figure.clear()


@pytest.mark.parametrize("mode", list(WorldMode))
def test_extinction(mode: WorldMode) -> None:
    figure = render_world(
        snapshot(extinct=True), config=WorldVisualizationConfig(mode=mode), metadata=METADATA
    )
    assert len(figure.axes[0].collections[0].get_offsets()) == 0
    assert "Població: 0" in figure.texts[0].get_text()
    figure.clear()


def test_headless_exports_do_not_register_figures(tmp_path: Path) -> None:
    config = WorldVisualizationConfig(figure_width=6, figure_height=4, dpi=80)
    backend = matplotlib.get_backend()
    registered = pyplot.get_fignums()
    png = tmp_path / "frame.png"
    gif = tmp_path / "animation.gif"
    save_world_frame(snapshot(), png, config=config, metadata=METADATA)
    with pytest.raises(FileExistsError):
        save_world_frame(snapshot(1), png, config=config, metadata=METADATA)
    with Image.open(png) as image:
        assert image.format == "PNG"
        assert image.size == (480, 320)
        image.verify()
    save_world_animation(
        (snapshot(step) for step in (0, 3, 8)),
        gif,
        config=config,
        metadata=METADATA,
        animation=AnimationConfig(frames_per_second=5),
    )
    with Image.open(gif) as image:
        assert image.format == "GIF" and image.n_frames == 3
        for frame in range(image.n_frames):
            image.seek(frame)
            assert image.size == (480, 320)
            assert image.info["duration"] == 200
    assert pyplot.get_fignums() == registered
    assert matplotlib.get_backend() == backend


def test_frame_writer_releases_figures_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evolucio.visualization import world

    figure = render_world(snapshot(), metadata=METADATA)
    monkeypatch.setattr(world, "render_world", lambda *_args, **_kwargs: figure)
    with pytest.raises(FileNotFoundError):
        save_world_frame(snapshot(), tmp_path / "absent" / "frame.png", metadata=METADATA)
    assert not figure.axes


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"mode": "resources"}, "mode"),
        ({"figure_width": float("nan")}, "dimensions"),
        ({"dpi": 301}, "dpi"),
        ({"figure_width": 24, "figure_height": 24, "dpi": 300}, "pixels"),
        ({"show_agents": 1}, "booleans"),
        ({"highlighted_lineage_ids": (2, 2)}, "distinct"),
    ],
)
def test_world_config_bounds(options: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        WorldVisualizationConfig(**options)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"start_step": -1}, "step bounds"),
        ({"start_step": 5, "end_step": 3}, "start_step"),
        ({"snapshot_stride": 0}, "snapshot_stride"),
        ({"max_frames": 201}, "max_frames"),
        ({"frames_per_second": 31}, "frames_per_second"),
    ],
)
def test_animation_config_bounds(options: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        AnimationConfig(**options)
