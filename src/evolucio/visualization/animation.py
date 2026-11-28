"""Bounded GIF export from a sequence of existing captures."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .types import WorldMetadata, WorldVisualizationConfig
from .world import render_world

if TYPE_CHECKING:
    from evolucio.host.dto import SimulationSnapshotDTO

    from .timeline import PopulationTimeline

MAX_GIF_FRAMES = 200
MAX_GIF_PIXELS = 40_000_000


@dataclass(frozen=True, slots=True)
class AnimationConfig:
    start_step: int | None = None
    end_step: int | None = None
    snapshot_stride: int = 1
    max_frames: int = 100
    frames_per_second: int = 5

    def __post_init__(self) -> None:
        for bound in (self.start_step, self.end_step):
            if bound is not None and (type(bound) is not int or bound < 0):
                raise ValueError("step bounds must be nonnegative integers")
        if (
            self.start_step is not None
            and self.end_step is not None
            and self.start_step > self.end_step
        ):
            raise ValueError("start_step must be at most end_step")
        for name, value, limit in (
            ("snapshot_stride", self.snapshot_stride, None),
            ("max_frames", self.max_frames, MAX_GIF_FRAMES),
            ("frames_per_second", self.frames_per_second, 30),
        ):
            if type(value) is not int or value < 1 or (limit is not None and value > limit):
                raise ValueError(f"invalid {name}: {value}")


def save_world_animation(
    snapshots: Iterable["SimulationSnapshotDTO"],
    output_path: Path,
    *,
    config: WorldVisualizationConfig,
    metadata: WorldMetadata,
    animation: AnimationConfig,
    timeline: "PopulationTimeline | None" = None,
) -> None:
    """Encode uniform playback, keeping only bounded indexed-color frames."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from PIL import Image
    except ModuleNotFoundError as exc:
        if exc.name not in {"PIL", "matplotlib"}:
            raise
        raise RuntimeError(
            "Install the visualization extra (uv sync --extra visualization)"
        ) from exc

    frames: list[Image.Image] = []
    geometry = None
    previous_step = -1
    try:
        for snapshot in snapshots:
            size = (snapshot.world.width, snapshot.world.height)
            if geometry is not None and geometry != size:
                raise ValueError("animation world geometry changed")
            geometry = size
            if snapshot.state_step <= previous_step:
                raise ValueError("animation snapshots must be strictly ordered")
            previous_step = snapshot.state_step
            if len(frames) >= animation.max_frames:
                raise ValueError("animation exceeds max_frames")
            figure = render_world(snapshot, config=config, metadata=metadata)
            try:
                if timeline is not None:
                    timeline.draw(figure, snapshot)
                canvas = figure.canvas
                assert isinstance(canvas, FigureCanvasAgg)
                width, height = canvas.get_width_height()
                if (len(frames) + 1) * width * height > MAX_GIF_PIXELS:
                    raise ValueError(f"animation exceeds {MAX_GIF_PIXELS} total frame pixels")
                canvas.draw()
                with (
                    Image.frombytes("RGBA", (width, height), bytes(canvas.buffer_rgba())) as rgba,
                    rgba.convert("RGB") as rgb,
                ):
                    frames.append(rgb.quantize(colors=256))
            finally:
                figure.clear()
        if not frames:
            raise ValueError("no snapshots selected")
        with output_path.open("xb") as stream:
            frames[0].save(
                stream,
                format="GIF",
                save_all=True,
                append_images=frames[1:],
                duration=round(100 / animation.frames_per_second) * 10,
                loop=0,
                disposal=2,
            )
    finally:
        for frame in frames:
            frame.close()
