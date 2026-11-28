"""Render persisted host snapshots using an explicitly attached Agg canvas."""

# Matplotlib leaves artist keyword argument types incomplete.
# pyright: reportUnknownMemberType=false
from pathlib import Path
from typing import TYPE_CHECKING

from .types import WorldMetadata, WorldMode, WorldVisualizationConfig

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from evolucio.host.dto import SimulationSnapshotDTO

# Okabe-Ito colors, assigned in sorted order of the selected IDs.
DEFAULT_CONFIG = WorldVisualizationConfig()

LINEAGE_COLORS = (
    "#e69f00",
    "#56b4e9",
    "#009e73",
    "#f0e442",
    "#0072b2",
    "#d55e00",
    "#cc79a7",
    "#000000",
)


def render_world(
    snapshot: "SimulationSnapshotDTO",
    *,
    config: WorldVisualizationConfig = DEFAULT_CONFIG,
    metadata: WorldMetadata,
) -> "Figure":
    """Return an unregistered figure without writing files or changing the backend."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        raise RuntimeError(
            "Install the visualization extra (uv sync --extra visualization)"
        ) from exc

    world, population = snapshot.world, snapshot.population
    if int(world.occupancy.sum()) != population.alive_count:
        raise ValueError("occupancy and alive count disagree")
    figure = Figure(figsize=(config.figure_width, config.figure_height), dpi=config.dpi)
    FigureCanvasAgg(figure)
    axis = figure.add_axes((0.12, 0.23, 0.64 if config.show_colorbar else 0.80, 0.55))
    extent = (-0.5, world.width - 0.5, world.height - 0.5, -0.5)
    axis.set_xlim(extent[:2])
    axis.set_ylim(extent[2:])
    axis.set_aspect("equal")
    axis.set_facecolor("#ececec")
    if config.show_axes:
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    else:
        axis.set_xticks([])
        axis.set_yticks([])

    mode = config.mode
    ticks = None
    energy_norm = Normalize(metadata.death_threshold, metadata.max_energy)
    if mode is WorldMode.AGENT_ENERGY:
        scale = ScalarMappable(norm=energy_norm, cmap="plasma")
        label = "Energia (unitats del model)"
        ticks = [metadata.death_threshold, metadata.max_energy]
    else:
        if mode is WorldMode.RESOURCES:
            values = world.resources
            norm = Normalize(0, metadata.resource_capacity or 1)
            cmap = "viridis"
            label = "Recursos (unitats del model)"
            ticks = [0, metadata.resource_capacity] if metadata.resource_capacity else [0]
        elif mode is WorldMode.ENVIRONMENT:
            values = world.environment
            norm = Normalize(0, 1)
            cmap = "cividis"
            label = "Valor ambiental (0-1)"
            ticks = [0, 0.5, 1]
        else:
            values = world.occupancy
            norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3, clip=True)
            cmap = ListedColormap(["#eeeeee", "#6baed6", "#08306b"])
            label = "Agents per cel·la"
            ticks = [0, 1, 2]
        scale = axis.imshow(
            values,
            origin="upper",
            extent=extent,
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
        )

    colors = dict(zip(sorted(config.highlighted_lineage_ids), LINEAGE_COLORS, strict=False))
    if config.show_agents:
        positions = population.position
        lineages = population.lineage_id.tolist()
        if mode is WorldMode.AGENT_ENERGY:
            axis.scatter(
                positions[:, 0],
                positions[:, 1],
                c=population.energy,
                norm=energy_norm,
                cmap=scale.cmap,
                s=20,
                linewidths=1.0,
                edgecolors=[colors.get(i, "#494949") for i in lineages],
            )
        else:
            axis.scatter(
                positions[:, 0],
                positions[:, 1],
                color=[colors.get(i, "#ffffff") for i in lineages],
                s=20,
                edgecolors="#222222",
                linewidths=0.6,
            )
        if colors:
            heading = "Vora dels llinatges" if mode is WorldMode.AGENT_ENERGY else "Llinatges"
            figure.text(0.12, 0.125, heading, fontsize=8)
            for index, (lineage, color) in enumerate(colors.items()):
                figure.text(
                    0.12 + index % 4 * 0.22,
                    0.087 - index // 4 * 0.035,
                    f"● {lineage}",
                    fontsize=8,
                    bbox={"facecolor": color, "alpha": 0.5, "edgecolor": "none", "pad": 1},
                )
    if config.show_colorbar:
        color_axis = figure.add_axes((0.80, 0.23, 0.028, 0.55))
        bar = figure.colorbar(scale, cax=color_axis, label=label, ticks=ticks)
        if mode is WorldMode.OCCUPANCY:
            bar.set_ticks([0, 1, 2], labels=["0", "1", "2+"])

    figure.text(
        0.12,
        0.95,
        f"state_step = {snapshot.state_step}   ·   Població: {population.alive_count}",
        fontsize=11,
        weight="bold",
        va="top",
    )
    context = f"{world.width} x {world.height}"
    if metadata.boundary_mode:
        context += f" · frontera {metadata.boundary_mode}"
    figure.text(
        0.12,
        0.905,
        f"{context} · Recursos totals: {world.resources.sum(dtype='float64'):.6g}",
        fontsize=8,
        va="top",
    )
    figure.text(0.12, 0.865, f"Run {metadata.run_id}", fontsize=8, va="top")
    details = " · ".join(
        f"{name} {value}"
        for name, value in (
            ("estat", metadata.run_status),
            ("llavor", metadata.seed),
            ("cas", metadata.case_id),
        )
        if value is not None
    )
    if details:
        figure.text(0.12, 0.831, details, fontsize=7, va="top")
    if metadata.experiment_id:
        figure.text(0.12, 0.803, f"Experiment {metadata.experiment_id}", fontsize=7, va="top")
    return figure


def save_world_frame(
    snapshot: "SimulationSnapshotDTO",
    output_path: Path,
    *,
    config: WorldVisualizationConfig = DEFAULT_CONFIG,
    metadata: WorldMetadata,
    overwrite: bool = False,
) -> None:
    """Write one PNG, releasing artists even when the write fails."""
    if output_path.suffix.lower() != ".png":
        raise ValueError("output file must have a .png extension")
    figure = render_world(snapshot, config=config, metadata=metadata)
    try:
        with output_path.open("wb" if overwrite else "xb") as stream:
            figure.savefig(stream, format="png", dpi=config.dpi)
    finally:
        figure.clear()
