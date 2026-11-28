"""Temporal plotting invariants without a running simulator."""

import numpy as np
import polars as pl
import pytest

from evolucio.visualization.lineages import LineageRank, select_lineages
from evolucio.visualization.temporal import DEFAULT_TEMPORAL_CONFIG, Plot, envelope, new_figure


def test_envelope_retains_spike_and_extinction() -> None:
    values = np.full(120, 10.0)
    values[17] = 100
    values[24] = 0
    chosen = envelope(values, 12)
    assert len(chosen) <= 12
    assert {0, 17, 24, 119}.issubset(chosen)
    assert (np.diff(chosen) > 0).all()


def test_unknown_observations_break_lines_and_partial_bars() -> None:
    figure = new_figure(DEFAULT_TEMPORAL_CONFIG)
    axis = figure.add_subplot()
    plot = Plot(DEFAULT_TEMPORAL_CONFIG)
    frame = pl.DataFrame({"x": [1, 2, 3], "y": [4.0, None, 7.0]})
    plot.series(axis, frame, "x", "y", "Exact")
    assert np.isnan(axis.lines[0].get_ydata()).any()
    plot.series(axis, frame, "x", "y", "Sampled", sampled=True)
    assert axis.lines[1].get_linestyle() == "None"
    window = pl.DataFrame({"covered_start": [0, 5], "steps_covered": [5, 2], "n": [4, 1]})
    plot.bars(axis, window, "n", "Flux")
    assert [bar.get_width() for bar in axis.patches] == [5, 2]
    figure.clear()


@pytest.mark.parametrize(
    ("rank", "expected"),
    [
        (LineageRank.DESCENDANTS, (3, 7)),
        (LineageRank.DURATION, (9, 3)),
        (LineageRank.FINAL_POPULATION, (7, 3)),
    ],
)
def test_lineage_rank_breaks_ties_by_id(rank: LineageRank, expected: tuple[int, ...]) -> None:
    table = pl.DataFrame(
        {
            "lineage_id": [7, 9, 3],
            "total_descendants": [5, 0, 5],
            "duration_observed_steps": [1, 8, 2],
            "alive_final": [5, 0, 3],
        }
    )
    assert select_lineages(table, 2, (), rank) == expected
    assert select_lineages(table, 2, (9,), rank) == (9,)
    with pytest.raises(ValueError, match="exist"):
        select_lineages(table, 2, (999,), rank)


@pytest.mark.parametrize(
    "options",
    [
        {"window_steps": 0},
        {"max_plot_points": 3},
        {"max_highlighted_lineages": 9},
        {"figure_height": 0.5},
        {"show_environment_changes": 1},
    ],
)
def test_invalid_visual_config(options: dict[str, object]) -> None:
    from evolucio.visualization.temporal import TemporalVisualizationConfig

    with pytest.raises(ValueError):
        TemporalVisualizationConfig(**options)


def test_unavailable_series_and_flow_are_explicit() -> None:
    figure = new_figure(DEFAULT_TEMPORAL_CONFIG)
    axis = figure.add_subplot()
    frame = pl.DataFrame({"x": [1, 2], "y": [None, None]})
    plot = Plot(DEFAULT_TEMPORAL_CONFIG)
    plot.series(axis, frame, "x", "y", "Estoc")
    plot.bars(axis, frame, "y", "Flux")
    assert not axis.lines and not axis.patches
    assert all("No disponible" in label.get_text() for label in axis.texts)
    assert plot.points == {"Estoc": 0, "Flux": 0}
    figure.clear()
