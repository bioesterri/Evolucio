"""Run-level metric registry and adapters to PR-43/44 definitions."""

from dataclasses import dataclass
from math import isfinite
from typing import cast

import polars as pl

from evolucio.analysis.genealogy import genealogy_nodes
from evolucio.analysis.genetic_diversity import (
    genetic_diversity_at_checkpoint,
    genetic_diversity_series,
)
from evolucio.analysis.genome_distance import founder_genome_divergence
from evolucio.analysis.lineage_analysis import analyze_lineages
from evolucio.analysis.population import bottlenecks
from evolucio.analysis.summary import analyze_run
from evolucio.analysis.survival import survival_curve
from evolucio.analysis.types import AnalysisPolicy, AnalysisUnavailableError, Metric, Quality
from evolucio.analysis.windows import AnalysisRun
from evolucio.experiments.design_spec import validate_metrics as validate_metrics
from evolucio.host.comparison_metrics import ENERGY_FIELDS as ENERGY_FIELDS
from evolucio.host.comparison_metrics import GENETIC_FIELDS as GENETIC_FIELDS
from evolucio.host.comparison_metrics import METRICS as METRICS
from evolucio.host.comparison_metrics import RESOURCE_FIELDS as RESOURCE_FIELDS
from evolucio.host.comparison_metrics import MetricSpecification as MetricSpecification


@dataclass(frozen=True, slots=True)
class Observation:
    name: str
    value: float | None
    quality: Quality
    reason: str | None = None
    dimension: str = ""


def _observation(name: str, value: object, dimension: str = "") -> Observation:
    numeric = float(value) if isinstance(value, (int, float)) and isfinite(value) else None
    return Observation(
        name,
        numeric,
        Quality.EXACT if numeric is not None else Quality.UNAVAILABLE,
        None if numeric is not None else "statistic not defined or source unavailable",
        dimension,
    )


def _section(values: dict[str, object], name: str) -> dict[str, object]:
    return cast(dict[str, object], values.get(name) or {})


def _lineage_metrics(data: AnalysisRun, policy: AnalysisPolicy) -> dict[str, object]:
    result = analyze_lineages(data, policy=policy).summaries
    mutations = _section(result, "mutations")
    offspring = _section(result, "offspring")
    diversity = _section(result, "diversity")
    lineages = _section(result, "lineages")
    births = cast(int | None, mutations.get("births_total"))
    effective = cast(int | None, mutations.get("mutation_effective_total"))
    return {
        **diversity,
        **mutations,
        "direct_offspring_mean": offspring.get("mean_direct_offspring"),
        "direct_offspring_median": offspring.get("median_direct_offspring"),
        "proportion_without_offspring_observed": offspring.get(
            "proportion_without_offspring_observed"
        ),
        "total_descendants": births,
        "maximum_generation": genealogy_nodes(data)
        .select(pl.col("generation").max())
        .collect()
        .item(),
        "active_lineage_count": lineages.get("lineages_alive_at_prefix_end"),
        "extinct_lineage_count": lineages.get("lineages_extinct"),
        "mean_effective_mutations_per_birth": effective / births
        if births and effective is not None
        else None,
    }


def _genetic_metrics(data: AnalysisRun, names: set[str]) -> dict[str, object]:
    end = data.coverage.end_step_exclusive
    values: dict[str, object] = {}
    if names & {"genetic_parameter_variance", "pairwise_rms_distance_per_parameter"}:
        sample = (
            genetic_diversity_series(data)
            .filter((pl.col("step") == end - 1) & (pl.col("population") > 0))
            .collect()
        )
        if sample.height:
            values.update(sample.row(0, named=True))
    if names & {"within_lineage_variance", "between_lineage_variance"}:
        try:
            checkpoint = genetic_diversity_at_checkpoint(data, end)
        except (AnalysisUnavailableError, FileNotFoundError):
            pass
        else:
            values.update(
                within_lineage_variance=checkpoint.within_lineage_variance,
                between_lineage_variance=checkpoint.between_lineage_variance,
            )
    if "founder_genome_divergence" in names:
        values["founder_genome_divergence"] = (
            founder_genome_divergence(data)
            .select(pl.col("rms_parameter_difference").mean())
            .collect()
            .item()
        )
    return values


def extract_metrics(
    data: AnalysisRun,
    policy: AnalysisPolicy,
    names: tuple[str, ...],
    fixed_age: int | None,
) -> list[Observation]:
    summary = analyze_run(data, policy=policy)
    population = summary.population_summary
    values: dict[str, object] = {
        "bottleneck_episode_count": summary.bottleneck_episode_count,
        "observed_death_age_mean": summary.mortality_summary.observed_death_age["mean"],
        "observed_death_age_median": summary.mortality_summary.observed_death_age["median"],
        "median_survival_age": None
        if summary.survival_summary is None
        else summary.survival_summary.median_survival_age,
    }
    if "bottleneck_observed_duration" in names and summary.bottleneck_episode_count is not None:
        values["bottleneck_observed_duration"] = (
            bottlenecks(data, policy).select(pl.col("duration_observed").sum()).collect().item()
        )
    if "survival_at_fixed_age" in names and fixed_age is not None and summary.survival_summary:
        curve = survival_curve(data, cohort_width_steps=policy.cohort_width_steps).collect()
        if curve.height and (
            fixed_age <= cast(int, curve["age"].max()) or curve["survival_probability"].last() == 0
        ):
            values["survival_at_fixed_age"] = (
                curve.filter(pl.col("age") <= fixed_age)
                .select(pl.col("survival_probability").last())
                .item()
            )
            if values["survival_at_fixed_age"] is None:
                values["survival_at_fixed_age"] = 1.0
    if any(METRICS[name].source == "PR-44 genealogy" for name in names):
        values.update(_lineage_metrics(data, policy))
    values.update(_genetic_metrics(data, set(names) & GENETIC_FIELDS))

    observations: list[Observation] = []
    for name in names:
        if name in ENERGY_FIELDS:
            metric = cast(
                Metric,
                getattr(
                    summary.energy_summary
                    if name not in RESOURCE_FIELDS
                    else summary.resource_summary,
                    name,
                ),
            )
            if metric.quality is not Quality.EXACT or metric.coverage != data.coverage:
                observations.append(
                    Observation(
                        name, None, metric.quality, metric.limitations or "exact horizon required"
                    )
                )
            else:
                observations.append(_observation(name, metric.value))
        elif name in {"deaths_by_cause", "death_fraction_by_cause"}:
            for cause in summary.mortality_summary.by_cause:
                column = "death_count" if name == "deaths_by_cause" else "death_fraction"
                observations.append(_observation(name, cause[column], str(cause["cause_code"])))
        elif (
            name == "time_to_extinction"
            and population is not None
            and not population.population_extinct
        ):
            observations.append(Observation(name, None, Quality.UNAVAILABLE, "right_censored"))
        else:
            observations.append(
                _observation(name, values.get(name, getattr(population, name, None)))
            )
    return observations
