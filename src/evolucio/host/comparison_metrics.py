"""Stable metric names and metadata shared by design and analysis."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class MetricSpecification:
    metric_name: str
    definition: str
    unit: str
    source: str
    aggregation: str
    availability_requirements: str
    ratio_scale: bool = True
    schema_version: int = 1
    direction: Literal["no_direction"] = "no_direction"


METRICS: dict[str, MetricSpecification] = {}


def _register(
    name: str,
    definition: str,
    unit: str,
    source: str,
    aggregation: str,
    requires: str,
    *,
    ratio_scale: bool = True,
) -> None:
    METRICS[name] = MetricSpecification(
        name,
        definition,
        unit,
        source,
        aggregation,
        requires,
        ratio_scale,
    )


for _name, _definition, _unit in (
    ("initial_population", "Live population at the initial state", "agents"),
    ("final_population", "Live population at the final state", "agents"),
    ("mean_population", "Mean post-transition live population", "agents"),
    ("median_population", "Median post-transition live population", "agents"),
    ("minimum_population", "Minimum post-transition live population", "agents"),
    ("maximum_population", "Maximum post-transition live population", "agents"),
    ("population_cv", "Population standard deviation divided by mean", "ratio"),
    ("births_total", "Committed births", "events"),
    ("deaths_total", "Committed deaths", "events"),
    ("population_extinct", "Population reached zero within the horizon", "indicator"),
    ("time_to_extinction", "Elapsed steps to observed extinction", "steps"),
    ("bottleneck_episode_count", "Observed below-threshold episodes", "episodes"),
    ("bottleneck_observed_duration", "Total observed steps within bottlenecks", "steps"),
):
    _register(
        _name,
        _definition,
        _unit,
        "PR-43 population",
        "full horizon",
        "verified population and events",
        ratio_scale=_name not in {"population_extinct", "time_to_extinction"},
    )

ENERGY_FIELDS = {
    "resource_consumed_total": "resources",
    "initial_resources": "resources",
    "final_resources": "resources",
    "observed_mean_resources": "resources",
    "feeding_energy_gained_total": "energy",
    "gross_energy_cost_total": "energy",
    "net_reproductive_energy_cost_total": "energy",
    "births_per_resource_consumed": "births/resource",
    "agent_steps_per_energy_cost": "agent-steps/energy",
    "energy_balance_residual": "energy",
}
RESOURCE_FIELDS = frozenset(
    {
        "resource_consumed_total",
        "initial_resources",
        "final_resources",
        "observed_mean_resources",
    }
)
for _name, _unit in ENERGY_FIELDS.items():
    _register(
        _name,
        _name.replace("_", " "),
        _unit,
        "PR-43 energy/resources",
        "full horizon",
        "exact PR-43 metric coverage",
        ratio_scale=_name not in {"energy_balance_residual", "net_reproductive_energy_cost_total"},
    )

for _name, _definition, _unit in (
    ("observed_death_age_mean", "Mean age of observed deaths", "steps"),
    ("observed_death_age_median", "Median age of observed deaths", "steps"),
    ("median_survival_age", "First age with Kaplan-Meier survival at or below 0.5", "steps"),
    ("survival_at_fixed_age", "Kaplan-Meier survival at the declared age", "fraction"),
):
    _register(
        _name,
        _definition,
        _unit,
        "PR-43 mortality/survival",
        "full horizon",
        "verified events and identifiable statistic",
        ratio_scale=_unit != "fraction",
    )

for _name, _unit in (
    ("direct_offspring_mean", "offspring/agent"),
    ("direct_offspring_median", "offspring/agent"),
    ("proportion_without_offspring_observed", "fraction"),
    ("total_descendants", "agents"),
    ("maximum_generation", "generation"),
    ("active_lineage_count", "lineages"),
    ("extinct_lineage_count", "lineages"),
    ("dominant_lineage_fraction", "fraction"),
    ("shannon_entropy", "nats"),
    ("simpson_diversity", "index"),
    ("effective_lineages_shannon", "lineages"),
    ("effective_lineages_simpson", "lineages"),
    ("mutation_effective_total", "parameters"),
    ("mean_effective_mutations_per_birth", "parameters/birth"),
):
    _register(
        _name,
        _name.replace("_", " "),
        _unit,
        "PR-44 genealogy",
        "full horizon or terminal census",
        "verified founder census and events",
        ratio_scale=_unit not in {"fraction", "nats", "index", "generation"},
    )

GENETIC_FIELDS = frozenset(
    {
        "genetic_parameter_variance",
        "pairwise_rms_distance_per_parameter",
        "within_lineage_variance",
        "between_lineage_variance",
        "founder_genome_divergence",
    }
)
for _name in sorted(GENETIC_FIELDS):
    _register(
        _name,
        _name.replace("_", " "),
        "parameter²" if "variance" in _name else "parameter",
        "PR-44 genetic diversity",
        "mean RMS across retained lineage representatives"
        if _name == "founder_genome_divergence"
        else "terminal live population",
        "terminal checkpoint, exact final sample, or verified retained genomes as applicable",
    )

for _name in ("deaths_by_cause", "death_fraction_by_cause"):
    _register(
        _name,
        _name.replace("_", " "),
        "events" if _name == "deaths_by_cause" else "fraction",
        "PR-43 mortality",
        "full horizon by cause",
        "verified deaths",
        ratio_scale=_name == "deaths_by_cause",
    )
