"""Immutable scientific configuration consumed by the compiled core."""

import equinox as eqx
import jax


class WorldCoreConfig(eqx.Module):
    """World parameters used by compiled core functions."""

    width: int
    height: int
    boundary_mode: str
    resource_distribution: str
    resource_capacity: jax.Array
    initial_resource_mean: jax.Array
    resource_patch_count: int
    resource_patch_radius: jax.Array
    resource_patch_contrast: jax.Array
    environment_initial_value: jax.Array
    regeneration_rate: jax.Array
    environment_calendar: "EnvironmentCalendarCoreConfig"


class EnvironmentCalendarCoreConfig(eqx.Module):
    """Fixed-length environmental calendar consumed by compiled world updates."""

    phase_count: int = eqx.field(static=True)
    start_steps: jax.Array
    end_steps: jax.Array
    regeneration_multipliers: jax.Array
    environment_values: jax.Array


class PopulationCoreConfig(eqx.Module):
    """Population parameters used by compiled core functions."""

    initial_agents: jax.Array
    max_agents: int
    max_births_per_step: int
    placement: str
    allow_multiple_agents_per_cell: bool


class PolicyCoreConfig(eqx.Module):
    """Fixed policy topology and schema selectors."""

    action_schema_version: str = eqx.field(static=True)
    schema_version: int = eqx.field(static=True)
    schema_digest: str = eqx.field(static=True)
    input_size: int = eqx.field(static=True)
    hidden_size: int = eqx.field(static=True)
    output_size: int = eqx.field(static=True)
    activation: str = eqx.field(static=True)
    use_bias: bool = eqx.field(static=True)
    action_selection_schema_version: int = eqx.field(static=True)
    action_selection_schema_digest: str = eqx.field(static=True)


class ObservationsCoreConfig(eqx.Module):
    """Static, hashable local observation contract."""

    schema_version: int = eqx.field(static=True)
    schema_size: int = eqx.field(static=True)
    schema_digest: str = eqx.field(static=True)
    perception_radius: int = eqx.field(static=True)


class GenomeCoreConfig(eqx.Module):
    """Static, hashable neural-genome contract."""

    schema_version: int = eqx.field(static=True)
    schema_digest: str = eqx.field(static=True)
    initialization_name: str = eqx.field(static=True)
    initialization_version: int = eqx.field(static=True)
    parameter_count: int = eqx.field(static=True)


class EnergyCoreConfig(eqx.Module):
    """Dynamic energy economy parameters."""

    initial_energy: jax.Array
    max_energy: jax.Array
    death_threshold: jax.Array
    basal_cost: jax.Array
    movement_cost: jax.Array
    feeding_cost: jax.Array
    feeding_conversion: jax.Array
    feeding_max_resource_intake: jax.Array
    reproduction_threshold: jax.Array
    reproduction_cost: jax.Array
    offspring_initial_energy: jax.Array
    failed_action_cost: jax.Array


class EvolutionCoreConfig(eqx.Module):
    """Dynamic age and mutation parameters."""

    min_reproduction_age: jax.Array
    max_age: jax.Array
    weight_mutation_rate: jax.Array
    weight_mutation_sigma: jax.Array
    weight_abs_limit: jax.Array
    bias_mutation_rate: jax.Array
    bias_mutation_sigma: jax.Array
    bias_abs_limit: jax.Array


class RuntimeCoreConfig(eqx.Module):
    """Static output and chunk controls read at the compiled boundary."""

    chunk_size: int
    record_stride: int
    snapshot_stride: int | None


class CoreConfig(eqx.Module):
    """JAX-compatible projection of configuration needed by the core."""

    world: WorldCoreConfig
    population: PopulationCoreConfig
    policy: PolicyCoreConfig
    observations: ObservationsCoreConfig
    genome: GenomeCoreConfig
    energy: EnergyCoreConfig
    evolution: EvolutionCoreConfig
    runtime: RuntimeCoreConfig
