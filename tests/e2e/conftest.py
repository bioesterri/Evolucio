"""Controlled founders and shared PR-26 checks for functional scenarios."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import pytest

from evolucio.config import ExperimentConfig, load_config
from evolucio.config.compile import compile_config
from evolucio.core.codes import ActionCode
from evolucio.core.config import CoreConfig
from evolucio.core.ids import create_id_counters
from evolucio.core.metrics import create_empty_metrics_accumulator
from evolucio.core.policy import create_empty_genome_batch
from evolucio.core.population import create_empty_population
from evolucio.core.rng import create_rng_state
from evolucio.core.simulation import SimulationStepResult, simulation_step_checked
from evolucio.core.spatial import rebuild_world_occupancy
from evolucio.core.state import SimulationState
from evolucio.core.world import initialize_world

SEED = 1729
WIDTH, HEIGHT, CAPACITY = 4, 3, 8
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/config/valid_v1.yaml"
checked_step = eqx.filter_jit(simulation_step_checked)


@dataclass(frozen=True)
class Founder:
    position: tuple[int, int]
    action: ActionCode = ActionCode.STAY
    energy: float = 11.0
    age: int = 2


def controlled_case(
    founders: tuple[Founder, ...],
    *,
    resources: tuple[tuple[int, int, float], ...] = (),
    energy: dict[str, float] | None = None,
    evolution: dict[str, float] | None = None,
    world_overrides: dict[str, object] | None = None,
) -> tuple[SimulationState, CoreConfig]:
    data = load_config(FIXTURE).model_dump()
    data["seed"] = SEED
    data["world"].update(
        width=WIDTH,
        height=HEIGHT,
        resource_capacity=4.0,
        initial_resource_mean=0.0,
        resource_distribution="uniform",
        regeneration_rate=0.0,
    )
    data["world"].update(world_overrides or {})
    data["population"].update(
        initial_agents=len(founders), max_agents=CAPACITY, max_births_per_step=2
    )
    data["energy"].update(
        initial_energy=5.0,
        max_energy=12.0,
        basal_cost=1.0,
        feeding_cost=0.5,
        movement_cost=0.5,
        reproduction_threshold=8.0,
        reproduction_cost=5.0,
        offspring_initial_energy=2.0,
    )
    data["energy"].update(energy or {})
    data["evolution"].update(
        min_reproduction_age=3, weight_mutation_rate=0.0, bias_mutation_rate=0.0
    )
    data["evolution"].update(evolution or {})
    config = compile_config(ExperimentConfig.model_validate(data)).core
    rng = create_rng_state(SEED)
    world = initialize_world(config.world, rng.key)
    for x, y, resource in resources:
        world = eqx.tree_at(lambda w: w.resources, world, world.resources.at[y, x].set(resource))
    population = create_empty_population(CAPACITY)
    genomes = create_empty_genome_batch(CAPACITY)
    count = len(founders)
    identities = jnp.arange(count, dtype=population.agent_id.dtype)
    population = eqx.tree_at(
        lambda p: (p.alive, p.agent_id, p.genome_id, p.lineage_id, p.position, p.age, p.energy),
        population,
        (
            population.alive.at[:count].set(True),
            population.agent_id.at[:count].set(identities),
            population.genome_id.at[:count].set(identities),
            population.lineage_id.at[:count].set(identities),
            population.position.at[:count].set(jnp.asarray([f.position for f in founders])),
            population.age.at[:count].set(jnp.asarray([f.age for f in founders])),
            population.energy.at[:count].set(jnp.asarray([f.energy for f in founders])),
        ),
    )
    bias = genomes.layer2.bias.at[identities, [int(f.action) for f in founders]].set(2.0)
    genomes = eqx.tree_at(lambda g: g.layer2.bias, genomes, bias)
    world = rebuild_world_occupancy(world, population, width=WIDTH, height=HEIGHT).world
    return SimulationState(
        step=jnp.asarray(0, dtype=population.age.dtype),
        rng=rng,
        ids=create_id_counters(next_agent_id=count, next_genome_id=count, next_lineage_id=count),
        world=world,
        population=population,
        genomes=genomes,
    ), config


@pytest.fixture
def trajectory() -> Callable[[SimulationState, CoreConfig, int], list[SimulationStepResult]]:
    def execute(
        state: SimulationState, config: CoreConfig, steps: int
    ) -> list[SimulationStepResult]:
        history = []
        accumulator = create_empty_metrics_accumulator()
        for step in range(steps):
            checked = checked_step(state=state, accumulator=accumulator, config=config)
            for report in (
                checked.initial_invariants,
                checked.final_invariants,
                checked.transition_invariants,
            ):
                assert bool(report.ok), (step, report)
            result = checked.result
            population = result.state.population
            live_ids = population.agent_id[population.alive].tolist()
            assert len(live_ids) == len(set(live_ids)) == int(result.metrics.alive_count)
            assert int(result.state.world.occupancy.sum()) == len(live_ids)
            assert len(live_ids) == (
                int(state.population.alive.sum())
                + int(result.metrics.birth_count)
                - int(result.metrics.death_count)
            )
            history.append(result)
            state, accumulator = result.state, result.accumulator
        return history

    return execute
