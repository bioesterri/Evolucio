"""Independent numeric oracles for the integrated motor."""

from collections.abc import Callable

import jax
import numpy as np
import pytest

from evolucio.core.codes import ActionCode, DeathCauseCode
from evolucio.core.config import CoreConfig
from evolucio.core.metrics import DeathPhaseCode, create_empty_metrics_accumulator
from evolucio.core.observations import build_observations
from evolucio.core.policy import infer_policy_scores, select_actions_deterministically
from evolucio.core.simulation import SimulationStepResult, run_chunk
from evolucio.core.state import SimulationState
from evolucio.runtime.initialization import initialize_simulation
from evolucio.runtime.snapshot import simulation_state_to_snapshot
from tests.e2e.conftest import SEED, Founder, controlled_case
from tests.regression.helpers import FLOAT32_ATOL, FLOAT32_RTOL, assert_pytree_equivalent

pytestmark = pytest.mark.functional_e2e
type Trajectory = Callable[[SimulationState, CoreConfig, int], list[SimulationStepResult]]


def test_e01_starvation(trajectory: Trajectory) -> None:
    state, config = controlled_case((Founder((0, 0), energy=2.5, age=0),))
    first, second, third, fourth = trajectory(state, config, 4)
    assert [float(r.state.population.energy[0]) for r in (first, second)] == [1.5, 0.5]
    assert [int(r.state.population.age[0]) for r in (first, second)] == [1, 2]
    death = third.events.deaths
    assert int(death.count) == 1
    assert death.records.agent_id[death.records.died].tolist() == [0]
    assert death.records.age[death.records.died].tolist() == [3]
    assert death.records.cause[death.records.died].tolist() == [DeathCauseCode.ENERGY_DEPLETION]
    assert death.phase[death.records.died].tolist() == [DeathPhaseCode.PRE_ACTION]
    assert [int(r.metrics.alive_count) for r in (first, second, third, fourth)] == [1, 1, 0, 0]
    assert int(fourth.accumulator.deaths_total) == 1
    assert float(fourth.metrics.basal_energy_cost) == 0
    assert (
        int(
            fourth.metrics.feeding_success_count
            + fourth.metrics.movement_success_count
            + fourth.metrics.birth_count
        )
        == 0
    )


def test_e02_feeding_at_cap_then_empty(trajectory: Trajectory) -> None:
    state, config = controlled_case(
        (Founder((0, 0), ActionCode.EAT, 11.5),), resources=((0, 0, 2.5),)
    )
    capped, depleted, empty = trajectory(state, config, 3)
    # Consumed resource, energy gained, feeding cost, final energy, feeds, remaining resource.
    for output, expected in (
        (capped, (1.5, 1.5, 0.5, 11.5, 1, 1)),
        (depleted, (1, 1, 0.5, 11, 1, 0)),
        (empty, (0, 0, 0, 10, 0, 0)),
    ):
        m = output.metrics
        assert (
            float(m.resource_consumed),
            float(m.feeding_energy_gained),
            float(m.feeding_energy_cost),
            float(m.total_energy_alive),
            int(m.feeding_success_count),
            float(m.total_resources),
        ) == expected
        assert float(m.basal_energy_cost) == 1
        assert float(output.state.population.energy[0]) == expected[3]
        assert float(output.state.world.resources[0, 0]) == expected[5]
    assert 11.5 - 1 + float(capped.metrics.feeding_energy_gained) == 12


def test_e03_blocked_and_valid_movement(trajectory: Trajectory) -> None:
    state, config = controlled_case(
        (
            Founder((0, 0), ActionCode.MOVE_WEST),
            Founder((1, 2), ActionCode.MOVE_EAST),
        )
    )
    scores = infer_policy_scores(state.genomes, build_observations(state, config))
    proposed = select_actions_deterministically(scores, state.population.alive).proposed_actions
    assert proposed[:2].tolist() == [ActionCode.MOVE_WEST, ActionCode.MOVE_EAST]
    (step,) = trajectory(state, config, 1)
    assert step.state.population.position[:2].tolist() == [[0, 0], [2, 2]]
    assert step.state.population.energy[:2].tolist() == [10, 9.5]
    assert step.state.world.occupancy.tolist() == [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]]
    assert int(step.metrics.movement_success_count) == 1
    assert float(step.metrics.movement_energy_cost) == 0.5


@pytest.mark.parametrize(
    ("label", "evolution", "changed"),
    [
        pytest.param("inherit", {}, False, id="E04-E06"),
        pytest.param(
            "mutation",
            {"weight_mutation_rate": 1, "bias_mutation_rate": 1},
            True,
            id="E07-effective",
        ),
        pytest.param(
            "zero-sigma",
            {
                "weight_mutation_rate": 1,
                "bias_mutation_rate": 1,
                "weight_mutation_sigma": 0,
                "bias_mutation_sigma": 0,
            },
            False,
            id="E07-selected-only",
        ),
    ],
)
def test_birth_and_mutation(
    trajectory: Trajectory,
    label: str,
    evolution: dict[str, float],
    changed: bool,
) -> None:
    state, config = controlled_case((Founder((0, 0), ActionCode.REPRODUCE),), evolution=evolution)
    (step,) = trajectory(state, config, 1)
    birth = step.events.births
    child = int(np.flatnonzero(np.asarray(birth.born)).item())
    p = step.state.population
    assert int(step.metrics.birth_count) == int(step.metrics.reproduction_success_count) == 1
    assert float(step.metrics.reproduction_energy_cost) == 5
    assert (
        int(p.agent_id[child]),
        int(p.genome_id[child]),
        int(p.parent_id[child]),
        int(p.lineage_id[child]),
        int(p.generation[child]),
        int(p.age[child]),
    ) == (1, 1, 0, 0, 1, 0)
    assert p.position[child].tolist() in ([0, 1], [1, 0])
    assert (int(p.birth_step[child]), float(p.energy[child]), float(p.energy[0])) == (0, 2, 5)
    assert (
        int(birth.parent_agent_id[child]),
        int(birth.child_agent_id[child]),
        int(birth.parent_genome_id[child]),
        int(birth.child_genome_id[child]),
        int(birth.lineage_id[child]),
        int(birth.generation[child]),
    ) == (0, 1, 0, 1, 0, 1)
    assert (
        float(birth.parent_energy_before[child]),
        float(birth.parent_energy_after[child]),
        float(birth.child_initial_energy[child]),
    ) == (10, 5, 2)
    assert float(step.metrics.basal_energy_cost) == 1
    assert int(step.state.ids.next_agent_id) == int(step.state.ids.next_genome_id) == 2
    assert int(step.state.ids.next_lineage_id) == 1
    deltas = []
    for index, (before, after) in enumerate(
        zip(jax.tree.leaves(state.genomes), jax.tree.leaves(step.state.genomes), strict=True)
    ):
        np.testing.assert_array_equal(after[0], before[0])
        deltas.append(np.abs(np.asarray(after[child] - before[0])).ravel())
        limit = (
            config.evolution.weight_abs_limit
            if index in (0, 2)
            else config.evolution.bias_abs_limit
        )
        assert bool((np.abs(np.asarray(after[child])) <= float(limit)).all())
    delta = np.concatenate(deltas)
    assert int(birth.mutation_selected_count[child]) == (0 if label == "inherit" else delta.size)
    assert int(birth.mutation_effective_count[child]) == np.count_nonzero(delta)
    assert bool(np.any(delta)) is changed
    assert float(birth.mutation_sum_abs_delta[child]) == pytest.approx(
        float(delta.sum()), rel=FLOAT32_RTOL, abs=FLOAT32_ATOL
    )
    assert float(birth.mutation_max_abs_delta[child]) == float(delta.max())


@pytest.mark.parametrize("reason", ["energy", "age", "suicidal", "capacity", "position"])
def test_e05_reproduction_is_atomic(trajectory: Trajectory, reason: str) -> None:
    parent = Founder(
        (0, 0),
        ActionCode.REPRODUCE,
        energy=7 if reason == "energy" else 11,
        age=0 if reason == "age" else 2,
    )
    others = {
        "capacity": tuple(
            Founder((x, y)) for x, y in ((2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 2))
        ),
        "position": (Founder((0, 1)), Founder((1, 0))),
    }
    state, config = controlled_case(
        (parent, *others.get(reason, ())),
        energy={"reproduction_cost": 10} if reason == "suicidal" else None,
    )
    (step,) = trajectory(state, config, 1)
    assert not bool(step.events.births.born.any())
    assert int(step.metrics.birth_count) == int(step.metrics.death_count) == 0
    assert float(step.metrics.reproduction_energy_cost) == 0
    assert float(step.state.population.energy[0]) == parent.energy - 1
    assert int(step.metrics.birth_rejected_capacity) == int(reason == "capacity")
    assert_pytree_equivalent(step.state.ids, state.ids)
    np.testing.assert_array_equal(step.state.world.occupancy, state.world.occupancy)
    np.testing.assert_array_equal(step.state.population.position, state.population.position)


def test_e08_age_death(trajectory: Trajectory) -> None:
    state, config = controlled_case(
        (Founder((0, 0), ActionCode.EAT, age=3),),
        resources=((0, 0, 2),),
        evolution={"max_age": 5},
    )
    alive, dead, after = trajectory(state, config, 3)
    assert int(alive.state.population.age[0]) == 4
    assert int(alive.metrics.feeding_success_count) == 1
    deaths = dead.events.deaths.records
    assert deaths.agent_id[deaths.died].tolist() == [0]
    assert deaths.cause[deaths.died].tolist() == [DeathCauseCode.MAX_AGE]
    assert deaths.age[deaths.died].tolist() == [5]
    assert float(deaths.energy[deaths.died].item()) == 10.5
    assert int(after.accumulator.deaths_total) == 1
    assert not bool(after.state.population.alive.any())
    assert int(dead.metrics.feeding_success_count + after.metrics.feeding_success_count) == 0


def mixed_case(*, mutate: bool = False) -> tuple[SimulationState, CoreConfig]:
    return controlled_case(
        (
            Founder((0, 0), ActionCode.EAT, energy=5),
            Founder((3, 2), ActionCode.REPRODUCE),
            Founder((1, 1), energy=0.5),
        ),
        resources=((0, 0, 2),),
        world_overrides={"regeneration_rate": 0.25},
        evolution={"weight_mutation_rate": 1, "bias_mutation_rate": 1} if mutate else None,
    )


def test_e09_population_energy_and_resources(trajectory: Trajectory) -> None:
    state, config = mixed_case()
    history = trajectory(state, config, 3)
    # Population, births, deaths, gross birth cost, signed death energy, live energy,
    # resource consumed, resources remaining, active lineages, live IDs.
    expected = [
        (3, 1, 1, 5, -0.5, 12.5, 2, 0, 2, [0, 1, 3]),
        (3, 0, 0, 0, 0, 10, 1, 11, 2, [0, 1, 3]),
        (2, 0, 1, 0, 0, 7.5, 1, 19.25, 2, [0, 1]),
    ]
    individual_energies = [{0: 5.5, 1: 5, 3: 2}, {0: 5, 1: 4, 3: 1}, {0: 4.5, 1: 3}]
    previous_energy = 16.5
    for output, row, expected_energies in zip(history, expected, individual_energies, strict=True):
        m = output.metrics
        assert (
            tuple(
                float(v)
                for v in (
                    m.alive_count,
                    m.birth_count,
                    m.death_count,
                    m.reproduction_energy_cost,
                    m.death_energy_removed,
                    m.total_energy_alive,
                    m.resource_consumed,
                    m.total_resources,
                    m.active_lineage_count,
                )
            )
            == row[:-1]
        )
        p = output.state.population
        assert sorted(p.agent_id[p.alive].tolist()) == row[-1]
        assert (
            dict(zip(p.agent_id[p.alive].tolist(), p.energy[p.alive].tolist(), strict=True))
            == expected_energies
        )
        expected_energy = (
            previous_energy
            - float(m.basal_energy_cost)
            + float(m.feeding_energy_gained)
            - float(m.feeding_energy_cost)
            - float(m.reproduction_energy_cost)
            + int(m.birth_count) * 2
            - float(m.death_energy_removed)
        )
        assert float(m.total_energy_alive) == expected_energy
        previous_energy = expected_energy
    deaths = [step.events.deaths.records for step in history]
    assert [records.agent_id[records.died].tolist() for records in deaths] == [[2], [], [3]]
    birth = history[0].events.births
    assert birth.child_agent_id[birth.born].tolist() == [3]
    assert birth.parent_agent_id[birth.born].tolist() == [1]
    assert birth.lineage_id[birth.born].tolist() == [1]
    assert birth.generation[birth.born].tolist() == [1]
    a = history[-1].accumulator
    assert (
        int(a.births_total),
        int(a.deaths_total),
        float(a.resource_consumed_total),
        float(a.basal_energy_cost_total),
        float(a.energy_alive_sum),
    ) == (1, 2, 4, 9, 30)


def test_e09_chunk_partition_with_nontrivial_events(trajectory: Trajectory) -> None:
    state, config = mixed_case(mutate=True)
    expected = trajectory(state, config, 3)
    for partition in ((1, 1, 1), (2, 1)):
        current, accumulator = state, create_empty_metrics_accumulator()
        chunks = []
        for length in partition:
            chunk = run_chunk(
                state=current,
                config=config,
                accumulator=accumulator,
                chunk_steps=length,
            )
            current, accumulator = chunk.state, chunk.accumulator
            chunks.append(chunk)
        assert_pytree_equivalent(current, expected[-1].state)
        assert_pytree_equivalent(accumulator, expected[-1].accumulator)
        for name in ("metrics", "events"):
            observed = jax.tree.map(
                lambda *xs: np.concatenate(xs), *(getattr(chunk, name) for chunk in chunks)
            )
            reference = jax.tree.map(
                lambda *xs: np.stack(xs), *(getattr(step, name) for step in expected)
            )
            assert_pytree_equivalent(observed, reference)
        assert int(accumulator.births_total) > 0
        assert int(accumulator.deaths_total) > 0
        assert sum(int(chunk.events.births.mutation_effective_count.sum()) for chunk in chunks) > 0


def test_e10_independent_production_initializations(trajectory: Trajectory) -> None:
    _, config = mixed_case(mutate=True)
    left = initialize_simulation(config, seed=SEED)
    right = initialize_simulation(config, seed=SEED)
    assert int(left.step) == 0
    assert sorted(left.population.agent_id[left.population.alive].tolist()) == [0, 1, 2]
    assert_pytree_equivalent(left, right)
    for first, second in zip(
        trajectory(left, config, 3), trajectory(right, config, 3), strict=True
    ):
        assert_pytree_equivalent(first, second)


def test_e11_contested_resources_movement_and_birth(trajectory: Trajectory) -> None:
    state, config = controlled_case(
        (
            Founder((0, 0), ActionCode.EAT, energy=5),
            Founder((0, 0), ActionCode.EAT, energy=12),
            Founder((0, 2), ActionCode.MOVE_EAST),
            Founder((2, 2), ActionCode.MOVE_WEST),
        ),
        resources=((0, 0, 1.5),),
    )
    (step,) = trajectory(state, config, 1)
    assert float(step.metrics.resource_consumed) == 1.5
    assert float(step.state.world.resources[0, 0]) == 0
    assert step.state.population.energy[:2].tolist() == [4.5, 11]
    assert int(step.metrics.movement_success_count) == 1
    assert step.state.population.position[2:4].tolist() in ([[1, 2], [2, 2]], [[0, 2], [1, 2]])
    assert int(step.state.world.occupancy[2, 1]) == 1
    state, config = controlled_case(
        (
            Founder((0, 0), ActionCode.REPRODUCE),
            Founder((2, 0), ActionCode.REPRODUCE),
            Founder((0, 1)),
            Founder((2, 1)),
            Founder((3, 0)),
        )
    )
    (step,) = trajectory(state, config, 1)
    births = step.events.births
    assert int(step.metrics.birth_count) == 1
    assert births.birth_position[births.born].tolist() == [[1, 0]]
    assert sorted(step.state.population.energy[:2].tolist()) == [5, 10]
    assert int(step.state.world.occupancy[0, 1]) == 1


def test_e12_environment_before_during_and_after_phase(trajectory: Trajectory) -> None:
    state, config = controlled_case(
        (Founder((0, 0)),),
        world_overrides={
            "regeneration_rate": 0.25,
            "environment_schedule": [
                {
                    "start_step": 1,
                    "end_step": 2,
                    "regeneration_multiplier": 0.5,
                    "stress_level": 0.75,
                }
            ],
        },
    )
    history = trajectory(state, config, 3)
    assert [float(r.metrics.mean_environment) for r in history] == [0, 0.75, 0]
    assert [float(r.metrics.total_resources) for r in history] == [0, 6, 16.5]
    assert [float(r.metrics.total_energy_alive) for r in history] == [10, 9, 8]
    for step, result in enumerate(history, 1):
        snapshot = simulation_state_to_snapshot(result.state)
        assert snapshot.state_step == step
        assert np.all(snapshot.world.resources == [0, 0.5, 1.375][step - 1])
        assert np.all(snapshot.world.environment == [0, 0.75, 0][step - 1])
