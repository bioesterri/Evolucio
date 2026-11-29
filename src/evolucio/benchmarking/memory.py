"""Logical array budgets derived from the compiled output and state contracts."""

from dataclasses import dataclass, fields
from functools import lru_cache
from math import ceil, isfinite, prod
from typing import Protocol, cast

import jax
import numpy as np

from evolucio.config.models import ExperimentConfig
from evolucio.core.codes import DEATH_CAUSE_COUNT
from evolucio.core.dtypes import COUNT_DTYPE, MASK_DTYPE, REAL_DTYPE, STEP_DTYPE
from evolucio.core.evolution.genealogy import BirthEventBatch
from evolucio.core.ids import create_id_counters
from evolucio.core.metrics import StepMetrics, create_empty_metrics_accumulator
from evolucio.core.metrics.events import DeathEventBuffer
from evolucio.core.policy.schema import POLICY_PARAMETER_SPECS
from evolucio.core.population import create_empty_population
from evolucio.core.rng import create_rng_state
from evolucio.core.state import WorldState
from evolucio.core.viability.death import DeathRecordBatch
from evolucio.host.dto import PopulationSnapshotDTO

WORD_BYTES = np.dtype(COUNT_DTYPE).itemsize
MASK_BYTES = np.dtype(MASK_DTYPE).itemsize


class ArrayLayout(Protocol):
    shape: tuple[int, ...]
    dtype: np.dtype[np.generic]


def array_bytes(tree: object) -> int:
    """Sum logical bytes, including typed PRNG key storage."""
    leaves = cast(list[ArrayLayout], jax.tree.leaves(tree))
    return sum(prod(leaf.shape) * leaf.dtype.itemsize for leaf in leaves)


@lru_cache(maxsize=32)
def _population_bytes(capacity: int) -> int:
    return array_bytes(jax.eval_shape(lambda: create_empty_population(capacity)))  # pyright: ignore[reportUnknownMemberType]


@dataclass(frozen=True)
class Payload:
    world_state_bytes: int
    population_state_bytes: int
    genome_batch_bytes: int
    rng_and_counters_bytes: int
    accumulator_bytes: int
    chunk_metrics_bytes: int
    chunk_events_bytes: int
    host_telemetry_bytes: int
    untimed_audit_host_telemetry_bytes: int
    snapshot_bytes: int
    checkpoint_payload_bytes: int
    device_payload_bytes: int
    host_payload_bytes: int
    largest_known_pairwise_mask_bytes: int


def estimate_payload(
    config: ExperimentConfig,
    chunk_steps: int,
    *,
    transfer: bool,
    snapshot: bool,
    checkpoint: bool,
    audit: bool = False,
) -> Payload:
    if type(chunk_steps) is not int or chunk_steps < 1:
        raise ValueError("chunk_steps must be a positive integer")
    capacity = config.population.max_agents
    world = (
        config.world.width
        * config.world.height
        * len(fields(WorldState))
        * np.dtype(REAL_DTYPE).itemsize
    )
    population = _population_bytes(capacity)
    genomes = capacity * sum(
        prod(p.shape) * np.dtype(p.dtype).itemsize for p in POLICY_PARAMETER_SPECS
    )
    rng_ids = array_bytes(jax.eval_shape(lambda: (create_rng_state(0), create_id_counters())))  # pyright: ignore[reportUnknownMemberType]
    accumulator = array_bytes(jax.eval_shape(create_empty_metrics_accumulator))  # pyright: ignore[reportUnknownMemberType]
    metrics = chunk_steps * (len(fields(StepMetrics)) - 1 + DEATH_CAUSE_COUNT) * WORD_BYTES
    # Each record has a bool and a two-coordinate position. Death buffers add a phase
    # per slot and scalar count/overflow leaves after compacting both action phases.
    birth_slot = (len(fields(BirthEventBatch)) - 1 + 1) * WORD_BYTES + MASK_BYTES
    death_slot = (len(fields(DeathRecordBatch)) - 1 + 1) * WORD_BYTES + MASK_BYTES
    if len(fields(DeathEventBuffer)) != 4:
        raise RuntimeError("benchmark estimator requires review for the current output layout")
    events = chunk_steps * (
        capacity * (birth_slot + death_slot + WORD_BYTES) + WORD_BYTES + MASK_BYTES
    )
    state = np.dtype(STEP_DTYPE).itemsize + world + population + genomes + rng_ids
    telemetry = metrics + events if transfer else 0
    audit_telemetry = metrics + events if audit else 0
    # Zarr snapshots store world planes and one row per live slot. Budget full occupancy.
    snapshot_size = (
        world + capacity * (len(fields(PopulationSnapshotDTO)) - 2 + 1) * WORD_BYTES
        if snapshot
        else 0
    )
    checkpoint_size = state + accumulator if checkpoint else 0
    pairwise_mask = capacity**2 * MASK_BYTES
    return Payload(
        world,
        population,
        genomes,
        rng_ids,
        accumulator,
        metrics,
        events,
        telemetry,
        audit_telemetry,
        snapshot_size,
        checkpoint_size,
        2 * (state + accumulator) + metrics + events,
        max(telemetry, audit_telemetry) + snapshot_size + checkpoint_size,
        pairwise_mask,
    )


@dataclass(frozen=True)
class MemoryBudget:
    max_host_bytes: int | None = None
    max_device_bytes: int | None = None
    max_estimated_payload_bytes: int | None = None
    max_chunk_steps: int | None = None
    safety_margin: float = 0.0

    def __post_init__(self) -> None:
        for limit in (
            self.max_host_bytes,
            self.max_device_bytes,
            self.max_estimated_payload_bytes,
            self.max_chunk_steps,
        ):
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError("memory budget limits must be positive integers")
        if not isfinite(self.safety_margin) or not 0 <= self.safety_margin < 1:
            raise ValueError("safety_margin must be in [0, 1)")

    def check(
        self,
        payload: Payload,
        chunk_steps: int,
        host_rss: int | None = None,
        *,
        cpu: bool = False,
    ) -> None:
        device = max(payload.device_payload_bytes, payload.largest_known_pairwise_mask_bytes)
        host_payload = (
            max(payload.host_payload_bytes, device) if cpu else payload.host_payload_bytes
        )
        for label, value, limit in (
            ("host bytes", (host_rss or 0) + host_payload, self.max_host_bytes),
            ("device bytes", device, self.max_device_bytes),
            (
                "logical payload bytes",
                payload.device_payload_bytes + payload.host_payload_bytes,
                self.max_estimated_payload_bytes,
            ),
            ("chunk steps", chunk_steps, self.max_chunk_steps),
        ):
            self._check_limit(label, value, limit, reserve=label != "chunk steps")

    def check_executable(self, estimated_bytes: int, *, cpu: bool, host_rss: int) -> None:
        self._check_limit("compiled device bytes", estimated_bytes, self.max_device_bytes)
        if cpu:
            self._check_limit(
                "compiled host bytes", host_rss + estimated_bytes, self.max_host_bytes
            )

    def _check_limit(
        self,
        label: str,
        value: int,
        limit: int | None,
        *,
        reserve: bool = True,
    ) -> None:
        required = ceil(value / (1 - self.safety_margin)) if reserve else value
        if limit is not None and required > limit:
            raise ValueError(f"Memory budget exceeded for {label}: {required} > {limit}")
