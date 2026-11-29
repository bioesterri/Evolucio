"""Verify and materialize only the committed telemetry prefix."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile

import jax
import polars as pl

from evolucio.persistence.genomes import (
    GenomeHighlightReason,
    read_genome_index,
    read_genome_leaves,
)
from evolucio.persistence.local.artifacts import artifact_path, sha256_file
from evolucio.persistence.parquet.history import prefix_frames as prefix_frames
from evolucio.persistence.parquet.index import DatasetIndex
from evolucio.persistence.parquet.lifecycle import FOUNDER_SCHEMA, FOUNDERS_PATH
from evolucio.persistence.parquet.schemas import SCHEMAS

from .errors import HistoryIntegrityError

if TYPE_CHECKING:
    from evolucio.persistence.local.manifest import RunManifest
    from evolucio.persistence.parquet.writer import ParquetRunConsumer
    from evolucio.persistence.zarr.checkpoint import CheckpointRestore


def verify_history(
    source: Path, manifest: RunManifest, index: DatasetIndex, restored: CheckpointRestore
) -> dict[str, int]:
    founders_path = artifact_path(source, FOUNDERS_PATH)
    record = next((row for row in manifest.artifacts if row.relative_path == FOUNDERS_PATH), None)
    if record is None or sha256_file(founders_path) != record.sha256:
        raise HistoryIntegrityError("founders lack a matching registered artifact")
    founders = pl.read_parquet(founders_path)
    genomes = read_genome_index(source)
    if founders.schema != FOUNDER_SCHEMA or genomes.run_id != manifest.run_id:
        raise HistoryIntegrityError("invalid founder schema or genome index run_id")
    found_genomes: dict[int, tuple[int, int]] = {}
    for genome in genomes.genomes:
        if GenomeHighlightReason.FOUNDER in genome.reasons:
            try:
                read_genome_leaves(source, genome)
            except (OSError, ValueError, BadZipFile, EOFError) as exc:
                raise HistoryIntegrityError(f"invalid founder genome {genome.genome_id}") from exc
            found_genomes[genome.genome_id] = (genome.agent_id, genome.lineage_id)
    if found_genomes != {
        genome: (agent, lineage)
        for agent, genome, lineage in founders.select(
            "agent_id", "genome_id", "lineage_id"
        ).iter_rows()
    }:
        raise HistoryIntegrityError("founder genomes disagree with founder identities")

    identity = ("genome_id", "lineage_id", "generation", "birth_step")
    alive = {
        agent: (genome, lineage, generation, birth_step, -1)
        for agent, genome, lineage, generation, birth_step in founders.select(
            "agent_id", *identity
        ).iter_rows()
    }
    if len(alive) != founders.height:
        raise HistoryIntegrityError("duplicated founder identity")
    seen_agents = set(alive)
    seen_genomes = set(found_genomes)
    counts = dict.fromkeys(SCHEMAS, 0)
    for _, frames in prefix_frames(source, index, restored.state_step):
        for name, frame in frames.items():
            counts[name] += frame.height
        births = frames["births"].partition_by("birth_step", as_dict=True)
        deaths = frames["deaths"].partition_by("death_step", as_dict=True)
        for key in sorted(births.keys() | deaths.keys()):
            if key in deaths:
                for agent, genome, lineage, generation, parent in (
                    deaths[key]
                    .select("agent_id", "genome_id", "lineage_id", "generation", "parent_id")
                    .iter_rows()
                ):
                    origin = alive.pop(agent, None)
                    if (
                        origin is None
                        or origin[:3] != (genome, lineage, generation)
                        or origin[4] != parent
                    ):
                        raise HistoryIntegrityError("death does not match a living agent")
            if key in births:
                for birth in births[key].iter_rows(named=True):
                    agent, genome = birth["child_agent_id"], birth["child_genome_id"]
                    parent = alive.get(birth["parent_agent_id"])
                    if (
                        agent in seen_agents
                        or genome in seen_genomes
                        or parent is None
                        or parent[:3]
                        != (birth["parent_genome_id"], birth["lineage_id"], birth["generation"] - 1)
                        or (parent[3] >= birth["birth_step"] and parent[2] != 0)
                    ):
                        raise HistoryIntegrityError("invalid or duplicate birth identity")
                    alive[agent] = (
                        genome,
                        birth["lineage_id"],
                        birth["generation"],
                        birth["birth_step"],
                        birth["parent_agent_id"],
                    )
                    seen_agents.add(agent)
                    seen_genomes.add(genome)

    population = jax.device_get(restored.state.population)
    mask = population.alive
    if alive != dict(
        zip(
            population.agent_id[mask].tolist(),
            zip(
                *(getattr(population, name)[mask].tolist() for name in (*identity, "parent_id")),
                strict=True,
            ),
            strict=True,
        )
    ):
        raise HistoryIntegrityError("checkpoint population disagrees with the committed history")
    acc = jax.device_get(restored.accumulator)
    if not bool(acc.count_overflow) and (int(acc.births_total), int(acc.deaths_total)) != (
        counts["births"],
        counts["deaths"],
    ):
        raise HistoryIntegrityError("checkpoint event totals disagree with the committed history")
    ids = jax.device_get(restored.state.ids)
    if (
        seen_agents != set(range(int(ids.next_agent_id)))
        or seen_genomes != set(range(int(ids.next_genome_id)))
        or {lineage for _, lineage in found_genomes.values()}
        != set(range(int(ids.next_lineage_id)))
    ):
        raise HistoryIntegrityError("checkpoint ID counters disagree with the committed history")
    return counts


def import_history(
    source: Path, index: DatasetIndex, step: int, writer: ParquetRunConsumer
) -> None:
    for chunk, frames in prefix_frames(source, index, step):
        writer.commit_frames(
            chunk.chunk_index,
            chunk.start_step,
            chunk.end_step_exclusive,
            {
                name: frame.with_columns(pl.lit(writer.recorder.run_id).alias("run_id"))
                for name, frame in frames.items()
            },
        )
    writer.imported_chunks = writer.last_chunk + 1
