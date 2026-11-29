"""Fresh-process checks, also executable with only the core dependencies installed."""

import importlib
import importlib.util
import platform
import sys
import tomllib
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
with (ROOT / "pyproject.toml").open("rb") as config_file:
    contracts = tomllib.load(config_file)["tool"]["importlinter"]["contracts"]
forbidden = next(
    rule["forbidden_modules"]
    for rule in contracts
    if rule["source_modules"] == ["evolucio.core", "evolucio.host"]
)
EXTERNAL = {name for name in forbidden if "." not in name}
NON_CORE = set(forbidden) - EXTERNAL
DEVICE = {"jax", "jaxlib", "equinox"}


def matches(name: str, prefixes: set[str]) -> bool:
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes)


class RejectImports(MetaPathFinder):
    def __init__(self, prefixes: set[str]) -> None:
        self.prefixes = prefixes
        self.attempted: set[str] = set()

    def find_spec(
        self, fullname: str, path: list[str] | None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if matches(fullname, self.prefixes):
            self.attempted.add(fullname)
            raise ImportError(f"Forbidden import: {fullname}")
        return None


def guard_side_effects(event: str, args: tuple[object, ...]) -> None:
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen"}:
        raise AssertionError(f"Unexpected service or process activity: {event} {args!r}")


def smoke() -> None:
    import jax
    import jax.numpy as jnp

    from evolucio.config import ExperimentConfig, load_config
    from evolucio.config.compile import compile_config
    from evolucio.core.diagnostics import check_final_state_invariants
    from evolucio.core.metrics import create_empty_metrics_accumulator
    from evolucio.core.simulation import run_chunk, simulation_step_checked
    from evolucio.runtime.initialization import initialize_simulation

    seed = 1729
    params = load_config(ROOT / "tests/fixtures/config/valid_v1.yaml").model_dump()
    params["seed"] = seed
    params["world"].update(width=6, height=6, resource_distribution="uniform")
    params["population"].update(initial_agents=3, max_agents=8, max_births_per_step=2)
    config = compile_config(ExperimentConfig.model_validate(params)).core
    assert not jax.config.jax_disable_jit
    initial = initialize_simulation(config, seed=seed)
    initial_accumulator = create_empty_metrics_accumulator()
    state, accumulator = initial, initial_accumulator
    for step in range(3):
        checked = simulation_step_checked(state=state, accumulator=accumulator, config=config)
        assert checked.initial_invariants.ok
        assert checked.final_invariants.ok
        assert checked.transition_invariants.ok
        assert int(checked.result.metrics.step) == step
        state, accumulator = checked.result.state, checked.result.accumulator

    chunk = run_chunk(state=initial, accumulator=initial_accumulator, config=config, chunk_steps=3)
    assert int(chunk.state.step) == 3
    assert chunk.metrics.step.tolist() == [0, 1, 2]
    for actual, expected in zip(
        jax.tree.leaves((chunk.state, chunk.accumulator)),
        jax.tree.leaves((state, accumulator)),
        strict=True,
    ):
        if jax.dtypes.issubdtype(actual.dtype, jax.dtypes.prng_key):
            assert jnp.array_equal(jax.random.key_data(actual), jax.random.key_data(expected))
        elif jnp.issubdtype(actual.dtype, jnp.inexact):
            assert jnp.allclose(actual, expected, atol=1e-6, rtol=1e-6)
        else:
            assert jnp.array_equal(actual, expected)
    assert check_final_state_invariants(
        state=chunk.state,
        resource_capacity=config.world.resource_capacity,
        death_energy_threshold=config.energy.death_threshold,
        maximum_age=config.evolution.max_age,
        width=config.world.width,
        height=config.world.height,
    ).ok


def main(mode: str) -> None:
    if mode == "tracking":
        # Warm the platform cache used by the MLflow SDK's host metadata probe.
        platform.platform()
    sys.addaudithook(guard_side_effects)
    if mode == "minimal":
        present = {name for name in EXTERNAL if importlib.util.find_spec(name) is not None}
        assert not present, present

    match mode:
        case "root":
            blocked = NON_CORE | EXTERNAL | DEVICE | {"evolucio.host", "evolucio.core"}
            modules = ("evolucio",)
        case "host":
            blocked = NON_CORE | EXTERNAL | DEVICE | {"evolucio.core"}
            modules = (
                "evolucio.host",
                "evolucio.host.run_summary",
                "evolucio.host.analysis_policy",
            )
        case "config":
            blocked = (NON_CORE - {"evolucio.config"}) | EXTERNAL | DEVICE | {"evolucio.core"}
            modules = ("evolucio.config",)
        case "core":
            blocked = NON_CORE | EXTERNAL | {"evolucio.host"}
            modules = ("evolucio.core", "evolucio.core.simulation", "evolucio.core.diagnostics")
        case "smoke" | "minimal":
            blocked = (
                NON_CORE - {"evolucio.host", "evolucio.config", "evolucio.runtime"}
            ) | EXTERNAL
            modules = ()
        case "entrypoints":
            blocked = {
                "matplotlib",
                "mlflow",
                "evolucio.runtime.runner",
                "evolucio.core.simulation.step",
            }
            modules = (
                "evolucio.config",
                "evolucio.cli.main",
                "evolucio.visualization.reports",
                "evolucio.persistence.postgres",
                "evolucio.persistence.zarr",
                "evolucio.analysis",
                "evolucio.recovery",
            )
        case "visualization":
            blocked = {
                "matplotlib",
                "evolucio.runtime.modes",
                "evolucio.runtime.runner",
                "evolucio.experiments.batch",
                "evolucio.tracking",
            }
            modules = ("evolucio.visualization.reports", "evolucio.visualization.comparison")
        case "snapshot":
            blocked = DEVICE | {"evolucio.core", "evolucio.runtime"}
            modules = ("evolucio.persistence.zarr.snapshot",)
        case "tracking":
            blocked = {"matplotlib.pyplot", "evolucio.runtime.runner"}
            modules = ("evolucio.tracking.mlflow",)
        case _:
            raise ValueError(mode)

    guard = RejectImports(blocked)
    assert not any(matches(name, blocked) for name in sys.modules)
    sys.meta_path.insert(0, guard)
    for module in modules:
        importlib.import_module(module)
    if mode in {"smoke", "minimal"}:
        smoke()
    assert not guard.attempted, guard.attempted
    assert not any(matches(name, blocked) for name in sys.modules)
    assert not list(Path.cwd().iterdir()), "Import or execution created working-directory artifacts"


if __name__ == "__main__":
    main(sys.argv[1])
