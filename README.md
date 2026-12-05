# Projecte Evolució

Projecte de vida artificial per estudiar com canvien poblacions d’agents en un món 2D amb recursos limitats. L’energia, la mortalitat, la reproducció asexual i la mutació heretable generen trajectòries que es poden inspeccionar i comparar entre llavors.

El motor JAX executa la dinàmica del món. El runtime del host valida la configuració, executa passos en blocs i escriu resultats Parquet i captures Zarr. L’anàlisi, la visualització, PostgreSQL i MLflow operen sobre aquesta capa. [Arquitectura general](docs/arquitectura-general.md) · [Contractes d’arquitectura](docs/reference/architecture_boundaries.md)

## Instal·lació i primer run

Per iniciar la simulació de 48 passos amb un doble clic des de Windows, segueix la [guia del llançador en català](docs/windows.md).

Cal Python 3.12 i [uv](https://docs.astral.sh/uv/). El procediment verificat utilitza Bash, Linux x86-64 i el backend CPU. La instal·lació local mínima és `uv sync --locked --no-default-groups`. JAX, Equinox, Pydantic, PyYAML, Typer, Polars i Zarr són dependències del paquet. L’extra `visualization` afegeix Matplotlib i Pillow, `analysis` proporciona PyArrow per a fluxos que el necessitin, `persistence` inclou les integracions PostgreSQL i MLflow, i `benchmark` afegeix psutil.

Des d’una còpia del repositori, instal·la i executa smoke.

```bash
uv sync --locked --no-default-groups --extra visualization --extra benchmark
export JAX_PLATFORMS=cpu
uv run --no-sync evolucio config validate examples/reference/configs/smoke.json
uv run --no-sync evolucio run examples/reference/configs/smoke.json --steps 4 --chunk-steps 2 --snapshot-every 2 --snapshot-on-completion
```

La CLI imprimeix `run_dir` i crea un directori per UUID a `runs/`. [Guia ràpida](docs/quickstart.md)

Per provar una GPU, cal un backend JAX compatible amb el dispositiu i els drivers. Consulta la [instal·lació de JAX](https://docs.jax.dev/en/latest/installation.html), deixa que JAX detecti l’accelerador i comprova el backend efectiu. La v0.1 s’ha verificat amb CPU de Linux. Windows natiu i GPU queden pendents de verificació.

## Integracions i desenvolupament

Instal·la l’extra `persistence` i configura `EVOLUCIO_DATABASE_URL` i `MLFLOW_TRACKING_URI` quan vulguis registrar un run en serveis. El flux local de la guia ràpida funciona directament des del disc. [Guia d’usuari](docs/user_guide.md) · [Registre PostgreSQL](docs/reference/postgresql_registry.md) · [Seguiment MLflow](docs/reference/mlflow_tracking.md)

Per desenvolupar, executa `uv sync --group dev --extra persistence --extra visualization --extra benchmark` i `uv run --no-sync pytest`. Les proves de serveis requereixen un PostgreSQL de proves dedicat i `EVOLUCIO_TEST_DATABASE_URL`. La CI comprova els contractes d’importació, la bateria funcional, la cobertura mínima del 90 % i la construcció del paquet. [Contribució](CONTRIBUTING.md) · [Informe v0.1.0](docs/releases/v0.1.0.md)

## Referències

- [Arquitectura tècnica](docs/architecture/projecte_evolucio_arquitectura_tecnica_sistema_v1_0.md) i [roadmap](docs/roadmap/projecte_evolucio_llista_pr_prototip_v1_0.md)
- [Configuracions de referència](docs/reference/configuration.md)
- [CLI](docs/reference/cli.md)
- [Guia metodològica](docs/scientific_workflow.md)
- [Benchmark i memòria](docs/reference/performance_benchmark.md)
- [Canvis](CHANGELOG.md) i [limitacions conegudes](docs/releases/known_limitations.md)
