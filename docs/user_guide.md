# Guia d’usuari

Comença per la [guia ràpida](quickstart.md). Tria una [configuració completa](reference/configuration.md), valida-la i inspecciona l’horitzó amb `run --dry-run`. La llavor del fitxer controla la inicialització i l’atzar del run. Una rèplica és comparable quan manté l’entorn de programari i maquinari i el contracte científic. Conserva sempre la configuració congelada, les versions i els hashes del manifest.

## Execució i recuperació

Els modes `smoke`, `debug`, `experiment` i `benchmark` controlen el diagnòstic i la instrumentació del host. Utilitza `smoke` per a una comprovació curta i `debug` per inspeccionar el flux. `experiment` és el mode habitual. El subgrup `benchmark` separa compilació, motor, transferència i escriptura segons el protocol seleccionat. [Modes](reference/run_modes.md) · [Benchmark](reference/performance_benchmark.md)

El directori de cada run conté manifest, configuració efectiva i artefactes. Parquet conserva mètriques i esdeveniments. Zarr conserva els snapshots i checkpoints sol·licitats. Verifica la integritat amb `artifacts verify` i després el contingut amb `data validate RUN --level scientific`. Un run pot completar el pla amb població zero. Conserva també els runs amb extinció. [Persistència Parquet](reference/parquet_persistence.md) · [Captures](reference/zarr_checkpoints_snapshots.md) · [Validació](reference/persisted_data_validation.md)

Quan s’interromp un run amb un checkpoint publicat, identifica l’origen recuperable:

```bash
evolucio recovery inspect "$RUN"
evolucio recovery resume "$RUN" --latest-recoverable --dry-run
evolucio recovery resume "$RUN" --latest-recoverable
```

La recuperació crea un run derivat amb el seu propi manifest. Verifica la cadena d’origen i el resultat amb les ordres de validació. [Guia de recuperació](reference/run_recovery.md)

## Anàlisi i experiments

`analysis summary`, `analysis energy` i `analysis mortality` descriuen la trajectòria. `analysis lineages`, `analysis generations` i `analysis diversity` estudien el llinatge i la variació genètica disponible. Si el món o l’animació no tenen frames, comprova si el manifest enumera snapshots amb `visualize list-frames`. Els estats intermedis depenen de la cadència de captura. [Anàlisi poblacional](reference/population_energy_mortality_analysis.md) · [Anàlisi genètica](reference/lineage_genetic_diversity_analysis.md) · [Visualització](reference/world_visualization.md)

`batch run` creua casos amb totes les llavors. `experiment execute-design` congela un contrast i registra cada cel·la. `analysis compare` comprova compatibilitat i alinea per llavor abans d’exportar. Si un contrast queda bloquejat, inspecciona el pla, la procedència dels runs i l’informe d’elegibilitat. [Lots](reference/experiment_batches.md) · [Comparació](reference/experimental_comparison.md)

## PostgreSQL i MLflow

Instal·la `uv sync --locked --extra persistence`. Provisiona una base de dades PostgreSQL de proves i proporciona una URL `postgresql+psycopg://` mitjançant `EVOLUCIO_DATABASE_URL`. Configura `MLFLOW_TRACKING_URI` amb un servidor o un SQLite local com `sqlite:////tmp/evolucio-mlflow.db`, i `MLFLOW_ARTIFACT_ROOT` amb una ruta d’escriptura. Amb els serveis configurats:

```bash
e() { uv run --no-sync evolucio "$@"; }
ROOT=$(mktemp -d)
e db upgrade
e mlflow status
EXPERIMENT=$(e experiment create --name 'PR-51 integration')
e run examples/reference/configs/baseline.json --steps 8 --chunk-steps 8 --checkpoint-on-completion --snapshot-on-completion --experiment-id "$EXPERIMENT" --mlflow --output-root "$ROOT"
RUN=$(find "$ROOT" -mindepth 1 -maxdepth 1 -type d -print)
e db verify-run "$RUN"
e mlflow verify "$RUN"
e data validate "$RUN" --level scientific
```

Consulta els [diagnòstics PostgreSQL](reference/postgresql_registry.md) i [MLflow](reference/mlflow_tracking.md) quan la connexió o la reconciliació fallin.

## Memòria i diagnòstic

`evolucio benchmark estimate FITXER --chunk-steps 8` estima els buffers abans de compilar. Limita la mida del món, la capacitat o el chunk si el pressupost computacional ho exigeix. Canviar la capacitat o les dimensions crea un cas científic nou. Si el backend falla abans de començar, comprova els dispositius JAX i repeteix smoke amb `JAX_PLATFORMS=cpu`. Si l’RSS supera el pressupost, consulta el component que domina i mesura en un procés separat. [Guia de rendiment](reference/performance_benchmark.md)
