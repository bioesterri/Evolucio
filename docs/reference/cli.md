# CLI de validació i execució

La CLI `evolucio` reutilitza Typer i les API canòniques del projecte. Accepta
configuracions JSON, YAML i YML. Exemples amb la configuració del repositori:

```console
evolucio --help
evolucio --version
evolucio config validate tests/fixtures/config/valid_v1.json
evolucio config inspect tests/fixtures/config/valid_v1.json
evolucio config inspect tests/fixtures/config/valid_v1.json --format json
evolucio run tests/fixtures/config/valid_v1.json --steps 2 --chunk-steps 1
evolucio run tests/fixtures/config/valid_v1.json --steps 10 --chunk-steps 4 --dry-run
```

`config validate` carrega i valida mitjançant `load_config`, congela mitjançant
`freeze_config` i mostra `schema_version`, `config_hash` i el digest canònic de
`CompileSignature`. No inicialitza l'estat ni executa passos.

`config inspect` mostra tots els camps normalitzats, inclosos els valors per defecte,
i `static_compile_contract`, obtingut directament de `build_compile_signature`.
El contracte estàtic identifica els camps que determinen compilació. La configuració
completa conserva els blocs canònics: inclou paràmetres ecològics dinàmics i camps
estàtics; no els reclassifica. El bloc `runtime` conté els paràmetres tècnics del fitxer.
L'ordre és determinista i `--format json` permet redirecció sense text addicional.

`run` requereix `--steps` explícit. `--chunk-steps` reutilitza `runtime.chunk_size`
quan s'omet. Les dues opcions construeixen `RunPlan`; no modifiquen `CoreConfig`,
el fitxer normalitzat ni el seu hash. Canviar la partició en chunks no canvia la
semàntica ecològica. La signatura mostrada és la del fitxer, inclòs el seu
`runtime.chunk_size`; la longitud efectiva dels chunks és la de `RunPlan`.
La seed és sempre la del fitxer i continua sent obligatòria. No hi ha overrides
de paràmetres ecològics.

El runtime registra mètriques i esdeveniments per chunk i continua fins a
l’horitzó planificat encara que s’extingeixi la població. El resum final i
la ruta del run es mostren a la terminal. `--quiet` suprimeix la sortida habitual.

`--dry-run` valida configuració i opcions, i mostra ruta, hash, seed, passos,
chunks complets, nombre total de chunks i remainder. No crida `compile_config`,
no inicialitza l'estat ni compila o executa `run_chunk`. Els imports del runtime
es carreguen quan cal: el dry-run no importa JAX ni Equinox ni inicialitza cap backend.

| Codi | Significat | Canal |
|---|---|---|
| 0 | Èxit, ajuda o versió | Resultats a stdout |
| 1 | Error inesperat d'execució, amb tipus i causa breu | stderr |
| 2 | Ús, fitxer, configuració o inicialització invàlids | stderr |

## Modes tècnics

`run --mode smoke|debug|experiment|benchmark` selecciona instrumentació al host.
El valor per defecte és `experiment`. Consulta [els modes d’execució](run_modes.md)
per als checks, el warm-up, el timing i la semàntica de `--quiet`. El dry-run
mostra també el mode i la política sense inicialitzar el backend.

## Lots d’experiments

`evolucio batch run` combina opcions repetides `--config CASE_ID=PATH` amb una llista
explícita `--seeds 11,22,33`. Vegeu [el contracte de lots](experiment_batches.md) per a
`--dry-run`, `--fail-fast`, la matriu i els codis de sortida.

## Registre local de runs

Les execucions reals de `run` creen UUID, configuració congelada i manifest sota `runs/`.
`--output-root PATH` permet canviar l’arrel. El dry-run continua sense escriptures.
Una fallada d’inicialització posterior a la creació del run és tècnica (codi 1) i conserva
manifest failed; els errors de parseig/configuració previs continuen sent codi 2.
Consulteu [registres locals](local_run_records.md) per a `artifacts inspect/verify`,
els hashes, lifecycle i la integració amb batch.


Els manifests, les mètriques i els esdeveniments es registren localment amb
el flux ordinari. Configura snapshots i checkpoints amb les opcions de
captura de `run --help`. [Captures Zarr](zarr_checkpoints_snapshots.md)

| Tasca | Grup CLI i referència |
| --- | --- |
| Verificar un registre | `artifacts verify` i [registres locals](local_run_records.md) |
| Validar el contingut científic | `data validate` i [validació](persisted_data_validation.md) |
| Recuperar un run | `recovery inspect`, `recovery resume` i [recuperació](run_recovery.md) |
| Analitzar i exportar | `analysis` i [població](population_energy_mortality_analysis.md) · [llinatges](lineage_genetic_diversity_analysis.md) |
| Visualitzar | `visualize` i [món](world_visualization.md) · [animació](temporal_visualization.md) |
| Congelar, executar i comparar dissenys | `experiment validate-design`, `experiment execute-design`, `analysis compare` i [comparació](experimental_comparison.md) |
| Estimar o mesurar recursos | `benchmark` i [rendiment](performance_benchmark.md) |
| Registrar i reconciliar runs | `db`, `experiment`, `mlflow` i [registre](postgresql_registry.md) · [seguiment](mlflow_tracking.md) |

[Guia ràpida amb exemples complets](../quickstart.md)
