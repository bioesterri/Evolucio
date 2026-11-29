# Límits arquitectònics del Projecte Evolució

L’arbre i els contractes d’aquest document parteixen de `main` després del PR-47.
La configuració executable dels contractes és a `pyproject.toml`.

## Matriu de dependències

Les dependències indiquen qui importa a qui. Les APIs de conveniència poden
reexportar símbols amb imports locals explícits. Les anotacions que fan servir
`TYPE_CHECKING` també compten com a dependències.

| Responsabilitat | Mòduls reals | Dependències internes permeses |
| --- | --- | --- |
| Nucli i configuració científica | `core`, incloent-hi `core.config` | Components, tipus i configuració científica del mateix nucli. A fora del projecte utilitza JAX, Equinox i llibreries de càlcul. |
| Configuració host pura | `config.models`, `io`, `freeze`, `schema`, `errors`, `versions` | Models i esquemes host, amb Pydantic i PyYAML. |
| Compilació de configuració | `config.compile` | Configuració host i tipus i esquemes del nucli. |
| Contractes host | `host.dto`, `host.schema`, `host.run_*`, `host.analysis_policy`, `host.comparison_metrics`, `host.recovery_errors`, `host.timestamps` | Contractes host, biblioteca estàndard i NumPy. Els contractes host es poden importar sense JAX ni Equinox. |
| Runtime computacional | `runtime.runner`, `initialization`, `modes`, `diagnostics`, `benchmark`, `dto_conversion`, `snapshot`, `schema`, `stop_control`, `types`, `_host_validation` | Nucli, conversió de configuració i contractes host. |
| Persistència i validació de dades | `persistence.local`, `parquet`, `zarr`, `genomes`, `postgres`, `loaders` i `validation` excepte la composició de serveis | Configuració i contractes host, esquemes científics i parts del nucli necessàries per als checkpoints i els genomes. Les projeccions canòniques de Parquet s’utilitzen tant per escriure com per validar. |
| Tracking | `tracking.mlflow` | Configuració, metadades i adaptadors de persistència. |
| Especificacions experimentals | `experiments.design_spec`, `config_diff`, `preflight`, `seeds`, `types` | Configuració, contractes host i el protocol de consumidor del runtime. |
| Anàlisi | `analysis` i `analysis.comparison` | Loaders, validació de dades, esquemes científics, contractes i especificacions experimentals. |
| Visualització | `visualization` | DTOs, loaders, resultats d’anàlisi i Matplotlib/Pillow. |
| Composició d’execucions | `runtime.recorded_run`, `runtime.capture_runner`, `runtime.analysis_capture`, `experiments.batch`, `experiments.design`, `recovery` | Runtime, configuració, persistència i contractes. La recuperació pot afegir tracking, i els lots i la recuperació poden cridar el runtime amb persistència. |
| Composició de validació remota | `persistence.validation.runner` | Validador de dades, PostgreSQL i reconciliació de tracking. Manté el punt d’entrada públic. |
| Orquestració de benchmarks | `benchmarking` | Nucli i runtime per executar, adaptadors locals per mesurar i publicar informes. |
| Interfície | `cli` | APIs públiques necessàries per a cada ordre. |

```mermaid
flowchart TD
    CLI --> Benchmarks[Benchmarks]
    Benchmarks --> Runtime
    Benchmarks --> Recorded
    CLI --> Recovery[Recuperació]
    CLI --> Batch[Execució de lots]
    CLI --> Remote[Validació amb serveis]
    CLI --> Vis[Visualització]
    Recovery --> Recorded[Execució amb persistència]
    Batch --> Recorded
    Batch --> Spec[Especificacions experimentals]
    Recovery --> Tracking
    Remote --> Tracking
    Remote --> Persist[Persistència i validació de dades]
    Recorded --> Runtime[Runtime computacional]
    Recorded --> Persist
    Tracking --> Persist
    Vis --> Analysis[Anàlisi]
    Vis --> Persist
    Analysis --> Spec
    Analysis --> Persist
    Spec --> Config[Configuració host]
    Spec --> Host[Contractes host]
    Runtime --> Host
    Runtime --> Compile[Compilació de configuració]
    Persist --> Host
    Persist --> Compile
    Compile --> Config
    Compile --> Core[Nucli científic]
    Runtime --> Core
```

## Prohibicions i excepcions

- Les fletxes inverses estan prohibides. Els contractes `forbidden` comproven
  camins directes i indirectes. Els contractes `layers` comproven la direcció
  entre responsabilitats, i `independence` manté independents els lots i la
  recuperació. Els cicles que travessen aquests límits trenquen algun contracte.
- El nucli, els DTOs i el runtime computacional queden aïllats de SQLAlchemy,
  psycopg, Alembic, MLflow, Polars, PyArrow, Zarr, Matplotlib, Pillow, ImageIO,
  FastAPI, Uvicorn i Typer. Els DTOs i la configuració host pura també queden
  aïllats de les biblioteques de dispositiu.
- Dins del nucli, `simulation` coordina el pas, `metrics` consumeix els
  resultats d’`evolution`, i `world`, `policy` i `evolution.mutation`
  tenen contractes específics. Els tipus comuns i els esquemes d’observació
  continuen accessibles des dels components que els consumeixen.
- La lectura de snapshots Zarr usa un catàleg sense dependències de dispositiu.
  El camí d’escriptura i finalització pot verificar checkpoints i llegir
  l’estat del nucli.
- No hi ha `ignore_imports` ni `allow_indirect_imports`. El PR-47 permetia
  dependències indirectes de dispositiu als snapshots Zarr. La separació del
  catàleg de lectura i la finalització elimina aquesta excepció.
- `persistence.validation.runner` conserva l’API de validació amb serveis.
  El contracte de capes el tracta com un punt de composició. Els loaders,
  l’anàlisi i el tracking només poden accedir al validador de dades.

## Verificació

```bash
uv sync --locked --group dev --extra visualization
uv run --no-sync lint-imports
uv run --no-sync pytest tests/architecture -v
bash tests/architecture/check_minimal_install.sh
```

El job `quality` de CI executa els tres últims passos sense serveis ni
servidor gràfic. Les proves sintètiques fan servir els contractes de producció
sobre fitxers temporals. Els subprocessos comproven les càrregues reals i
bloquegen les connexions, l’arrencada de processos i els imports prohibits
durant les operacions verificades. El smoke inicialitza tres agents amb una
llavor explícita, compara tres passos amb un chunk JIT i comprova mètriques i
invariants.

La instal·lació habitual conserva les dependències base del projecte, que
inclouen Polars, Zarr i Typer, i els extres `persistence`, `analysis` i
`visualization`. La prova mínima compila una roda i la instal·la amb
`--no-deps` en un entorn nou amb només JAX, Equinox, Pydantic i PyYAML i les
seves dependències transitives fixades per `uv.lock`. Comprova l’absència
real de les biblioteques prohibides abans d’executar el smoke.

## Afegir un mòdul

Assigna-li una responsabilitat segons la matriu i actualitza els contractes
si incorpores un paquet o una responsabilitat. Per al runtime, la compilació
de configuració i la validació de persistència, els contractes exhaustius
obliguen a declarar la capa de cada mòdul nou. Si un consumidor necessita
només un esquema o un tipus, importa’n el mòdul concret. Mantén la creació de
runs, l’accés a serveis i el renderitzat dins d’operacions explícites.

Import Linter analitza el codi del projecte i identifica imports externs pel
paquet arrel. No inspecciona les dependències internes de biblioteques de
tercers. Les proves AST rebutgen els usos habituals d’`importlib.import_module`
i `__import__`, però l’anàlisi estàtica no pot detectar totes les crides
construïdes dinàmicament. Els subprocessos comproven els camins exercitats.
