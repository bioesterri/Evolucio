# Benchmark de rendiment i pressupost de memòria

La bateria executa la simulació del projecte amb un pla explícit i conserva
cada repetició. Els runs d’un benchmark queden dins del seu propi paquet.
Compten com a observacions temporals d’una càrrega de treball.

## Modalitats i cronòmetres

| Modalitat | Operació mesurada |
| --- | --- |
| CORE | Bucle de chunks amb les sortides completes sincronitzades al dispositiu. El recompte exacte de mutacions es llegeix en una passada auxiliar fora del temps mesurat. |
| RUNTIME | Bucle normal de chunks amb materialització, transferència de mètriques i esdeveniments i conversió a DTOs. |
| RECORDED | Inicialització, registre local, Parquet, genomes destacats, resums, captures seleccionades i publicació final. PostgreSQL i MLflow queden desactivats en aquesta bateria. |

Es cronometra amb `perf_counter`. Cada chunk instrumentat espera amb
`jax.block_until_ready` abans de tancar el temps de kernel. La transferència
es cronometra a part a partir de sortides ja sincronitzades. En CPU pot incloure
aliasing i vista host. Els timings del kernel, la transferència, la conversió,
l’escriptura Parquet i la finalització són parcials sobre el mateix temps de
paret. La frontera de captura inclou transferència, validació i escriptura de
Zarr. El camp `persistence_seconds` mesura les crides d’escriptura Parquet.

CORE mesura la baixada i compilació o consulta de cache amb
`lower().compile()` i cronometra el primer enviament a part. RUNTIME i
RECORDED reutilitzen la crida JIT del runtime. El primer enviament combina
compilació o consulta de cache i primera execució. L’informe ho etiqueta i
deixa `compilation_seconds` buit en aquestes dues modalitats. La inicialització
inclou el cost de preparar les operacions d’inicialització de JAX.

Cada longitud necessària, incloses les fronteres de captures i l’últim chunk,
té un primer enviament i les passades d’escalfament restants. Cada repetició
parteix de la mateixa configuració, llavor, estat, RNG, IDs i acumulador.
L’escalfament i la comprovació auxiliar no publiquen dades científiques.
La cache persistent es pot desactivar amb `--disable-persistent-cache`.
La suite arrenca un procés nou per escenari, cosa que separa també els
pics RSS i la cache en memòria. Els resultats d’inicialització, primer
enviament i escalfament es conserven separats del temps calent.

La mediana és el valor principal. També es guarden mínim, màxim, mitjana,
desviació estàndard poblacional i IQR amb quartils inclusius. Es conserven
totes les repeticions. Les taxes divideixen pel temps de paret de la repetició.
Els slot-passos són capacitat × passos. Els agent-passos són la suma exacta
de la població viva al començament del pas, calculada a partir de la suma
postpas més la població inicial menys la final. Si l’acumulador satura,
la taxa d’agent-passos queda buida.

## Escalabilitat

Les configuracions a `examples/benchmarks/` comparteixen la llavor 42 i els
paràmetres científics dels escenaris de càrrega.

| Configuració | Món | Capacitat | Fundadors | Contrast |
| --- | ---: | ---: | ---: | --- |
| `01-small` | 32 × 32 | 128 | 8 | Ocupació baixa |
| `02-small-dense` | 32 × 32 | 128 | 120 | Ocupació alta |
| `06-small-wide` | 64 × 64 | 128 | 120 | Dimensions del món |
| `03-medium` | 64 × 64 | 1.024 | 120 | Capacitat |
| `04-large` | 128 × 128 | 4.096 | 120 | Escala combinada |
| `05-scalability` | 256 × 256 | 16.384 | 120 | Previsió amb pressupost |
| `07-resource-contest` | 8 × 8 | 128 | 120 | Recursos baixos i ocupació compartida |

Els contrasts 01–02, 02–06 i 06–03 aïllen població viva, dimensions i
capacitat. Les opcions `--chunk-steps` i `--steps` permeten variar el
chunk o l’horitzó amb el mateix fitxer i la mateixa llavor. En RECORDED,
`--snapshot-every`, `--checkpoint-every`, `--snapshot-final` i
`--checkpoint-final` controlen les captures. `--metrics-interval` canvia
el mostreig de mètriques Parquet. S’enregistren els naixements, morts,
mutacions efectives, alimentacions i recurs consumit realment observats. El cas 07 concentra
120 fundadors sobre 64 cel·les, amb 0,25 unitats inicials i demandes de
fins a 2. La telemetria del benchmark permet comptar alimentacions i
recurs consumit. Els conflictes de repartiment es verifiquen a l’escenari
funcional E11.

## Pressupost de memòria

L’estimador empra shapes, dtypes i estructures reals. Inclou món, població,
genomes, clau RNG i comptadors, acumulador, mètriques i buffers complets
de naixements i morts. Els buffers escalen amb capacitat i longitud de chunk.
El càlcul de la població i altres estructures petites usa shapes abstractes,
sense materialitzar arrays grans ni compilar executables. L’snapshot es
pressuposta a plena ocupació i el checkpoint considera tot el carry.
S’informa també de la còpia de telemetria de la comprovació auxiliar de CORE.

El preflight comprova els límits explícits de RAM del host, memòria lògica
del dispositiu, payload i longitud del chunk. En CPU compara també el
payload del dispositiu amb el límit host, com a estimació de memòria
compartida. Les comparacions inclouen una màscara parell a parell coneguda
de mida capacitat² com a indicador conservador. El marge reserva una fracció
del límit disponible. Per exemple, 0,20 deixa el 80 % per al càlcul conegut.
Si un pla supera un límit conegut, es rebutja abans de la inicialització i
la compilació. En CORE, quan XLA retorna una estimació de l’executable,
es tornen a comprovar els límits de dispositiu i, en CPU, del host abans
de l’enviament del primer chunk. Aquesta estimació d’executable inclou
arguments, sortides i temporals, i descompta els bytes amb aliasing.

La mida lògica descriu arrays i càrregues conegudes. Les estadístiques de
l’executable CORE donen estimacions del compilador per a arguments, sortides,
temporals i aliasing. El procés observa RSS amb `psutil` cada 10 ms i pren
mostres als punts de control. L’interval pot ometre pics curts. Els comptadors
del dispositiu depenen del backend i són separats de les reserves de
l’allocator i del RSS. Un valor absent es representa amb `null` i
`availability: unavailable`. La suma de bytes lògics deixa fora executables,
objectes Python, temporals addicionals, compressors i reserves. Complir els
límits del preflight no garanteix que hi hagi prou memòria real.

## Informes, perfils i regressions

Cada execució crea un directori propi amb `manifest.json`,
`environment.json`, `benchmark_plan.json`, `measurements.parquet`,
`summary.json`, `memory_budget.json` i `profiles/`. En RECORDED, `runs/`
conté els runs del benchmark. Es compta la mida real dels fitxers per grup.
Les ràtios per naixement o mort compten només el dataset corresponent i
queden buides quan el denominador és zero. Aquests bytes són de fitxer,
mentre que les estimacions de memòria són càrregues lògiques.

`profile` fa una repetició instrumentada separada amb cProfile o amb
`jax.profiler.trace`. Les fases host es poden identificar amb el perfil
Python. La traça JAX descriu les operacions executades i les fusions de XLA.
Una fusió pot abastar diverses fases ecològiques, de manera que la traça
pot no permetre atribuir un temps independent a cada fase.

`compare` valida el pla complet, la configuració i la signatura, el backend,
el dispositiu, el maquinari identificable, les versions i les polítiques
de precisió, cache i allocator. Els commits poden diferir. Les execucions
perfilades es rebutgen. El canvi es calcula sobre medianes de rendiment,
temps i bytes, i sobre els pics RSS i de dispositiu quan estan disponibles.
El llindar és relatiu i configurable. Una regressió detectada surt amb codi 1.
CI comprova el format i la validesa del smoke amb CPU.

```bash
uv sync --locked --group dev --extra benchmark
uv run evolucio benchmark estimate examples/benchmarks/04-large.json --chunk-steps 3
uv run evolucio benchmark run examples/benchmarks/02-small-dense.json --mode runtime --dry-run
uv run evolucio benchmark suite --steps 7 --repetitions 3 --disable-persistent-cache
uv run evolucio benchmark run examples/benchmarks/02-small-dense.json --mode recorded --snapshot-every 3 --checkpoint-final
uv run evolucio benchmark profile examples/benchmarks/01-small.json --mode core --instrument jax
uv run evolucio benchmark compare benchmarks/BASELINE benchmarks/CANDIDATE --threshold 10
```

## Referència mesurada

Linux x86-64, Intel Xeon Platinum 8573C, quota de 2 CPU i límit cgroup de 8 GiB.
Execucions CPU en processos separats amb cache persistent desactivada i llavor 42.
Cada fila de referència té tres repeticions i dues passades per longitud, amb el primer enviament desglossat.
La [baseline CORE d’alta ocupació](examples/performance_baseline/) conserva el pla,
l’entorn i el Parquet amb totes les repeticions. La matriu conserva també
l’[índex dels casos](examples/performance_baseline/matrix_index.json) i les
[36 repeticions](examples/performance_baseline/matrix_measurements.parquet).
El codi mesurat correspon a
`c9825e2`, amb el cas gran i el de recursos limitats mesurats a la revisió posterior. El RSS inclou preparació i compilació. El temps calent és la mediana
del kernel sincronitzat, i els passos/s usen la mediana del temps de paret
dins de cada modalitat.

| Cas | Modalitat | Compilació (s) | Primers enviaments (s) | Kernel calent (ms) | Passos/s | Payload dispositiu (MiB) | Pic RSS (MiB) | Fitxers/run (bytes) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-small | CORE | 18,36 | 0,026 | 26,80 | 224,63 | 0,44 | 472,9 | 0 |
| 02-small-dense | CORE | 17,32 | 0,019 | 15,92 | 429,12 | 0,44 | 518,0 | 0 |
| 06-small-wide | CORE | 18,62 | 0,017 | 17,42 | 394,82 | 0,52 | 506,8 | 0 |
| 03-medium | CORE | 19,79 | 0,101 | 142,58 | 48,80 | 3,46 | 526,9 | 0 |
| 04-large | CORE | 22,79 | 0,990 | 1087,22 | 6,43 | 13,84 | 789,1 | 0 |
| 07-resource-contest | CORE | 18,24 | 0,027 | 17,73 | 386,21 | 0,42 | 542,4 | 0 |
| 02-small-dense | RUNTIME | — | 17,026 | 18,38 | 288,24 | 0,44 | 471,0 | 0 |
| 02-small-dense | RECORDED | — | 18,002 | 19,65 | 5,83 | 0,44 | 530,4 | 542985 |
| 02 · chunk 7 | CORE | 9,22 | 0,022 | 17,79 | 383,59 | 0,50 | 451,9 | 0 |
| 02 · horitzó 13 | CORE | 17,57 | 0,018 | 33,72 | 378,54 | 0,44 | 498,8 | 0 |
| 02 · snapshot cada 6 | RECORDED | — | 17,718 | 20,02 | 7,16 | 0,44 | 533,3 | 526418 |
| 02 · mètriques cada 2 | RECORDED | — | 17,554 | 21,18 | 5,32 | 0,44 | 556,7 | 542739 |

Els primers enviaments de RUNTIME i RECORDED inclouen la compilació. L’escenari
`05-scalability` ha estat rebutjat abans de compilació perquè la màscara lògica
capacitat² demana 256 MiB i el pressupost explícit de la suite era de 64 MiB.
Amb 64 MiB, `04-large` ha superat el preflight lògic però s'ha aturat
després de compilar, abans d'executar. La repetició amb el límit explícit de
192 MiB ha passat. L'executable del chunk de tres passos estima 146,32 MiB
de temporals. El pic del dispositiu i la memòria reservada no estaven disponibles
al backend CPU.

En alta ocupació, les tres modalitats han observat 14 naixements, 134 morts,
278 paràmetres amb mutació efectiva i 510 agent-passos. El run RECORDED
ha escrit 542985 bytes, amb 77569,29 bytes/pas.
La sèrie inclou 577,93 bytes de Parquet per naixement i
84,74 bytes per mort, cadascun al seu dataset.
La transferència RUNTIME ha tingut una mediana de 2,200 ms
per repetició. Aquest valor és específic del backend CPU.

El perfil Python ha produït `host.pstats`. La traça JAX ha produït JSON
comprimit i XPlane. El pont opcional de TensorFlow ha emès un avís i els
dos fitxers de traça s’han generat. El contenidor veia tres CPU lògiques,
amb una quota de dues i 8 GiB de límit. Els casos mesurats no estableixen
el límit físic del motor ni prediuen resultats GPU.

L’escenari de recursos limitats ha registrat 40 alimentacions
i 5,04 unitats consumides en set passos.

### Colls d’ampolla i ordre d’investigació

1. **Cost amb capacitat elevada.** La comparació 06–03 manté el món i els
   120 fundadors. Cal inspeccionar les operacions parell a parell amb HLO
   i traça JAX abans d’avaluar canvis d’algorisme. L’estimació de temporals
   de l’executable CORE és una segona font per validar aquesta hipòtesi.
2. **Captura i registre de genomes.** La primera repetició RECORDED mostra
   1,994 s a les fronteres de captura. El perfil host separat
   atribueix aproximadament 0,62 s acumulats a `AnalysisCapture.add_genome`
   en 120 crides, incloent indexació i escriptura. El següent experiment
   hauria de separar el cost de les còpies i de la compressió dels genomes.
3. **Mides de chunk.** Compartir signatures entre execucions comparables
   i variar el chunk amb la mateixa llavor permet quantificar el compromís
   entre compilacions, transferències i mida de buffers.

Les xifres corresponen a set passos o a les variants explícites de la taula.
La dispersió i els primers usos d’adaptadors poden dominar les mesures
curtes. La traça i el perfil són proves separades i queden exclosos de la referència.
