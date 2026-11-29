# Configuracions de referència

Els JSON de `examples/reference/configs/` usen el schema científic 3.0. S’inclouen al repositori i al paquet font (sdist). Per treballar amb el wheel, utilitza els JSON del checkout o del sdist de la mateixa versió. `evolucio config validate FITXER` aplica el loader canònic. `evolucio config inspect FITXER --format json` mostra la configuració normalitzada, les identitats i el contracte de compilació.

| Configuració | Propòsit | Món | Població inicial / capacitat | Recursos inicials / capacitat per cel·la · regeneració | Ambient | Passos / chunk |
| --- | --- | --- | --- | --- | --- | --- |
| [smoke](../../examples/reference/configs/smoke.json) | Diagnòstic CPU | 4×4 | 3 / 8 | 4 / 8 · 0,12 | Constant | 4 / 2 |
| [baseline](../../examples/reference/configs/baseline.json) | Referència experimental | 12×12 | 16 / 48 | 4 / 8 · 0,12 | Constant | 48 / 8 |
| [scarcity](../../examples/reference/configs/scarcity.json) | Recursos escassos | 12×12 | 16 / 48 | 2 / 4 · 0,12 | Constant | 48 / 8 |
| [abundance](../../examples/reference/configs/abundance.json) | Recursos abundants | 12×12 | 16 / 48 | 8 / 16 · 0,12 | Constant | 48 / 8 |
| [no_mutation](../../examples/reference/configs/no_mutation.json) | Control de mutació | 12×12 | 16 / 48 | 4 / 8 · 0,12 | Constant | 48 / 8 |
| [environmental_change](../../examples/reference/configs/environmental_change.json) | Pertorbació programada | 12×12 | 16 / 48 | 4 / 8 · 0,12 | Passos [16, 48), regeneració ×0,35, valor ambiental 0,65 | 48 / 8 |
| [constant_environment](../../examples/reference/configs/baseline.json) | Control de la pertorbació, fitxer baseline | 12×12 | 16 / 48 | 4 / 8 · 0,12 | Constant | 48 / 8 |
| [benchmark](../../examples/benchmarks/01-small.json) | Referència PR-50 | 32×32 | 8 / 128 | 5 / 10 · 0,05 | Constant | 7 / 3 |

Els sis fitxers nous comparteixen el metabolisme i la política asexual. Les xifres d’energia són inicial 20, màxima 35, cost basal per pas 0,28, cost de moviment 0,05, llindar reproductiu 11, cost reproductiu 7 i energia inicial de la cria 6. La ingesta màxima és 3 amb conversió 2. L’edat mínima de reproducció és de 2 passos i la màxima és de 24. Smoke admet com a màxim 2 naixements per pas i els altres casos, 4. La població inicial es genera amb genomes diversos. Les probabilitats de mutació de pesos i biaixos són 0,06 amb sigma 0,08. A `no_mutation`, les dues probabilitats són 0. El benchmark té metabolisme, reproducció i mutació propis, congelats al seu JSON i explicats a la [referència de rendiment](performance_benchmark.md).

El loader valida els blocs `world`, `population`, `energy`, `evolution`, `observations`, `policy`, `genome`, `runtime` i `persistence`. Edat, horitzó i calendaris usen passos discrets. Dimensions i radi usen cel·les. Energia i recursos són unitats internes. Les probabilitats van de 0 a 1, les dimensions i capacitats són positives, la població inicial ha de cabre a la capacitat i el recurs inicial ha de cabre a la capacitat per cel·la. Consulta les [regles de cada camp i els schemas](../configuration.md).

### Captura i pressupost

Tots els fitxers fixen la llavor 42. Els lots substitueixen la llavor per la del bloc i en congelen la configuració efectiva. Un llarg horitzó pot acabar en extinció. El control sense mutació conserva la variació inicial. El benchmark serveix per estudiar rendiment. [Resultats i limitacions](../releases/v0.1.0.md)

- **Smoke**. Captura cada 2 passos i al final. Preflight CORE amb chunk 2 dóna 27.468 bytes de payload del dispositiu i 2.194 bytes de telemetria host.
- **Baseline i controls**. Captura cada 8 passos i al final si cal visualització. Per recuperar, afegeix checkpoints cada 24 passos i al final. Els pilots PR-45 usen mètriques i esdeveniments amb l’horitzó reduït de 24 passos. Preflight CORE amb chunk 8 dóna 199.442 bytes de payload del dispositiu i 47.816 bytes de telemetria host. Els controls conserven dimensions, capacitat i buffers.
- **Benchmark**. Usa CORE per mesurar el motor i RECORDED amb opcions explícites per mesurar persistència. El cas petit del PR-50 va estimar 0,44 MiB de payload i va observar 472,9 MiB de pic RSS en CORE. Les captures s’han de demanar amb flags a la CLI. [Mesures i pressupostos](performance_benchmark.md)

Els payloads són estimacions de buffers. La compilació XLA, memòria de treball, compressió i reserva de l’assignador poden incrementar molt el pic real. Executa els pilots seqüencialment i repeteix l’estimació abans d’ampliar capacitat, captures o chunk.
