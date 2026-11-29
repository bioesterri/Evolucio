# Escenaris funcionals end-to-end

La bateria valida les regles del prototip abans d’executar experiments llargs.
L’èxit d’una prova acredita el comportament especificat per a un escenari
controlat. Tres llavors permeten comprovar el disseny i l’aparellament, però
són insuficients per establir una hipòtesi d’adaptació.

La font funcional disponible al repositori és
[Proves bàsiques de validació](../proves-basiques-validacio.md). L’auditoria
també ha revisat l’arquitectura funcional i tècnica, els contractes dels
components i les suites dels PR-26–48. L’arxiu
`projecte_evolucio_proves_basiques_validacio.docx` no és a l’arbre auditat.

## Catàleg E01–E16

El [catàleg versionat](../../tests/e2e/scenarios.json) enllaça cada requisit
amb els node IDs exactes de pytest. Una prova comprova que tots els IDs
E01–E16 existeixen i que les referències es recullen sota el selector
obligatori de CI. Si es canvia una referència o un identificador d’un cas
parametritzat, cal actualitzar el catàleg.

Els escenaris controlats del motor parteixen d’un món tancat de 4 × 3
cel·les, capacitat 8, llavor 1729, recursos zero, regeneració zero i
metabolisme basal 1, llevat d’on s’indiqui una variació. Cada fundador té
IDs explícits i un genoma de la xarxa real amb pesos zero i un biaix 2
per a l’acció indicada. El motor conserva el seu ordre habitual des
de les observacions fins a la resolució d’accions.

| ID | Nivell | Estat inicial i horitzó | Resultat que ha de complir |
| --- | --- | --- | --- |
| E01 | A | Un agent amb STAY, energia 2,5 i edat 0, quatre passos. | Energies 1,5 i 0,5 mentre viu. Una mort per energia a edat 3, abans de decidir. El quart pas no registra activitat. |
| E02 | A | EAT, energia 11,5 i recurs 2,5 sota l’agent, tres passos. | El límit 12 força un consum d’1,5, amb 1 unitat restant. El segon pas esgota el recurs. Energies finals 11,5, 11 i 10, amb cost d’alimentació zero a l’últim pas. |
| E03 | A | Un agent demana oest des de x=0 i un segon demana est des de x=1, un pas. | El primer manté posició i energia 10. El segon acaba a x=2 amb energia 9,5. |
| E04 | A | Progenitor amb energia 11 i edat 2 que demana REPRODUCE, un pas. | El basal deixa energia 10. El cost 5 deixa el progenitor a 5 i crea un fill amb energia 2 i edat 0. Els IDs nous i el registre genealògic coincideixen. |
| E05 | A | Un pas per cas, amb energia insuficient, edat insuficient, cost suïcida, slots esgotats o veïns ocupats. | Zero naixements i cost reproductiu zero. Comptadors d’IDs i ocupació iguals als inicials. Només el cas de capacitat incrementa el rebuig corresponent. |
| E06 | A | Mateix naixement que E04 amb taxes zero. | Les quatre fulles de pesos i biaixos heretats coincideixen exactament i el fill té identitat i estat vital propis. |
| E07 | A | Mateix naixement que E04 amb taxes 1, amb sigma positiva o zero. | Amb sigma positiva hi ha deltes efectius dins dels límits i el registre coincideix amb els deltes observats. Amb sigma zero se seleccionen els paràmetres i queden intactes. |
| E08 | A | EAT, edat 3 i límit 5, tres passos. | Menja a edat 4, mor per edat a 5, amb energia 10,5. Cap alimentació al pas de la mort ni al següent. |
| E09 | A | EAT amb energia 5 i recurs 2, REPRODUCE amb energia 11 i STAY amb energia 0,5, regeneració 0,25, tres passos. | Població 3, 3, 2, energia 12,5, 10, 7,5 i recurs restant 0, 11, 19,25. Un naixement i dues morts. La variant amb mutació efectiva compara particions de chunks. |
| E10 | A | Dues inicialitzacions amb la mateixa configuració i llavor 1729, tres passos, més el cas canònic de vuit passos del PR-29. | Estat, RNG, genomes, IDs, acumuladors, mètriques i esdeveniments equivalents. |
| E11 | A | Dos consumidors amb demandes 2 i 1 sobre un recurs 1,5, i dos moviments cap a la mateixa cel·la. Un altre cas força una destinació de naixement compartida. | Els consumidors reben 1 i 0,5 proporcionalment. Hi ha un únic guanyador per conflicte espacial i un únic cost reproductiu quan hi ha naixement. |
| E12 | A | Fase al pas 1 amb estrès 0,75 i multiplicador de regeneració 0,5, tres passos. | Estrès 0, 0,75, 0 i recursos 0, 6, 16,5. Els snapshots coincideixen amb les mètriques. |
| E13 | B | Dos fundadors, edat màxima 2 i llavor 42, horitzó 10 i captures de Zarr. | Població zero a partir de l’estat 2, dues morts, zero naixements i llinatges actius zero. Els recursos segueixen regenerant-se fins a l’estat 10 i el manifest és COMPLETED. |
| E14 | B | Cas controlat de checkpoints, únic horitzó 100. Execució contínua, interrupció al 40 i recuperació amb chunks de 7. | Mateixos estat, RNG, IDs, genomes, acumuladors, mètriques, genealogia i resums. Mateixos hashes semàntics dels genomes. Dades originals intactes i procedència del prefix verificada. |
| E15 | B | Execucions registrades amb telemetria completa i amb mostreig cada 10 passos, amb i sense checkpoint final. | Configuració congelada, Parquet, captures, genomes i resums coherents. Validació PR-42, anàlisi PR-43/44 i exportacions PR-46/47. Un flux mostrejat sense font exacta roman absent. |
| E16 | C | Baseline amb mutació i control sense mutació, llavors 11, 22 i 33, sis passos per execució. | Sis runs únics, una parella per llavor i tres parelles en el resum. Les diferències concorden amb els estats finals i l’informe identifica les fonts pels hashes. |

## Invariants i diagnòstic

- **A, motor.** El verificador del PR-26 comprova l’estructura inicial,
  l’estat final i cada transició. Els oracles addicionals compten identificadors,
  ocupació, naixements i morts i calculen els balanços esperats. A E09,
  l’energia viva final és la inicial més l’alimentació, menys els costos,
  més la transferència al fill i menys l’energia signada retirada en morir.
  Les comparacions PR-29 exigeixen igualtat discreta i toleràncies
  `atol=rtol=1e-6` en els flotants.
- **B, dades.** Les proves registrades contrasten els índexs, les dades i el
  manifest amb els resultats del motor. Les proves negatives verifiquen que
  es rebutja una configuració invàlida abans de registrar cap run, la corrupció queda identificada,
  un checkpoint incompatible es rebutja, la interrupció conserva un prefix
  vàlid i un error obligatori de Parquet deixa el run en FAILED.
- **C, experiment.** La unitat de comparació és la parella per llavor. Les
  passes internes i els individus no compten com a rèpliques.

La posició concreta del fill o la identitat guanyadora en una disputa
estocàstica s’avaluen segons l’elegibilitat i la unicitat exigides. La suite
de determinisme comprova la reproducció de la decisió amb la mateixa llavor.
L’extinció controlada cobreix el cicle ecològic i la continuació ambiental.
La recuperació comprova integritat científica amb un punt de tall controlat i
la prova existent d’interrupció de procés complementa el cas operatiu.
El mostreig es valida com a informació parcial. Els resultats IEEE de JAX
entre backends i versions diferents queden fora de la garantia.

## Execució local i CI

```bash
uv sync --locked --group dev --extra visualization
uv run pytest tests/e2e -v
uv run pytest -m "functional_e2e and not external_services" -v
uv run lint-imports
```

El primer selector de pytest executa els escenaris afegits al directori
`tests/e2e` i la comprovació del catàleg. El selector per marker també
inclou les proves registrades reutilitzades. CI l’executa en un job local
sense serveis. El job de cobertura general torna a verificar la bateria.

La integració amb serveis utilitza una base PostgreSQL efímera amb nom acabat
en `_test`, migracions Alembic i un magatzem de tracking MLflow temporal per
prova. El magatzem local de MLflow és independent de la base PostgreSQL que
valida el registre relacional. Amb les variables `EVOLUCIO_TEST_DATABASE_URL`
i `EVOLUCIO_DATABASE_URL` apuntant a aquesta base de test:

```bash
uv sync --locked --group dev --extra persistence --extra visualization
uv run pytest -m external_services -v
uv run alembic current
```

La suite comprova el `run_id`, els resums relacionals, el binding, la
sincronització i la reconciliació MLflow. El cas de tracking opcional
classifica la fallada de sincronització mantenint el run científic complet.
