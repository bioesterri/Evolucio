# Visualització temporal

La CLI llegeix la telemetria local validada pel PR-42, els càlculs del PR-43 i
PR-44 i les taules temporals del PR-45. Els gràfics utilitzen Matplotlib amb
Agg. El GIF utilitza el mateix mapa i codificador Pillow que la visualització
espacial. L'exportació funciona fora de línia amb l'extra `visualization`.

```console
uv sync --group dev --extra visualization
uv run evolucio visualize metrics "$RUN" --window-steps 5 --output-dir visualizations/metrics
uv run evolucio visualize lineages "$RUN" --top-k 5 --rank descendants
uv run evolucio visualize lineages "$RUN" --highlight-lineage 0 --highlight-lineage 3
uv run evolucio visualize summary "$RUN" --window-steps 5
uv run evolucio visualize animate "$RUN" --with-timeline --max-frames 20 --fps 5 --output sampled.gif
uv run evolucio visualize comparison "$COMPARISON" --output-dir visualizations/comparison
```

## Lectura dels gràfics

| Sortida | Què representa |
| --- | --- |
| Població | Cens inicial verificat, trajectòria del cens, capacitat i extinció observada. En absència del cens d'origen mostra els recomptes disponibles a la telemetria. |
| Naixements i morts | Esdeveniments per finestra, amb amplada igual al nombre de steps coberts. |
| Energia | Mitjana per agent viu, energia total, cost brut i guany per alimentació en panells amb unitats coherents. |
| Recursos | Estoc observat, consum per finestra i regeneració efectiva del prefix si es pot tancar el balanç. |
| Mortalitat | Recomptes per causa i barres temporals apilades. |
| Diversitat | Variància dels paràmetres neuronals, llinatges actius, nombre efectiu de Shannon i fracció dominant. |
| Ambient | Valor ambiental mitjà observat i límits del calendari aplicats al primer estat post-step. |
| Distribucions | Fills directes, inclosos els zeros, edats de mort i supervivència descriptiva Kaplan-Meier amb marques de censura. |
| Llinatges | Població viva, proporció, descendència acumulada, durada observada, extinció i generació màxima. |
| Resums | Figures ecològica i evolutiva amb la identitat del run, la cobertura i els indicadors del prefix verificat. |

El flux de l'step `t` pertany a `[t, t+1)`. L'estoc post-step i qualsevol
mètrica de la fila `t` que mesuri aquest estoc es col·loquen a
`state_step = t+1`. Una captura a `state_step = S` comparteix instant amb
l'estoc de la fila `S-1`. La línia discontínua vertical marca l'extinció
observada quan hi ha un recompte de zero.

Els estocs mostrejats apareixen com a punts. Els buits en una sèrie exacta
tallen el traç. Els fluxos energètics i de recursos es mostren únicament quan
l'anàlisi confirma el total de l'interval. Amb població zero, la mitjana
d'energia individual i les proporcions de llinatge són indefinides. Els
resums de runs aturats o fallits indiquen que són parcials. En un run recuperat
el prefix és el que el loader ha verificat, amb el mateix `root_run_id`.

## Selecció i mostreig

La selecció de llinatges és fixa per a l'exportació. El valor per defecte és
cinc llinatges per nombre de descendents observats. També es pot ordenar
per població al final del prefix (`final-population`) o per durada observada
(`duration`). Els empats s'ordenen per ID. Les proporcions inclouen «Altres»
i comparteixen els instants representats. Els colors seleccionats reutilitzen
la paleta espacial amb assignació per ID ascendent.

La reducció conserva els extrems de blocs cronològics i els extrems de
la sèrie, amb un límit per sèrie o grup de proporcions. La configuració
per defecte permet 2.000 punts. El manifest indica el mètode i el recompte
de punts. Les taules analítiques poden ocupar memòria proporcional a
les observacions prèvies a la reducció. Una figura molt reduïda pot mostrar
menys canvis locals que la taula original.

El GIF selecciona captures reals dins l'interval sol·licitat. Aplica el
stride i, si es supera el límit, reparteix els fotogrames conservant la primera
i la darrera captura de l'interval quan el límit és almenys dos. El marcador
es posa al `state_step` del mapa i pren el recompte del snapshot. Si hi ha
un punt validat al mateix instant, se'n comprova la concordança. Quan falta
la trajectòria, el marcador n'identifica la font. Els intervals irregulars
s'indiquen al gràfic i al manifest. La reproducció és uniforme per fotograma.
El codificador conserva el límit de memòria del PR-46 i llegeix les captures
seqüencialment. El límit efectiu de fotogrames també depèn de la resolució
perquè el GIF es mantingui dins el pressupost de píxels. El manifest de
l’animació utilitza la versió 2 per registrar aquesta selecció.

## Comparació experimental

El directori font ha de provenir de PR-45 i incloure `time_series_summary.parquet`
i `paired_time_series.parquet`. Per produir-los, executeu
`analysis compare` amb `--temporal-metric population_after`. La figura
mostra els instants alineats pel PR-45, la mediana, l'interval de quartils
Q25-Q75 i el rang de recomptes disponibles per configuració o contrast.
Els quartils descriuen dispersió entre llavors o parelles. La visualització
manté la comparabilitat establerta al resultat del PR-45.

## Procedència i exemples

Els reports publiquen els PNG i `manifest.json` en un directori nou, fora
de les fonts. El GIF amb ruta explícita conserva el manifest lateral del PR-46.
Els manifests identifiquen les entrades i les sortides amb SHA-256 i inclouen
la cobertura, les versions i la configuració aplicable. Les exportacions
preserven els fitxers originals i rebutgen la sobreescriptura.

La [configuració real](examples/temporal_visualization/run.yaml) correspon a una execució
de 12 passos amb un món de 12 × 7 va produir 12 naixements i 28 morts.
La [figura de població](examples/temporal_visualization/metrics/population.png),
el [resum ecològic](examples/temporal_visualization/summary/ecological-summary.png),
el [resum evolutiu](examples/temporal_visualization/summary/evolutionary-summary.png)
i l'[animació](examples/temporal_visualization/sampled.gif) provenen del
mateix run verificat. La [comparació](examples/temporal_visualization/comparison/comparison.png)
prové de tres configuracions executades amb les llavors 11, 22 i 33.

![Població, naixements, morts, energia i recursos del run de prova](examples/temporal_visualization/summary/ecological-summary.png)
