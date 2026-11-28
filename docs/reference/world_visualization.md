# Visualització del món

La visualització espacial serveix per inspeccionar l'estat enregistrat d'una execució.
Llegeix els snapshots Zarr de l'índex del run amb el loader versionat del PR-42.
Comprova la configuració congelada i l'índex abans de seleccionar captures.
Cada captura seleccionada passa les comprovacions de hash, esquema, identitat,
dimensions, posicions i coherència d'ocupació abans de renderitzar-la. La capa
consumeix el contracte host `SimulationSnapshotDTO`.

## Coordenades i temps

Una posició `[x, y]` correspon al centre de la cel·la `array[y, x]`. La forma
del mapa és `[height, width]`. El nord redueix `y`, de manera que la fila 0
és a dalt. Els eixos comparteixen escala i els límits es troben a mitja cel·la
dels centres extrems. La figura indica el tipus de frontera si està disponible.

Cada fotograma identifica el `state_step = S`. És l'estat després d'executar
els passos anteriors a `S`. La mètrica temporal corresponent, quan existeix,
és la de `step = S - 1`. El darrer snapshot disponible pot precedir el final
de l'execució. Per exemple, una política de captura periòdica pot acabar
abans de l'últim pas confirmat.

## Modes

| Mode | Representació i escala |
| --- | --- |
| `resources` | Recursos per cel·la en unitats del model, de 0 a `world.resource_capacity` amb l'escala Viridis. Amb capacitat 0 tota la capa és zero i la barra només etiqueta el 0. |
| `occupancy` | Recompte del mapa original, amb bandes per a 0, 1 i 2 o més agents. Els marcadors solapats comparteixen centre. |
| `agent-energy` | Energia interna individual en unitats del model sobre fons neutre, des d'`energy.death_threshold` fins a `energy.max_energy` amb l'escala Plasma. |
| `environment` | Valor de la capa ambiental adimensional de 0 a 1 amb l'escala Cividis. El calendari del motor materialitza un valor uniforme a cada pas. |

Els mapes conserven els límits de les cel·les amb interpolació `nearest`.
Els marcadors corresponen a agents vius. Una extinció conserva el mapa i
mostra `Població: 0`. L'energia representa l'estat intern de l'agent.

Es poden seleccionar fins a vuit llinatges amb `--highlight-lineage ID`
repetit. La paleta s'assigna segons l'ordre numèric dels IDs seleccionats i
manté la mateixa correspondència per a tota la seqüència. En mode d'energia,
la vora del marcador indica el llinatge i el farciment indica l'energia.

## Ús des de la CLI

```console
uv sync --group dev --extra visualization
uv run evolucio visualize list "$RUN"
uv run evolucio visualize world "$RUN" --first --output initial.png
uv run evolucio visualize world "$RUN" --state-step 8 --highlight-lineage 3 --output frame.png
uv run evolucio visualize world "$RUN" --latest --mode occupancy --output occupancy.png
uv run evolucio visualize animate "$RUN" --start-step 4 --end-step 12 --snapshot-stride 2 --fps 5 --max-frames 100 --output animation.gif
```

`world` tria per defecte l'última captura. Un pas absent produeix un error
amb els passos disponibles. Per al GIF, els extrems de l'interval són
inclusius. `--snapshot-stride` tria una de cada N captures existents dins
l'interval, començant per la primera. Si se supera `--max-frames`, el
mostreig reparteix les captures i conserva l'inici i el final de l'interval
quan el límit és almenys dos. `--fps` fixa la velocitat de
reproducció visual, uniforme per fotograma i arrodonida a centèsimes de
segon pel format GIF. L'animació etiqueta el pas real i el manifest conserva
els intervals reals entre captures, encara que siguin irregulars.

L'API `render_world(snapshot, config=..., metadata=...)` retorna una figura
sense escriure fitxers. `save_world_frame` escriu PNG i ofereix `overwrite=True`
per a una substitució explícita. Matplotlib fa servir un canvas Agg per
figura, sense servidor gràfic. Pillow codifica el GIF. El CLI reserva
l'extra opcional per a les operacions d'exportació.

## Artefactes i límits

Sense `--output`, la CLI crea `visualizations/<visualization_id>/` amb la
imatge i `manifest.json`. Amb una ruta de sortida explícita, crea el fitxer
demanat i `<fitxer>.manifest.json` al mateix directori. La sortida ha d'estar
fora del run d'origen i els fitxers existents es preserven. El manifest
registra l'ID i lifecycle originals, l'ID arrel si hi ha recuperació, el cas i
llavor a la figura, l'experiment si consta al tracking local, el hash de la
configuració, els passos i hashes dels snapshots, la configuració visual,
les versions del renderer i encoder, la data UTC i els hashes dels fitxers.

Les execucions completades, fallides o aturades són compatibles si tenen
captures registrades i verificables. Un run recuperat aporta únicament les
seves captures indexades. El loader de checkpoints està orientat a
validació/restauració i llegeix camps complets, inclosos genomes i RNG.
L'exportació espacial fa servir snapshots analítics.

Els snapshots es llegeixen un per un. La resta de la memòria del GIF inclou
els fotogrames indexats que Pillow acumula, amb un màxim de 200 fotogrames,
4 milions de píxels per fotograma i 40 milions de píxels acumulats.
Cada fotograma es renderitza amb una figura independent i el mateix layout.
Els binaris poden variar amb la versió del renderer.

## Exemple real

Configuració de la prova integral i captures d'un run de 12 passos amb
món de 12 × 7, llavor 42, 18 agents inicials, 10 naixements i una fase
ambiental de 0,65 entre els passos executats 4 i 8 inclosos.

```console
uv run evolucio run docs/reference/examples/world_visualization/run.yaml --steps 12 --chunk-steps 4 --mode experiment --snapshot-every 4 --checkpoint-on-completion --output-root runs
uv run evolucio data validate "$RUN" --level scientific
```

| Captures | Exemples |
| --- | --- |
| Recursos | [Primera, pas 4](examples/world_visualization/resources-first.png), [intermèdia, pas 8](examples/world_visualization/resources-step-8.png), [darrera, pas 12](examples/world_visualization/resources-latest.png) |
| Modes addicionals | [Ocupació](examples/world_visualization/occupancy.png), [energia](examples/world_visualization/energy.png), [ambient](examples/world_visualization/environment.png) |
| Animació | [GIF dels passos 4, 8 i 12](examples/world_visualization/world-animation.gif) |

![Recursos i dos llinatges destacats al state_step 8](examples/world_visualization/resources-step-8.png)
