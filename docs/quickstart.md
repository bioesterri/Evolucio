# Guia ràpida

Executa els blocs a la mateixa sessió de Bash, des de l’arrel del repositori. Cal Python 3.12 i `uv`. L’arrel temporal nova facilita identificar l’UUID de cada execució.

```bash
uv sync --locked --no-default-groups --extra visualization --extra benchmark
export JAX_PLATFORMS=cpu
ROOT=$(mktemp -d)
e() { uv run --no-sync evolucio "$@"; }
e config validate examples/reference/configs/smoke.json
e run examples/reference/configs/smoke.json --steps 4 --chunk-steps 2 --snapshot-every 2 --snapshot-on-completion --output-root "$ROOT/smoke"
SMOKE=$(find "$ROOT/smoke" -mindepth 1 -maxdepth 1 -type d -print)
e artifacts verify "$SMOKE"
e data validate "$SMOKE" --level scientific
e analysis population "$SMOKE"
e visualize world "$SMOKE" --latest --output "$ROOT/smoke-world.png"
e visualize summary "$SMOKE" --output-dir "$ROOT/smoke-summary"
```

La CLI mostra el directori del run. La verificació comprova el manifest i els hashes dels artefactes. La validació científica comprova la coherència de les dades. El directori temporal també conté el PNG i el resum gràfic.

```bash
e run examples/reference/configs/baseline.json --steps 48 --chunk-steps 8 --snapshot-every 8 --checkpoint-every 24 --snapshot-on-completion --checkpoint-on-completion --output-root "$ROOT/baseline"
RUN=$(find "$ROOT/baseline" -mindepth 1 -maxdepth 1 -type d -print)
e artifacts verify "$RUN"
e data validate "$RUN" --level scientific
e analysis export "$RUN" --output-dir "$ROOT/baseline-analysis"
e analysis lineages "$RUN"
e analysis diversity "$RUN"
e visualize world "$RUN" --latest --output "$ROOT/baseline-world.png"
e visualize summary "$RUN" --output-dir "$ROOT/baseline-summary"
e visualize animate "$RUN" --output "$ROOT/baseline.gif"
```

Compara el baseline amb el control sense mutació en tres blocs de llavor. El directori d’execució conserva el pla congelat i els sis runs. Executa el contrast des d’un checkout net perquè els manifests identifiquin el codi.

```bash
DESIGN=examples/reference/experiments/exp-02.json
e experiment validate-design "$DESIGN"
e experiment execute-design "$DESIGN" --execution-dir "$ROOT/exp-02"
e analysis compare "$DESIGN" --execution-dir "$ROOT/exp-02" --output-dir "$ROOT/exp-02-report"
```

Obre `$ROOT/exp-02-report` per consultar l’elegibilitat dels parells i els resultats. Copia els directoris que vulguis conservar a una ubicació persistent.

[Guia d’usuari](user_guide.md) · [Configuracions](reference/configuration.md) · [Metodologia](scientific_workflow.md)
