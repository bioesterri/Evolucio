# Limitacions conegudes de la v0.1.0

## Decisions del prototip

- Món 2D discret amb els recursos i les variables ambientals del schema actual. Cada agent rep observacions locals i actua amb una MLP petita.
- Reproducció asexual amb mutació en néixer. La política individual queda fixa durant la vida. La capacitat poblacional és fixa per configuració i pot limitar els naixements.
- El registre conserva genomes destacats segons la política de captura. La visualització és estàtica o mostrejada, i la resolució temporal depèn de les captures.

## Errors i resultats de diagnòstic

Les estimacions lògiques no inclouen tots els temporals XLA, l’assignador ni la compressió. Una configuració gran pot superar el preflight i trobar un pressupost insuficient quan compila o s’executa. El PR-50 en quantifica exemples. L’absència de `model_version` independent als artefactes i a la validació de compatibilitat bloqueja el tancament del criteri d’arquitectura. La versió del paquet i el commit queden registrats. [Benchmark](../reference/performance_benchmark.md) · [Matriu v0.1.0](v0.1.0.md)

## Pendents i abast de la verificació

- Validar els entorns Windows natiu i GPU amb proves de compatibilitat i rendiment.
- L’execució distribuïda i multi-GPU queda fora de l’abast del prototip.
- Els pilots de tres llavors són exploratoris. Estendre la cobertura de llavors i horitzons requereix un pressupost i un disseny confirmatori.
