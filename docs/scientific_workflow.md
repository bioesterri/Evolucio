# Guia metodològica

1. Formula una pregunta i una hipòtesi amb una predicció observable, l’horitzó i les mètriques primàries.
2. Tria un control i explicita els factors que canvien. Verifica les diferències canòniques i estima memòria, temps i captures amb el PR-50.
3. Congela el disseny i separa les llavors de calibratge de les de validació. Executa tota la matriu prevista i conserva les extincions.
4. Verifica manifest i hashes, valida les dades científicament i revisa la cobertura dels esdeveniments i captures.
5. Analitza cada trajectòria i compara els casos dins de cada bloc de llavor. Informa dels blocs vàlids, les incidències i la variabilitat entre rèpliques.
6. Interpreta els resultats dins de l’horitzó i de l’espai de paràmetres. Posa a disposició el pla congelat, els hashes i els artefactes.

L’evolució és un canvi intergeneracional en la distribució de trets heretats. L’aprenentatge individual seria un canvi de la política durant la vida d’un agent. En aquest model la política usa observacions locals i un genoma heretable que es pot mutar en néixer. L’ambient pot afavorir indirectament determinats trets quan canvien la supervivència o la reproducció. En poblacions finites, la deriva i l’atzar demogràfic també mouen la distribució dels trets.

La unitat de rèplica és el run i, en un contrast aparellat, el bloc de llavor. Agents i passos d’una mateixa trajectòria comparteixen genealogia i estat ambiental. Comptar-los com a rèpliques independents seria pseudoreplicació. Els supervivents al final tenen temps de supervivència censurat. Un run interromput tècnicament té cobertura incompleta, mentre que una extinció dins d’un run complet és una observació vàlida.

El mostreig temporal pot ometre oscil·lacions o canvis sobtats. Els genomes destacats són una mostra selectiva i el seu resum no representa automàticament la població. La variància dels paràmetres pot canviar amb la diversitat inicial, mida poblacional, deriva i mutació. Informa de les etiquetes de qualitat i dels denominadors disponibles. Un llinatge dominant pot sorgir per atzar o efecte fundador. Avaluar adaptació requeriria rèpliques, prediccions i controls addicionals. Les imatges i animacions mostren estats capturats i poden ocultar processos entre frames.

[Comparació experimental](reference/experimental_comparison.md) · [Diversitat genètica](reference/lineage_genetic_diversity_analysis.md) · [Pilots v0.1](releases/v0.1.0.md)
