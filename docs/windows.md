# Obrir Evolució a Windows

## Primer ús

1. Descarrega el ZIP de la versió que conté el llançador. Mentre el PR està en revisió, obre la seva branca a GitHub i tria **Code → Download ZIP**. A Windows, fes clic dret al ZIP, tria **Extreu-ho tot** i obre la carpeta extreta.
2. Fes doble clic a **Evolucio.cmd**. Tria **P · Preparar** i prem **Retorn**. Si falta Ubuntu, segueix els missatges del llançador. Windows et pot demanar permís per instal·lar WSL i reiniciar. Obre Ubuntu des del menú Inici per acabar de crear el teu usuari i la contrasenya. Després torna a fer doble clic a **Evolucio.cmd** i tria **P**.
3. Espera el missatge **Preparació acabada**. Aquest primer ús necessita Internet. El llançador baixa una còpia del motor publicat i prepara Python 3.12 i les dependències dins d’Ubuntu. Si Ubuntu et demana la contrasenya, és normal que no apareguin caràcters mentre l’escrius.

## Fer una simulació

Fes doble clic a **Evolucio.cmd**, tria **I** i prem **Retorn**. Deixa la finestra oberta fins que indiqui **Simulació acabada**. Tria **A** per veure el GIF o **C** per obrir la carpeta. Si el visor mostra una imatge fixa, obre `baseline.gif` amb Microsoft Edge des de la carpeta.

**R** obre l’historial, també després de tancar i tornar a obrir el programa. Cada carpeta, identificada per data, hora i un identificador únic, conté les dades i l’animació d’una execució. Es conserven a **Linux → Ubuntu → home → el teu usuari → Evolucio → Resultats** de l’Explorador. Pots copiar una carpeta sencera a Documents per guardar-ne una còpia fora d’Ubuntu.

## Comprovar el primer ús

Des de la carpeta extreta, completa **doble clic → P → I → A** i comprova que el GIF es mou. Amb **C**, comprova que hi ha `baseline.gif` i la carpeta `dades`. Torna a triar **I**, obre **R** i comprova que pots obrir el GIF de cadascuna de les dues execucions. Totes dues fan servir la mateixa llavor de referència, 42.

[Guia ràpida del motor v0.1.0](https://github.com/bioesterri/Evolucio/blob/v0.1.0/docs/quickstart.md) · [Instal·lació de WSL a Windows](https://learn.microsoft.com/windows/wsl/install)
