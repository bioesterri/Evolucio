#!/usr/bin/env bash
set -euo pipefail

release=7fe32fef460f9d2cde930e2976d65057d273acb2
install_dir="$HOME/.local/share/evolucio"
engine="$install_dir/motor-v0.1.0"
results="$HOME/Evolucio/Resultats"
export PATH="$HOME/.local/bin:$PATH"

fail() { echo "$*" >&2; exit 1; }

check_engine() {
    command -v git >/dev/null || fail "Falta Git. Tria «Preparar»."
    [[ -e "$engine" ]] || fail "Falta el motor v0.1.0. Tria «Preparar»."
    [[ -d "$engine/.git" ]] || fail "La instal·lació és incompleta. Canvia el nom de $engine i torna a triar «Preparar»."
    local revision changes
    revision=$(git -C "$engine" rev-parse HEAD) && changes=$(git -C "$engine" status --porcelain) &&
        [[ $revision == "$release" && -z $changes ]] ||
        fail "La còpia del motor és diferent de la publicada. Canvia el nom de $engine i torna a triar «Preparar»."
}

prepare() {
    if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
        echo "Ubuntu instal·larà Git i curl. Si et demana la contrasenya, escriu la d’Ubuntu i prem Retorn."
        sudo apt-get update && sudo apt-get install -y git curl ca-certificates ||
            fail "No s’han pogut instal·lar les eines. Comprova Internet i la contrasenya d’Ubuntu i torna a triar «Preparar»."
    fi
    if ! command -v uv >/dev/null; then
        echo "S’està instal·lant uv per a aquest usuari d’Ubuntu."
        curl --proto '=https' -fsSL https://astral.sh/uv/install.sh |
            env UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh ||
            fail "No s’ha pogut instal·lar uv. Comprova Internet i torna a triar «Preparar»."
    fi
    mkdir -p -- "$install_dir" "$results"
    if [[ ! -e "$engine" ]]; then
        # Publish only a complete clone; a failed preparation can be retried.
        staging=$(mktemp -d "$install_dir/.preparacio-XXXXXXXX")
        trap 'rm -rf -- "$staging"' EXIT
        git clone --quiet --depth 1 --branch v0.1.0 https://github.com/bioesterri/Evolucio.git "$staging/motor" ||
            fail "No s’ha pogut descarregar el motor de GitHub. Comprova Internet i torna a triar «Preparar»."
        mv -T -- "$staging/motor" "$engine"
    fi
    check_engine
    cd "$engine"
    uv sync --locked --python 3.12 --no-default-groups --extra visualization --extra benchmark ||
        fail "Falta Python 3.12 o alguna dependència. Comprova Internet i l’espai lliure i torna a triar «Preparar»."
    echo "Preparació acabada. Ja pots iniciar la simulació."
}

run_baseline() {
    local id=$1
    [[ $id =~ ^[a-zA-Z0-9_-]+$ ]] || fail "Identificador d’execució invàlid."
    check_engine
    cd "$engine"
    local cli="$engine/.venv/bin/evolucio"
    [[ -x "$cli" ]] && .venv/bin/python -c 'import jax, equinox, matplotlib, PIL, polars, zarr, psutil' ||
        fail "L’entorn del motor és incomplet. Tria «Preparar» per instal·lar Python i les dependències."
    mkdir -p -- "$results"
    local out="$results/$id"
    mkdir -- "$out" || fail "No es pot crear una carpeta nova per a aquesta execució. Comprova l’espai disponible."
    export JAX_PLATFORMS=cpu MPLBACKEND=Agg
    echo "Simulació en curs. La primera compilació pot trigar uns minuts."
    "$cli" run examples/reference/configs/baseline.json --steps 48 --chunk-steps 8 \
        --snapshot-every 8 --checkpoint-every 24 --snapshot-on-completion \
        --checkpoint-on-completion --output-root "$out/dades" ||
        fail "El motor s’ha aturat. Revisa l’espai disponible i tria «Preparar» abans de tornar-ho a provar."
    local runs=("$out"/dades/*)
    [[ ${#runs[@]} == 1 && -d ${runs[0]} ]] || fail "No s’han pogut identificar les dades de la simulació."
    echo "S’estan verificant les dades i els fitxers."
    "$cli" artifacts verify "${runs[0]}" && "$cli" data validate "${runs[0]}" --level scientific ||
        fail "Les dades no han superat la verificació. Conserva la carpeta per revisar-la."
    echo "S’està generant l’animació."
    "$cli" visualize animate "${runs[0]}" --output "$out/baseline.gif" && [[ -s "$out/baseline.gif" ]] ||
        fail "No s’ha pogut crear l’animació. Tria «Preparar» per revisar les dependències de visualització."
}

case ${1:-} in
    prepare) prepare ;;
    run) run_baseline "${2:-}" ;;
    results-path) wslpath -w "$results" ;;
    *) fail "Opció de llançament desconeguda." ;;
esac
