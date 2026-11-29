"""Configuración compartida del proyecto CC219 — MovieLens.

Resuelve rutas desde la raíz del repositorio y centraliza constantes para que
los notebooks 04 y 05 y los scripts de reporte trabajen con los mismos valores.
"""

from __future__ import annotations

from pathlib import Path

SEMILLA = 42

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
def _raiz_proyecto() -> Path:
    """Devuelve la raíz del repositorio sin depender del directorio actual."""
    actual = Path(__file__).resolve()
    for padre in actual.parents:
        if (padre / "data" / "raw" / "movies.csv").is_file():
            return padre
    # Fallback: code/src/config.py -> code/src -> code -> raíz
    return actual.parents[2]


RAIZ = _raiz_proyecto()
RAW = RAIZ / "data" / "raw"
PROCESSED = RAIZ / "data" / "processed"
REPORTS = RAIZ / "reports"
FIGURAS = REPORTS / "figuras"
TABLAS = REPORTS / "tablas"
MODELS = RAIZ / "models"

for _carpeta in (PROCESSED, FIGURAS, TABLAS, MODELS):
    _carpeta.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constantes del dominio
# ---------------------------------------------------------------------------
GENERO_NO_INFORMADO = "(no genres listed)"

# Etiquetas que describen el flujo de trabajo del usuario y no el contenido de
# la película. Se excluyen del texto de entrada para evitar señales espurias.
ETIQUETAS_NO_DESCRIPTIVAS = {
    "in netflix queue",
    "imdb top 250",
    "dvd",
    "watched",
    "netflix",
}

UMBRAL_VALORACION_FAVORABLE = 4.0

PALETA = {
    "principal": "#1f4e79",
    "secundario": "#2e75b6",
    "acento": "#c55a11",
    "verde": "#548235",
    "gris": "#7f7f7f",
    "claro": "#d9e2f3",
}
