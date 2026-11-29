"""Carga, normalización y construcción del corpus textual de MovieLens.

El módulo replica exactamente las decisiones documentadas en el notebook 03
para que los notebooks de modelización sean reproducibles sin depender de
archivos intermedios generados a mano.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from .config import (
    ETIQUETAS_NO_DESCRIPTIVAS,
    GENERO_NO_INFORMADO,
    PROCESSED,
    RAW,
    SEMILLA,
)

TIPOS_MOVIES = {"movieId": "Int64", "title": "string", "genres": "string"}
TIPOS_RATINGS = {
    "userId": "Int64",
    "movieId": "Int64",
    "rating": "Float64",
    "timestamp": "Int64",
}
TIPOS_TAGS = {
    "userId": "Int64",
    "movieId": "Int64",
    "tag": "string",
    "timestamp": "Int64",
}
TIPOS_LINKS = {"movieId": "Int64", "imdbId": "string", "tmdbId": "Int64"}


def normalizar_texto(texto: object) -> str:
    """Normaliza una etiqueta sin alterar su contenido semántico.

    Pasos: NFKC (compatibilidad Unicode), minúsculas, sustitución de
    puntuación por espacios y colapso de espacios. No se eliminan acentos,
    stopwords ni se aplica stemming, porque las etiquetas son frases breves
    y cada token puede aportar información temática.
    """
    if pd.isna(texto):
        return ""
    t = unicodedata.normalize("NFKC", str(texto)).lower()
    t = re.sub(r"[^\w\s-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def cargar_datos() -> dict[str, pd.DataFrame]:
    """Carga los cuatro CSV originales con el esquema explícito del notebook 01."""
    return {
        "movies": pd.read_csv(RAW / "movies.csv", dtype=TIPOS_MOVIES),
        "ratings": pd.read_csv(RAW / "ratings.csv", dtype=TIPOS_RATINGS),
        "tags": pd.read_csv(RAW / "tags.csv", dtype=TIPOS_TAGS),
        "links": pd.read_csv(RAW / "links.csv", dtype=TIPOS_LINKS),
    }


def limpiar_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """Normaliza espacios de los títulos y conserva una fila por película."""
    limpio = movies.copy()
    limpio["title"] = (
        limpio["title"].str.strip().str.replace(r"\s{2,}", " ", regex=True)
    )
    if not limpio["movieId"].is_unique:
        raise ValueError("movieId duplicado en movies.csv")
    return limpio


def construir_corpus(
    movies: pd.DataFrame,
    tags: pd.DataFrame,
    excluir_no_descriptivas: bool = True,
) -> pd.DataFrame:
    """Agrega las etiquetas normalizadas en un documento por película.

    Devuelve una fila por película con texto utilizable, junto con título y
    géneros (que se conservan solo para evaluación e inspección, nunca como
    entrada del modelo).
    """
    eventos = tags.copy()
    eventos["tag_normalizada"] = eventos["tag"].map(normalizar_texto)
    eventos = eventos[eventos["tag_normalizada"].ne("")]

    if excluir_no_descriptivas:
        eventos = eventos[
            ~eventos["tag_normalizada"].isin(ETIQUETAS_NO_DESCRIPTIVAS)
        ]

    corpus = (
        eventos.groupby("movieId", as_index=False)["tag_normalizada"]
        .apply(lambda s: " ".join(s))
        .rename(columns={"tag_normalizada": "texto_etiquetas"})
    )
    corpus = corpus.merge(
        movies[["movieId", "title", "genres"]], on="movieId", how="inner"
    )
    corpus = corpus[corpus["texto_etiquetas"].str.strip().ne("")]
    corpus = corpus.sort_values("movieId").reset_index(drop=True)

    if not corpus["movieId"].is_unique:
        raise ValueError("El corpus debe tener una fila por película")
    return corpus


def matriz_generos(corpus: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convierte la columna multietiqueta ``genres`` en una matriz binaria."""
    matriz = corpus["genres"].str.get_dummies(sep="|")
    if GENERO_NO_INFORMADO in matriz.columns:
        matriz = matriz.drop(columns=[GENERO_NO_INFORMADO])
    # Orden estable y legible para tablas y gráficos
    columnas = sorted(matriz.columns)
    return matriz[columnas].astype("int8"), columnas


def cargar_corpus_preparado() -> pd.DataFrame:
    """Carga ``corpus_peliculas.csv`` si existe; si no, lo reconstruye."""
    ruta = PROCESSED / "corpus_peliculas.csv"
    if ruta.is_file():
        corpus = pd.read_csv(ruta, dtype={"movieId": "Int64"})
        return corpus.rename(columns={"texto_etiquetas": "texto_etiquetas"})
    datos = cargar_datos()
    return construir_corpus(
        limpiar_movies(datos["movies"]), datos["tags"]
    )


def guardar_corpus_modelizacion(corpus: pd.DataFrame) -> Path:
    """Persiste el corpus con las etiquetas no descriptivas ya excluidas."""
    ruta = PROCESSED / "corpus_modelizacion.csv"
    corpus.to_csv(ruta, index=False, encoding="utf-8")
    return ruta
