"""Recomendador basado en contenido y líneas base para evaluación temporal.

El módulo implementa el diseño descrito en la propuesta: TF-IDF sobre las
etiquetas, perfil del usuario a partir de valoraciones favorables y similitud
coseno. Incluye líneas base de popularidad y filtrado colaborativo item-item
para comparar el aporte del componente textual.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .config import SEMILLA, UMBRAL_VALORACION_FAVORABLE
from .evaluation import (
    average_precision_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


# ---------------------------------------------------------------------------
# Partición temporal
# ---------------------------------------------------------------------------
def dividir_temporal(
    ratings: pd.DataFrame,
    test_frac: float = 0.20,
    val_frac: float = 0.15,
    min_interacciones: int = 5,
) -> dict[str, pd.DataFrame]:
    """Divide el historial de cada usuario respetando el orden temporal.

    - ``test``: últimas valoraciones (nunca se usan para construir perfiles).
    - ``val``: valoraciones inmediatamente anteriores, usadas solo para elegir
      hiperparámetros de diseño.
    - ``train``: historial restante, base de los perfiles y del vectorizador.
    """
    ratings = ratings.sort_values(["userId", "timestamp"]).copy()
    partes = {"train": [], "val": [], "test": []}

    for _, historial in ratings.groupby("userId", sort=False):
        n = len(historial)
        if n < min_interacciones:
            continue
        n_test = max(1, int(round(n * test_frac)))
        resto = n - n_test
        n_val = max(1, int(round(resto * val_frac))) if resto >= 4 else 0
        n_train = n - n_test - n_val
        if n_train < 1:
            continue

        partes["train"].append(historial.iloc[:n_train])
        if n_val:
            partes["val"].append(historial.iloc[n_train : n_train + n_val])
        partes["test"].append(historial.iloc[n_train + n_val :])

    return {
        nombre: (
            pd.concat(fragmentos, ignore_index=True)
            if fragmentos
            else ratings.iloc[0:0].copy()
        )
        for nombre, fragmentos in partes.items()
    }


# ---------------------------------------------------------------------------
# Recomendador de contenido
# ---------------------------------------------------------------------------
@dataclass
class RecomendadorContenido:
    """TF-IDF + perfil ponderado + similitud coseno."""

    max_features: int = 20000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    sublinear_tf: bool = True
    stop_words: str | None = "english"
    modo_perfil: str = "media"  # "media", "ponderada" o "binaria"
    umbral: float = UMBRAL_VALORACION_FAVORABLE
    n_componentes_lsa: int | None = None

    vectorizer: TfidfVectorizer = field(init=False)
    X: sparse.csr_matrix | np.ndarray = field(init=False)
    movie_ids: np.ndarray = field(init=False)
    indice: dict[int, int] = field(init=False)

    def fit(self, corpus: pd.DataFrame, movie_ids_entrenamiento=None) -> "RecomendadorContenido":
        """Ajusta el vocabulario solo con películas disponibles en train."""
        if movie_ids_entrenamiento is not None:
            permitidas = set(pd.Series(movie_ids_entrenamiento).astype(int))
            textos = corpus.loc[
                corpus["movieId"].astype(int).isin(permitidas), "texto_etiquetas"
            ]
        else:
            textos = corpus["texto_etiquetas"]

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            sublinear_tf=self.sublinear_tf,
            stop_words=self.stop_words,
        )
        self.vectorizer.fit(textos)
        X_completo = self.vectorizer.transform(corpus["texto_etiquetas"])
        if self.n_componentes_lsa:
            from sklearn.decomposition import TruncatedSVD

            X_entrenamiento = self.vectorizer.transform(textos)
            self.svd = TruncatedSVD(
                n_components=self.n_componentes_lsa, random_state=SEMILLA
            ).fit(X_entrenamiento)
            self.X = normalize(self.svd.transform(X_completo))
        else:
            self.X = normalize(X_completo)
        self.movie_ids = corpus["movieId"].astype(int).to_numpy()
        self.indice = {int(m): i for i, m in enumerate(self.movie_ids)}
        return self

    def perfiles(
        self, train: pd.DataFrame, usuarios: list[int]
    ) -> tuple[np.ndarray, list[int]]:
        """Construye un vector de perfil por usuario con sus películas favorables."""
        favorables = train[train["rating"] >= self.umbral]
        filas, usuarios_validos = [], []

        for usuario in usuarios:
            historial = favorables[favorables["userId"] == usuario]
            indices = [
                self.indice[int(m)]
                for m in historial["movieId"]
                if int(m) in self.indice
            ]
            if not indices:
                continue
            if self.modo_perfil == "media":
                pesos = np.ones(len(indices))
            elif self.modo_perfil == "binaria":
                pesos = np.ones(len(indices))
            else:  # ponderada por intensidad de preferencia
                pesos = (
                    historial.loc[
                        historial["movieId"].astype(int).isin(self.indice),
                        "rating",
                    ].to_numpy(dtype=float)
                    - (self.umbral - 1.0)
                )
                pesos = np.clip(pesos, 0.1, None)

            submatriz = self.X[indices]
            if sparse.issparse(submatriz):
                perfil = np.asarray(
                    submatriz.multiply(pesos[:, None]).sum(axis=0)
                )
            else:
                perfil = np.asarray(submatriz * pesos[:, None]).sum(axis=0)
            perfil = normalize(np.asarray(perfil).reshape(1, -1))
            filas.append(perfil.ravel())
            usuarios_validos.append(int(usuario))

        if not filas:
            return np.zeros((0, self.X.shape[1])), []
        return np.vstack(filas), usuarios_validos

    def matriz_puntuaciones(self, train: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
        """Similitud coseno entre cada perfil y todas las películas del corpus."""
        usuarios = sorted(train["userId"].astype(int).unique())
        perfiles, usuarios_validos = self.perfiles(train, usuarios)
        if not usuarios_validos:
            return np.zeros((0, len(self.movie_ids))), []
        # (n_items x dim) @ (dim x n_users) -> n_items x n_users
        return np.asarray(self.X @ perfiles.T).T, usuarios_validos


# ---------------------------------------------------------------------------
# Líneas base
# ---------------------------------------------------------------------------
def popularidad(train: pd.DataFrame, movie_ids: np.ndarray) -> np.ndarray:
    """Puntuación por número de valoraciones y media bayesiana en train."""
    media_global = float(train["rating"].mean())
    agregado = train.groupby("movieId")["rating"].agg(["count", "mean"])
    prior = 20.0
    puntajes = []
    for movie_id in movie_ids:
        if movie_id in agregado.index:
            fila = agregado.loc[movie_id]
            bayes = (fila["count"] * fila["mean"] + prior * media_global) / (
                fila["count"] + prior
            )
            puntajes.append(float(fila["count"]) * bayes)
        else:
            puntajes.append(0.0)
    return np.asarray(puntajes, dtype=float)


def filtrado_colaborativo_item(
    train: pd.DataFrame,
    movie_ids: np.ndarray,
    usuarios: list[int] | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Item-item cosine sobre la matriz usuario–película del corpus.

    Devuelve una matriz usuarios x películas con la suma de similitudes entre
    cada película candidata y las películas favorables del usuario. Si se pasa
    ``usuarios``, las filas se devuelven en ese orden para alinear la evaluación
    con el recomendador de contenido.
    """
    usuarios_train = sorted(train["userId"].astype(int).unique())
    indice_usuario = {u: i for i, u in enumerate(usuarios_train)}
    indice_pelicula = {int(m): i for i, m in enumerate(movie_ids)}

    filas, columnas, valores = [], [], []
    for fila in train.itertuples(index=False):
        if int(fila.movieId) not in indice_pelicula:
            continue
        filas.append(indice_usuario[int(fila.userId)])
        columnas.append(indice_pelicula[int(fila.movieId)])
        valores.append(float(fila.rating))

    R = sparse.csr_matrix(
        (valores, (filas, columnas)),
        shape=(len(usuarios_train), len(movie_ids)),
    )
    similitud = cosine_similarity(R.T)
    np.fill_diagonal(similitud, 0.0)

    favorables = train[train["rating"] >= UMBRAL_VALORACION_FAVORABLE]
    filas_fav, columnas_fav = [], []
    for fila in favorables.itertuples(index=False):
        if int(fila.movieId) in indice_pelicula:
            filas_fav.append(indice_usuario[int(fila.userId)])
            columnas_fav.append(indice_pelicula[int(fila.movieId)])
    favorables_bin = sparse.csr_matrix(
        (
            np.ones(len(filas_fav)),
            (filas_fav, columnas_fav),
        ),
        shape=(len(usuarios_train), len(movie_ids)),
    )
    puntuaciones = np.asarray(favorables_bin @ similitud)

    if usuarios is None:
        return puntuaciones, usuarios_train

    orden = [usuarios_train.index(int(u)) for u in usuarios if int(u) in indice_usuario]
    usuarios_validos = [int(u) for u in usuarios if int(u) in indice_usuario]
    return puntuaciones[orden], usuarios_validos


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------
def evaluar_matriz(
    puntuaciones: np.ndarray,
    usuarios: list[int],
    train: pd.DataFrame,
    test: pd.DataFrame,
    movie_ids: np.ndarray,
    ks: tuple[int, ...] = (5, 10, 20),
    umbral: float = UMBRAL_VALORACION_FAVORABLE,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Calcula Precision, Recall, NDCG y MAP promedio para cada K.

    Solo se consideran usuarios con al menos una película relevante en test.
    Las películas ya vistas en train se excluyen de las recomendaciones.
    """
    indice_usuario = {u: i for i, u in enumerate(usuarios)}
    indice_pelicula = {int(m): i for i, m in enumerate(movie_ids)}

    vistos: dict[int, set[int]] = {}
    for usuario, grupo in train.groupby("userId"):
        vistos[int(usuario)] = {
            indice_pelicula[int(m)]
            for m in grupo["movieId"]
            if int(m) in indice_pelicula
        }

    relevantes: dict[int, set[int]] = {}
    for usuario, grupo in test[test["rating"] >= umbral].groupby("userId"):
        items = {
            indice_pelicula[int(m)]
            for m in grupo["movieId"]
            if int(m) in indice_pelicula
        }
        if items:
            relevantes[int(usuario)] = items

    filas = []
    for k in ks:
        p, r, ndcg, ap = [], [], [], []
        for usuario, rel in relevantes.items():
            if usuario not in indice_usuario:
                continue
            scores = puntuaciones[indice_usuario[usuario]].copy()
            scores[list(vistos.get(usuario, set()))] = -np.inf
            if not np.isfinite(scores).any():
                continue
            top = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
            top = top[np.argsort(-scores[top])]
            ranking = [int(i) for i in top]
            p.append(precision_at_k(rel, ranking, k))
            r.append(recall_at_k(rel, ranking, k))
            ndcg.append(ndcg_at_k(rel, ranking, k))
            ap.append(average_precision_at_k(rel, ranking, k))

        filas.append(
            {
                "k": k,
                "precision": float(np.mean(p)),
                "recall": float(np.mean(r)),
                "ndcg": float(np.mean(ndcg)),
                "map": float(np.mean(ap)),
                "usuarios_evaluados": len(p),
            }
        )

    tabla = pd.DataFrame(filas)
    resumen = {
        f"P@{k}": float(tabla.loc[tabla["k"] == k, "precision"].iloc[0])
        for k in ks
    }
    resumen.update(
        {
            f"R@{k}": float(tabla.loc[tabla["k"] == k, "recall"].iloc[0])
            for k in ks
        }
    )
    return tabla, resumen


def metricas_por_usuario(
    puntuaciones: np.ndarray,
    usuarios: list[int],
    train: pd.DataFrame,
    test: pd.DataFrame,
    movie_ids: np.ndarray,
    k: int = 10,
    umbral: float = UMBRAL_VALORACION_FAVORABLE,
) -> pd.DataFrame:
    """Métricas individuales para analizar heterogeneidad y bootstrap."""
    indice_usuario = {u: i for i, u in enumerate(usuarios)}
    indice_pelicula = {int(m): i for i, m in enumerate(movie_ids)}

    vistos = {
        int(u): {
            indice_pelicula[int(m)]
            for m in g["movieId"]
            if int(m) in indice_pelicula
        }
        for u, g in train.groupby("userId")
    }
    relevantes = {}
    for usuario, grupo in test[test["rating"] >= umbral].groupby("userId"):
        items = {
            indice_pelicula[int(m)]
            for m in grupo["movieId"]
            if int(m) in indice_pelicula
        }
        if items:
            relevantes[int(usuario)] = items

    filas = []
    for usuario, rel in relevantes.items():
        if usuario not in indice_usuario:
            continue
        scores = puntuaciones[indice_usuario[usuario]].copy()
        scores[list(vistos.get(usuario, set()))] = -np.inf
        top = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        ranking = [int(i) for i in top]
        filas.append(
            {
                "userId": int(usuario),
                "n_train": int(len(train[train["userId"] == usuario])),
                "precision": precision_at_k(rel, ranking, k),
                "recall": recall_at_k(rel, ranking, k),
                "ndcg": ndcg_at_k(rel, ranking, k),
                "map": average_precision_at_k(rel, ranking, k),
                "n_relevantes": len(rel),
            }
        )
    return pd.DataFrame(filas)


def cobertura(
    puntuaciones: np.ndarray,
    usuarios: list[int],
    train: pd.DataFrame,
    movie_ids: np.ndarray,
    k: int = 10,
) -> float:
    """Proporción del catálogo del corpus que aparece en algún top-K."""
    indice_usuario = {u: i for i, u in enumerate(usuarios)}
    indice_pelicula = {int(m): i for i, m in enumerate(movie_ids)}
    vistos: dict[int, set[int]] = {}
    for usuario, grupo in train.groupby("userId"):
        vistos[int(usuario)] = {
            indice_pelicula[int(m)]
            for m in grupo["movieId"]
            if int(m) in indice_pelicula
        }

    recomendados: set[int] = set()
    for usuario in usuarios:
        if usuario not in indice_usuario:
            continue
        scores = puntuaciones[indice_usuario[usuario]].copy()
        scores[list(vistos.get(usuario, set()))] = -np.inf
        top = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
        recomendados.update(int(i) for i in top)
    return len(recomendados) / len(movie_ids)


def normalizar_filas(matriz: np.ndarray) -> np.ndarray:
    """Escala cada fila al intervalo [0, 1] para combinar puntuaciones."""
    if matriz.size == 0:
        return matriz
    minimo = matriz.min(axis=1, keepdims=True)
    maximo = matriz.max(axis=1, keepdims=True)
    rango = np.where(maximo - minimo == 0, 1.0, maximo - minimo)
    return (matriz - minimo) / rango


def recomendar_usuario(
    recomendador: RecomendadorContenido,
    corpus: pd.DataFrame,
    historial: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Genera recomendaciones para un usuario con su historial disponible."""
    usuarios = [int(historial["userId"].iloc[0])]
    perfiles, _ = recomendador.perfiles(historial, usuarios)
    if perfiles.size == 0:
        return pd.DataFrame(
            columns=["movieId", "title", "genres", "puntuacion"]
        )
    scores = np.asarray(recomendador.X @ perfiles.T).T[0]
    vistos = {
        int(m) for m in historial["movieId"] if int(m) in recomendador.indice
    }
    for movie_id in vistos:
        scores[recomendador.indice[movie_id]] = -np.inf

    top = np.argpartition(-scores, kth=min(top_n, len(scores) - 1))[:top_n]
    top = top[np.argsort(-scores[top])]
    resultado = corpus.iloc[top][["movieId", "title", "genres"]].copy()
    resultado["puntuacion"] = scores[top]
    return resultado.reset_index(drop=True)
