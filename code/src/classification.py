"""Modelos y utilidades para la clasificación multietiqueta de géneros."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import SEMILLA


def crear_modelo(nombre: str, **parametros) -> Pipeline:
    """Crea un pipeline TF-IDF + clasificador multietiqueta."""
    vectorizador = TfidfVectorizer(
        max_features=parametros.pop("max_features", 20000),
        ngram_range=parametros.pop("ngram_range", (1, 2)),
        min_df=parametros.pop("min_df", 2),
        sublinear_tf=parametros.pop("sublinear_tf", True),
        stop_words=parametros.pop("stop_words", "english"),
    )

    if nombre == "logistica":
        clasificador = OneVsRestClassifier(
            LogisticRegression(
                C=parametros.pop("C", 2.0),
                max_iter=3000,
                solver="liblinear",
                random_state=SEMILLA,
            )
        )
    elif nombre == "svm":
        clasificador = OneVsRestClassifier(
            LinearSVC(
                C=parametros.pop("C", 0.5),
                max_iter=5000,
                random_state=SEMILLA,
            )
        )
    elif nombre == "naive_bayes":
        clasificador = OneVsRestClassifier(
            MultinomialNB(alpha=parametros.pop("alpha", 0.3))
        )
    elif nombre == "knn":
        clasificador = KNeighborsClassifier(
            n_neighbors=parametros.pop("n_neighbors", 20),
            metric="cosine",
            weights="distance",
        )
    else:
        raise ValueError(f"Modelo desconocido: {nombre}")

    return Pipeline([("tfidf", vectorizador), ("clf", clasificador)])


def validacion_cruzada(
    modelo: Pipeline,
    X: pd.Series,
    Y: np.ndarray,
    n_splits: int = 5,
) -> dict[str, float]:
    """Micro-F1 medio y desviación estándar con KFold barajado."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEMILLA)
    puntajes = []
    for train_idx, val_idx in kf.split(X):
        modelo.fit(X.iloc[train_idx], Y[train_idx])
        prediccion = modelo.predict(X.iloc[val_idx])
        puntajes.append(
            f1_score(Y[val_idx], prediccion, average="micro", zero_division=0)
        )
    return {
        "cv_micro_f1_media": float(np.mean(puntajes)),
        "cv_micro_f1_std": float(np.std(puntajes)),
    }


def probabilidades(modelo: Pipeline, X: pd.Series) -> np.ndarray:
    """Devuelve una matriz n x etiquetas con puntuaciones en [0, 1].

    Algunos clasificadores multietiqueta (kNN multi-output) devuelven una lista
    de arreglos; otros (SVM) solo exponen ``decision_function``. Esta función
    unifica ambos casos para calibrar umbrales y calcular top-k.
    """
    if hasattr(modelo, "predict_proba"):
        proba = modelo.predict_proba(X)
        if isinstance(proba, list):
            proba = np.column_stack([p[:, 1] for p in proba])
        return np.asarray(proba)
    z = modelo.decision_function(X)
    return 1.0 / (1.0 + np.exp(-np.asarray(z)))


def ajustar_umbral(
    modelo: Pipeline,
    X_val: pd.Series,
    Y_val: np.ndarray,
    umbrales: tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6),
    metrica: str = "macro",
) -> tuple[float, float]:
    """Elige un umbral global maximizando F1 en validación.

    Por defecto se maximiza **macro-F1** para no sacrificar los géneros
    minoritarios; también puede usarse ``metrica="micro"``.
    """
    probabilidades_val = probabilidades(modelo, X_val)
    mejor_umbral, mejor_f1 = 0.5, -1.0
    for umbral in umbrales:
        prediccion = (probabilidades_val >= umbral).astype(int)
        valor = f1_score(
            Y_val, prediccion, average=metrica, zero_division=0
        )
        if valor > mejor_f1:
            mejor_umbral, mejor_f1 = umbral, valor
    return mejor_umbral, float(mejor_f1)


def top_k_generos(
    modelo: Pipeline,
    X: pd.Series,
    Y: np.ndarray,
    generos: list[str],
    k: int = 3,
) -> dict[str, float]:
    """Precisión y recall cuando se sugieren los k géneros más probables."""
    scores = probabilidades(modelo, X)

    precisiones, recalls = [], []
    for fila, verdad in zip(scores, Y):
        top = np.argsort(-fila)[:k]
        aciertos = int(verdad[top].sum())
        precisiones.append(aciertos / k)
        recalls.append(aciertos / max(1, int(verdad.sum())))
    return {
        f"precision@{k}": float(np.mean(precisiones)),
        f"recall@{k}": float(np.mean(recalls)),
    }


@dataclass
class ResultadoModelo:
    nombre: str
    cv_media: float
    cv_std: float
    metricas: dict[str, float]
    tiempo_segundos: float


def evaluar_modelo(
    nombre: str,
    modelo: Pipeline,
    X_train: pd.Series,
    Y_train: np.ndarray,
    X_test: pd.Series,
    Y_test: np.ndarray,
) -> tuple[ResultadoModelo, np.ndarray]:
    """Entrena, predice y devuelve métricas y matriz de predicción."""
    from .evaluation import metricas_multietiqueta

    inicio = time.perf_counter()
    modelo.fit(X_train, Y_train)
    prediccion = modelo.predict(X_test)
    duracion = time.perf_counter() - inicio
    metricas = metricas_multietiqueta(Y_test, prediccion)
    resultado = ResultadoModelo(
        nombre=nombre,
        cv_media=float("nan"),
        cv_std=float("nan"),
        metricas=metricas,
        tiempo_segundos=duracion,
    )
    return resultado, prediccion
