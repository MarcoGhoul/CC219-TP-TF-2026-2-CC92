"""Partición multietiqueta y métricas de clasificación y ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)


def iterative_train_test_split(
    Y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Partición iterativa y estratificada para datos multietiqueta.

    Usa ``iterative-stratification`` (Sechidis, Tsoumakas y Vlahavas, 2011),
    que asigna primero las etiquetas menos frecuentes para conservar la
    proporción de cada género en entrenamiento y prueba. Cada película aparece
    en una sola partición, lo que evita fuga de texto entre ambas.
    """
    Y = np.asarray(Y, dtype=np.int8)
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

        divisor = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(divisor.split(np.zeros(len(Y)), Y))
        return np.sort(train_idx), np.sort(test_idx)
    except ImportError:
        return _particion_iterativa_respaldo(Y, test_size, random_state)


def _particion_iterativa_respaldo(
    Y: np.ndarray,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Respaldo sin dependencias externas (aproximación greedy)."""
    Y = np.asarray(Y, dtype=np.int8)
    n, n_labels = Y.shape
    n_test = max(1, int(round(n * test_size)))

    rng = np.random.RandomState(random_state)
    disponibles = np.ones(n, dtype=bool)
    test_idx: list[int] = []

    total = Y.sum(axis=0).astype(int)
    objetivo = np.round(total * test_size).astype(int)
    asignado = np.zeros(n_labels, dtype=int)

    while len(test_idx) < n_test:
        restante = Y[disponibles].sum(axis=0).astype(int)
        pendientes = [
            j
            for j in range(n_labels)
            if restante[j] > 0 and asignado[j] < objetivo[j]
        ]
        if not pendientes:
            break
        etiqueta = min(pendientes, key=lambda j: restante[j])
        candidatos = np.flatnonzero(disponibles & (Y[:, etiqueta] == 1))
        if candidatos.size == 0:
            objetivo[etiqueta] = asignado[etiqueta]
            continue
        elegido = int(rng.choice(candidatos))
        test_idx.append(elegido)
        disponibles[elegido] = False
        asignado += Y[elegido]

    if len(test_idx) < n_test:
        resto = np.flatnonzero(disponibles)
        extra = rng.choice(resto, size=n_test - len(test_idx), replace=False)
        test_idx.extend(int(i) for i in extra)

    test_idx_arr = np.array(sorted(test_idx), dtype=int)
    mascara = np.ones(n, dtype=bool)
    mascara[test_idx_arr] = False
    return np.flatnonzero(mascara), test_idx_arr


def metricas_multietiqueta(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calcula métricas globales para un problema multietiqueta binario."""
    return {
        "micro_precision": precision_score(
            y_true, y_pred, average="micro", zero_division=0
        ),
        "micro_recall": recall_score(
            y_true, y_pred, average="micro", zero_division=0
        ),
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "hamming_loss": hamming_loss(y_true, y_pred),
        "subset_accuracy": accuracy_score(y_true, y_pred),
    }


def metricas_por_genero(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    generos: list[str],
) -> pd.DataFrame:
    """Devuelve precisión, recall, F1 y soporte por cada género."""
    filas = []
    for j, genero in enumerate(generos):
        soporte = int(y_true[:, j].sum())
        filas.append(
            {
                "genero": genero,
                "soporte": soporte,
                "precision": precision_score(
                    y_true[:, j], y_pred[:, j], zero_division=0
                ),
                "recall": recall_score(
                    y_true[:, j], y_pred[:, j], zero_division=0
                ),
                "f1": f1_score(y_true[:, j], y_pred[:, j], zero_division=0),
            }
        )
    return (
        pd.DataFrame(filas)
        .sort_values(["soporte", "f1"], ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Métricas de ranking
# ---------------------------------------------------------------------------
def precision_at_k(relevantes: set, ranking: list, k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(ranking[:k]) & relevantes) / k


def recall_at_k(relevantes: set, ranking: list, k: int) -> float:
    if not relevantes:
        return 0.0
    return len(set(ranking[:k]) & relevantes) / len(relevantes)


def ndcg_at_k(relevantes: set, ranking: list, k: int) -> float:
    """NDCG con relevancia binaria."""
    dcg = 0.0
    for posicion, item in enumerate(ranking[:k], start=1):
        if item in relevantes:
            dcg += 1.0 / np.log2(posicion + 1)
    ideal = sum(
        1.0 / np.log2(posicion + 1)
        for posicion in range(1, min(len(relevantes), k) + 1)
    )
    return dcg / ideal if ideal > 0 else 0.0


def average_precision_at_k(relevantes: set, ranking: list, k: int) -> float:
    if not relevantes:
        return 0.0
    aciertos = 0
    suma = 0.0
    for posicion, item in enumerate(ranking[:k], start=1):
        if item in relevantes:
            aciertos += 1
            suma += aciertos / posicion
    return suma / min(len(relevantes), k)


def bootstrap_ic(
    valores: np.ndarray,
    estadistico=np.mean,
    n_repeticiones: int = 1000,
    nivel: float = 0.95,
    semilla: int = 42,
) -> tuple[float, float, float]:
    """Intervalo de confianza bootstrap percentil para una métrica.

    Devuelve (estimación puntual, límite inferior, límite superior). Se usa
    para cuantificar la incertidumbre de micro-F1 y de las métricas de ranking
    sin asumir normalidad.
    """
    valores = np.asarray(valores, dtype=float)
    if valores.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.RandomState(semilla)
    replicas = [
        estadistico(rng.choice(valores, size=valores.size, replace=True))
        for _ in range(n_repeticiones)
    ]
    alfa = (1.0 - nivel) / 2.0
    return (
        float(estadistico(valores)),
        float(np.quantile(replicas, alfa)),
        float(np.quantile(replicas, 1.0 - alfa)),
    )


def bootstrap_micro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_repeticiones: int = 1000,
    nivel: float = 0.95,
    semilla: int = 42,
) -> tuple[float, float, float]:
    """IC bootstrap para micro-F1 remuestreando películas del conjunto de prueba."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.RandomState(semilla)
    replicas = []
    for _ in range(n_repeticiones):
        idx = rng.randint(0, len(y_true), len(y_true))
        replicas.append(
            f1_score(y_true[idx], y_pred[idx], average="micro", zero_division=0)
        )
    alfa = (1.0 - nivel) / 2.0
    return (
        float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        float(np.quantile(replicas, alfa)),
        float(np.quantile(replicas, 1.0 - alfa)),
    )
