"""Aplicación de demostración del sistema de recomendación de MovieLens.

Ejecutar con::

    pip install streamlit
    streamlit run code/app.py

La aplicación reutiliza los artefactos guardados en ``models/`` y no reentrena
los modelos. Si los artefactos no existen, se reconstruyen a partir del corpus.
"""

from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "code"))

try:
    import streamlit as st
except ImportError:  # pragma: no cover - dependencia opcional
    print("Streamlit no está instalado. Instálalo con: pip install streamlit")
    raise SystemExit(0)

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS
from src.data import cargar_datos, construir_corpus, limpiar_movies
from src.recommenders import RecomendadorContenido, recomendar_usuario


@st.cache_resource
def cargar_artefactos():
    datos = cargar_datos()
    movies = limpiar_movies(datos["movies"])
    corpus = construir_corpus(movies, datos["tags"])
    ruta = MODELS / "recomendador_contenido.joblib"
    if ruta.is_file():
        artefacto = joblib.load(ruta)
        rec = RecomendadorContenido()
        rec.vectorizer = artefacto["vectorizer"]
        rec.X = artefacto["X"]
        rec.movie_ids = artefacto["movie_ids"]
        rec.indice = {int(m): i for i, m in enumerate(rec.movie_ids)}
        rec.corpus = artefacto.get("corpus", corpus)
    else:
        rec = RecomendadorContenido().fit(corpus, datos["ratings"]["movieId"])
        rec.corpus = corpus
    return datos, movies, corpus, rec


datos, movies, corpus, rec = cargar_artefactos()
ratings = datos["ratings"]

st.set_page_config(page_title="MovieLens Recommender", layout="wide")
st.title("Sistema de recomendación de películas con MovieLens")
st.caption("Contenido textual de etiquetas · TF-IDF + similitud coseno · CC219")

tab1, tab2 = st.tabs(["Recomendador", "Clasificador de géneros"])

with tab1:
    st.subheader("Recomendaciones para un usuario")
    usuario = st.number_input("userId", min_value=1, max_value=610, value=1, step=1)
    top_n = st.slider("Cantidad de recomendaciones", 5, 20, 10)
    historial = ratings[ratings["userId"] == usuario]
    if historial.empty:
        st.warning("El usuario no tiene valoraciones.")
    else:
        recomendaciones = recomendar_usuario(rec, corpus, historial, top_n=top_n)
        st.dataframe(recomendaciones, use_container_width=True)
        st.subheader("Películas valoradas favorablemente por el usuario")
        favorables = historial[historial["rating"] >= 4.0].merge(corpus, on="movieId", how="left")
        st.dataframe(
            favorables[["title", "genres", "texto_etiquetas", "rating"]].head(15),
            use_container_width=True,
        )

    st.subheader("Recomendaciones por etiquetas libres")
    texto = st.text_input("Escribe etiquetas separadas por espacios (ej. space aliens robots)")
    if texto.strip():
        from src.data import normalizar_texto

        consulta = normalizar_texto(texto)
        vector = rec.vectorizer.transform([consulta])
        from sklearn.preprocessing import normalize

        vector = normalize(vector)
        if hasattr(vector, "toarray"):
            vector = vector.toarray()
        scores = (rec.X @ vector.T).ravel()
        orden = np.argsort(-scores)[:top_n]
        resultado = corpus.iloc[orden][["movieId", "title", "genres"]].copy()
        resultado["puntuacion"] = scores[orden]
        st.dataframe(resultado, use_container_width=True)

with tab2:
    st.subheader("Predicción de géneros a partir de etiquetas")
    ruta_clf = MODELS / "clasificador_generos.joblib"
    if not ruta_clf.is_file():
        st.info("Entrena primero el clasificador (notebook 04).")
    else:
        artefacto = joblib.load(ruta_clf)
        clf = artefacto["modelo"]
        generos = artefacto["generos"]
        umbral = artefacto["umbral"]
        texto_clf = st.text_area("Etiquetas de la película", "space aliens future dystopia")
        if texto_clf.strip():
            from src.data import normalizar_texto

            doc = normalizar_texto(texto_clf)
            proba = clf.predict_proba([doc])
            if isinstance(proba, list):
                proba = np.column_stack([p[:, 1] for p in proba])
            proba = proba.ravel()
            tabla = pd.DataFrame({"genero": generos, "probabilidad": proba})
            tabla = tabla.sort_values("probabilidad", ascending=False)
            tabla["prediccion"] = (tabla["probabilidad"] >= umbral).astype(int)
            st.dataframe(tabla.round(3), use_container_width=True)
            st.write("Umbral calibrado:", round(umbral, 2))
            st.write("Géneros predichos:", ", ".join(tabla[tabla["prediccion"] == 1]["genero"].tolist()))
