# Sistema de recomendación de películas con MovieLens

**Trabajo final (Hitos 1 y 2)** del curso **CC219 – Aplicaciones de Data Science**, Universidad Peruana de Ciencias Aplicadas (UPC), ciclo **2026-02**.

Repositorio: https://github.com/MarcoGhoul/CC219-TP-TF-2026-2-CC92

## Objetivo

Aplicar técnicas de ciencia de datos sobre MovieLens Latest Small para responder
tres preguntas: (1) qué géneros se pueden identificar a partir de las etiquetas
textuales de una película; (2) qué películas tendrán mayor afinidad con un
usuario a partir de sus valoraciones y del contenido textual que prefiere; y
(3) si el contenido textual aporta valor frente a líneas base de popularidad y
filtrado colaborativo.

## Integrantes

- Piero Marcos Contreras Albornoz
- Enzo Daniel Medina Oropeza
- Frank Alexander Flores Peralta

## Datos

MovieLens Latest Small (GroupLens, Universidad de Minnesota), edición del
26 de septiembre de 2018: 9 742 películas, 100 836 valoraciones, 610 usuarios
y 3 683 etiquetas. El componente no estructurado es el texto de `tags.csv`.

## Metodología

1. **Carga e inspección** (`01_carga_inspeccion.ipynb`): tipos explícitos, calidad, diccionario de datos.
2. **EDA** (`02_eda_visualizacion.ipynb`): géneros, valoraciones, actividad, cobertura de etiquetas.
3. **Preprocesamiento** (`03_preprocesamiento.ipynb`): normalización Unicode, corpus por película, cobertura 15,0 %.
4. **Clasificación** (`04_modelizacion_clasificacion.ipynb`): TF-IDF + regresión logística, SVM, Naive Bayes y kNN en esquema One-vs-Rest; partición iterativa multietiqueta; calibración de umbral. Resultado: micro-F1 ≈ 0,53, macro-F1 ≈ 0,39.
5. **Recomendación** (`05_modelizacion_recomendacion.ipynb`): TF-IDF + perfil de usuario + similitud coseno; LSA; prior de popularidad; embeddings semánticos (SentenceTransformer); híbrido CF + géneros; comparación con popularidad y CF item-item; métricas Precision/Recall/NDCG/MAP, cobertura, diversidad y novedad. Resultado: CF item-item es el mejor (P@10 ≈ 0,10).
6. **Informe** (`generar_informe.py`): genera `TF_Informe_CONTRERAS_MEDINA_FLORES.docx`.

## Estructura

```text
├── data/
│   ├── raw/          # CSV originales y README.txt de GroupLens
│   └── processed/    # CSV limpios y corpus por película
├── code/
│   ├── src/          # Módulos reutilizables (config, data, evaluation, classification, recommenders)
│   ├── 01_*.ipynb ... 05_*.ipynb
│   ├── app.py        # Demo con Streamlit (opcional)
│   └── generar_informe.py
├── reports/
│   ├── figuras/      # Figuras del informe
│   └── tablas/       # Tablas de resultados
├── models/           # Artefactos serializados (joblib)
├── requirements.txt
└── README.md
```

## Cómo ejecutar

```bash
pip install -r requirements.txt
# Ejecutar los notebooks en orden desde code/:
jupyter notebook
# Generar el informe:
cd code && python generar_informe.py
# Demo opcional:
pip install streamlit && streamlit run code/app.py
```

## Entregable final

Carpeta `TF_CONTRERAS_MEDINA_FLORES/` y su archivo comprimido
`TF_CONTRERAS_MEDINA_FLORES.zip`, con subcarpetas `Código fuente` y `Dataset`,
y el informe `TF_Informe_CONTRERAS_MEDINA_FLORES.docx`.

## Conclusiones principales

- La clasificación multietiqueta de géneros a partir de etiquetas es viable pero
  limitada por la brevedad del texto (mediana de 2 tokens por película).
- El filtrado colaborativo item-item es el mejor recomendador; el contenido
  textual aporta explicabilidad y una mejora modesta sobre la popularidad, pero
  no supera al CF cuando existe historial.
- El corpus textual cubre solo el 15,0 % del catálogo, lo que limita el alcance
  del recomendador basado en contenido.

## Licencia

El código se distribuye bajo la licencia acordada por el equipo. MovieLens
conserva las condiciones de uso indicadas por GroupLens.

## Referencias

- UPC. *CC219-TP-TF-Enunciado-2026-02.docx*, ciclo 2026-02.
- GroupLens. MovieLens Latest Small: descripción y condiciones de uso.
- Harper, F. M., y Konstan, J. A. (2015). *The MovieLens Datasets: History and Context*. ACM TiiS, 5(4), 19.
