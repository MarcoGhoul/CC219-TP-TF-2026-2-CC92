# Sistema de clasificación y recomendación de películas con MovieLens

**Trabajo final** del curso **CC219 – Aplicaciones de Data Science**, Universidad Peruana de Ciencias Aplicadas (UPC), ciclo **2026-02**.

## Descripción y objetivo

Este proyecto desarrolla un sistema de clasificación y recomendación de películas con **MovieLens**. Carga y prepara datos históricos de valoraciones, películas y etiquetas libres; realiza análisis exploratorio; entrena clasificadores multietiqueta de géneros; y publica resultados reproducibles y explicables.

El objetivo es utilizar procesamiento de lenguaje natural (NLP) para identificar géneros a partir de etiquetas y recomendar películas acordes con los intereses del usuario.

## Datos

Utilizaremos **MovieLens Latest Small**, publicado por GroupLens, de la Universidad de Minnesota. La ficha corresponde a la edición generada el 26 de septiembre de 2018.

| Campo | Valor |
| --- | --- |
| Fuente | GroupLens — Universidad de Minnesota. |
| Dataset | MovieLens Latest Small (`ml-latest-small`). |
| Archivos originales | `movies.csv`, `ratings.csv`, `tags.csv` y `links.csv`. |
| Tamaño | 100 836 valoraciones, 9 742 películas, 610 usuarios y 3 683 asignaciones de etiquetas. |
| Período de las interacciones | Del 29 de marzo de 1996 al 24 de septiembre de 2018. |
| Formato | Archivos CSV codificados en UTF-8. |
| Información de películas | Identificador, título y géneros. |
| Información de usuarios | Identificadores anónimos y sus interacciones con películas. |
| Valoraciones | Calificaciones de 0,5 a 5 estrellas, con incrementos de 0,5. |
| Contenido textual | Etiquetas libres de usuarios: palabras o frases breves que describen películas. |
| Relación entre archivos | `movieId` identifica películas; `userId` relaciona valoraciones y etiquetas por usuario. |
| Descarga | [MovieLens Latest Datasets](https://grouplens.org/datasets/movielens/latest/). |

El componente no estructurado del proyecto será el texto de `tags.csv`. MovieLens Latest Small no contiene sinopsis. Durante el EDA identificaremos qué películas tienen etiquetas y delimitaremos el catálogo del recomendador textual a las que dispongan de texto utilizable; reportaremos su cobertura respecto del catálogo completo.

## Herramientas y técnicas

| Herramienta o técnica | Qué haremos |
| --- | --- |
| Python | Programar la carga, limpieza y análisis exploratorio de los datos. |
| pandas y NumPy | Cargar, relacionar y preparar los archivos de MovieLens. |
| Matplotlib y seaborn | Graficar géneros, valoraciones, actividad de usuarios y disponibilidad de etiquetas. |
| TF-IDF con scikit-learn | Representar las etiquetas agrupadas por película. |
| Similitud coseno | Calcular la afinidad entre perfiles de preferencias y películas. |
| Regresión logística multietiqueta | Clasificar géneros a partir de etiquetas textuales. |
| Jupyter Notebook | Documentar carga, preparación, EDA y modelización. |
| Git y GitHub | Organizar el código y registrar los aportes del equipo. |

## Contenido del trabajo final

| Punto obligatorio | Qué desarrollaremos |
| --- | --- |
| **1. Descripción del caso de uso** | Explicaremos el problema de descubrir películas acordes con los gustos del usuario, fundamentaremos su relevancia con fuentes y plantearemos las preguntas de clasificación y predicción. |
| **2. Descripción del dataset** | Documentaremos el origen de MovieLens, sus archivos, variables, tamaño, relaciones, condiciones de uso y contenido textual. |
| **3. Análisis exploratorio de datos (EDA)** | Cargaremos los archivos, inspeccionaremos faltantes y duplicados, relacionaremos películas con interacciones, normalizaremos las etiquetas y elaboraremos gráficos con su interpretación. |
| **4. Modelización** | Se entrenan y comparan cuatro clasificadores multietiqueta, se calibra el umbral de decisión y se implementa el perfil textual basado en valoraciones favorables. |
| **5. Publicación de resultados** | Se presentan métricas globales y por género, tablas comparativas, intervalos de confianza y explicabilidad mediante tokens. |

### Preguntas del proyecto

1. **Clasificación:** ¿Qué géneros podemos identificar en una película a partir de las etiquetas textuales asignadas por los usuarios? Para esta tarea, los géneros serán las etiquetas objetivo, no las variables de entrada.
2. **Predicción de relevancia:** ¿Qué películas tendrán mayor afinidad con un usuario a partir de sus valoraciones anteriores y del contenido textual de las películas que prefiere?
3. **Comparación de modelos:** ¿Qué algoritmo ofrece el mejor equilibrio entre micro-F1, macro-F1 y recuperación de géneros minoritarios?

La clasificación utiliza TF-IDF sobre etiquetas normalizadas y una partición multietiqueta iterativa. La predicción considera solo valoraciones históricas disponibles para construir perfiles, excluye películas ya vistas y emplea Precision@K y Recall@K.

## Resultados principales

- El mejor modelo final calibrado es **Naive Bayes multinomial** con umbral 0,10.
- **Micro-F1:** 0,5133; intervalo bootstrap 95 %: 0,4913–0,5371.
- **Macro-F1:** 0,4394.
- Hamming loss: 0,2071.
- Exactitud de subconjunto: 0,0342.
- Top-3: precisión 0,5000 y recall 0,5527.

Los géneros frecuentes y discriminativos presentan mejores resultados. Drama, Comedy, Sci-Fi, Animation, Horror y War superan un F1 de 0,50, mientras que los géneros con muy pocos ejemplos siguen siendo difíciles de identificar.

## Conclusiones

La clasificación multietiqueta a partir de etiquetas breves es viable, aunque limitada por la escasa cobertura textual y el desbalance entre géneros. La calibración del umbral mejora la recuperación de clases minoritarias. Como trabajo futuro se recomienda incorporar embeddings o modelos preentrenados, ampliar el texto con metadatos y ejecutar una evaluación temporal completa del recomendador.

## Integrantes y distribución del trabajo

| Sección del informe | Responsable principal | Entregables |
| --- | --- | --- |
| **1. Descripción del caso de uso** | **Piero Marcos Contreras Albornoz** | Planteamiento del problema, justificación de su relevancia con fuentes citadas, y redacción de las 2 preguntas de clasificación/predicción. |
| **2. Descripción del dataset** | **Piero Marcos Contreras Albornoz** | Ficha y diccionario de datos de MovieLens (origen, archivos, variables, tamaño, período, relaciones entre tablas y condiciones de uso). |
| **3. Análisis Exploratorio de Datos (EDA) y Preparación de Datos** | **Enzo Daniel Medina Oropeza - Frank Alexander Flores Peralta** | Carga e inspección de `movies.csv`, `ratings.csv` y `tags.csv`; tratamiento de faltantes/duplicados; normalización de las etiquetas de texto; gráficos (géneros, valoraciones, cobertura de etiquetas) con su interpretación. |
| **4. Propuesta de Modelización** | **Piero Marcos Contreras Albornoz** (coordina), con aportes de Frank y Enzo | Descripción de TF-IDF + similitud coseno para recomendar películas y de regresión logística multietiqueta para clasificar géneros; diseño de la separación de datos y métricas previstas (F1, Precision@K, Recall@K), sin entrenar modelos todavía. |

Los tres integrantes revisaremos los resultados del EDA, las preguntas y la propuesta metodológica. Cada integrante documentará su aporte y participará en la revisión del informe y la exposición.

## Cómo clonar el repositorio

Para trabajar en el proyecto, cada integrante debe **clonar** el repositorio (no crear uno nuevo con `git init`) para compartir el mismo historial de cambios:

```bash
git clone https://github.com/TU-USUARIO/CC219-TP-TF-2026-2-CC92.git
cd CC219-TP-TF-2026-2-CC92
```

Luego instala las dependencias del proyecto:

```bash
pip install -r requirements.txt
```

Antes de empezar a trabajar cada día, trae los últimos cambios del equipo:

```bash
git pull origin main
```

Y al terminar tus cambios, súbelos con:

```bash
git add .
git commit -m "Describe brevemente tu cambio"
git push origin main
```

## Estructura del proyecto

```text
├── data/
│   ├── raw/                         # Dataset original y condiciones de uso
│   └── processed/                   # Dataset limpio y preparado
├── code/
│   ├── 01_carga_inspeccion.ipynb    # Carga de movies.csv, ratings.csv y tags.csv; inspección inicial
│   ├── 02_eda_visualizacion.ipynb   # Entendimiento de los datos: distribución de géneros, valoraciones, cobertura de etiquetas 
│   ├── 03_preprocesamiento.ipynb    # Preparación de los datos: limpieza y normalización de etiquetas
│   └── 04_modelizacion_clasificacion.ipynb
├── models/
│   └── clasificador_generos.joblib
├── reports/
│   ├── figuras/
│   └── tablas/
├── requirements.txt                 # Dependencias utilizadas
├── .gitignore                       # Exclusiones de Git
└── README.md                        # Documentación del trabajo final
```

La estructura conserva las carpetas obligatorias `data`, `code`, `reports` y `models`. El nombre del repositorio se mantiene según el enunciado del curso.

## Licencia y referencias

El código fuente de este proyecto se publica bajo licencia MIT. Los datos MovieLens se usan según las condiciones de uso y atribución indicadas por GroupLens en su documentación original.

- UPC. *CC219-TP-TF-Enunciado-2026-02.docx*, ciclo 2026-02.
- GroupLens. [MovieLens Latest Small: descripción y condiciones de uso](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html).
- Harper, F. M., y Konstan, J. A. (2015). *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems, 5(4), artículo 19. https://doi.org/10.1145/2827872
