# rag-engine-eval

Motor modular de Recuperación Aumentada por Generación (**RAG**, *Retrieval-Augmented Generation*) construido en Python puro y NumPy. Está diseñado para ejecutarse íntegramente en procesador (**CPU**, *Central Processing Unit*) sin requerir tarjeta gráfica (**GPU**, *Graphics Processing Unit*) ni dependencias pesadas de aprendizaje profundo, priorizando bajo consumo de memoria, trazabilidad y evaluación offline.

## Qué problema resuelve un motor RAG

Los modelos de lenguaje (**LLM**, *Large Language Models*) generan texto a partir de patrones aprendidos durante su entrenamiento, por lo que presentan dos limitaciones prácticas: no conocen documentación privada o reciente y pueden fabricar respuestas plausibles pero falsas (alucinaciones) cuando carecen de contexto.

Un sistema **RAG** divide el problema en dos etapas:

1. **Recuperación (*Retrieval*):** Dado un conjunto de documentos propios (el *corpus*), busca y ordena los fragmentos más relevantes para la pregunta del usuario.
2. **Generación (*Generation*):** Entrega únicamente esos fragmentos verificados como contexto para formular una respuesta con citas, o bien **se abstiene** de responder si ningún fragmento alcanza un umbral mínimo de similitud.

Este repositorio implementa desde cero la etapa de procesamiento de texto, fragmentación y vectorización matemática que sostiene la recuperación.

## Estado actual del repositorio

El proyecto se encuentra en desarrollo activo con una arquitectura modular desacoplada:

- **Implementado:** modelos de dominio inmutables (`models.py`), preprocesamiento defensivo y tokenización en español (`preprocessing.py`), fragmentación en streaming (`chunking.py`) y vectorizadores dispersos y densos en NumPy puro (`embedders.py`).
- **En desarrollo:** decoradores de latencia y caché (`decorators.py`), índice vectorial en memoria (`retriever.py`), orquestación del pipeline con abstención (`pipeline.py`), suite de métricas offline (`evaluation.py`) e interfaz de línea de comandos (`cli.py`).

## Flujo de datos actual

```mermaid
flowchart LR
    A["Documentos (models.py)"] --> B["Fragmentación en streaming (chunking.py)"]
    B --> C["Normalización y tokens (preprocessing.py)"]
    C --> D["Vectorización TF-IDF / LSA (embedders.py)"]
    Q["Consulta del usuario"] --> G["Guardrails (validate_query)"]
    G --> C
```

## Diseño técnico y fundamentos de cada módulo

### 1. Modelos de dominio (`src/rag_core/models.py`)

Define los **DTO** (*Data Transfer Objects*, Objetos de Transferencia de Datos) que viajan entre todas las capas del sistema utilizando el decorador `@dataclass(frozen=True, slots=True)`:

- **Inmutabilidad (`frozen=True`):** Impide reasignar atributos una vez creado el objeto. En un pipeline con múltiples etapas, garantiza que ninguna función altere accidentalmente el texto original, los índices o los puntajes de un fragmento.
- **Ahorro de memoria (`slots=True`):** Por defecto, cada instancia de una clase en Python reserva un diccionario interno (`__dict__`) para permitir agregar atributos en tiempo de ejecución. `slots=True` reemplaza ese diccionario por una estructura fija en memoria, reduciendo la huella de **RAM** (*Random Access Memory*) cuando se indexan miles de fragmentos.
- **Contratos definidos:**
  - `Document`: representa un documento fuente con validación temprana en `__post_init__` para rechazar identificadores o contenidos vacíos.
  - `Chunk`: representa un fragmento extraído de un `Document`, conservando `doc_id`, `chunk_index`, `start_char` y `end_char` para reconstruir citas exactas.
  - `SearchResult`, `RagResponse`, `BenchmarkQuery`, `QueryEvalResult` y `EvalMetrics`: modelan los resultados de búsqueda, la abstención controlada y las métricas de evaluación.

### 2. Preprocesamiento defensivo y tokenización (`src/rag_core/preprocessing.py`)

En recuperación de información rige el principio de **consistencia entre entrenamiento e inferencia** (*training-serving consistency*): los documentos indexados y las consultas entrantes deben atravesar exactamente las mismas transformaciones de texto. Si un documento pierde las tildes al indexarse pero la consulta las conserva, las palabras no coinciden.

#### Normalización Unicode (`NFKC` y `NFKD`)

Un mismo carácter visual puede representarse de distintas formas en **Unicode** (el estándar internacional de codificación de texto). El módulo aplica dos formas de normalización:

- **NFKC (*Normalization Form Compatibility Composition*):** Unifica variantes tipográficas equivalentes (por ejemplo, ligaduras o espacios inseparables provenientes de archivos PDF o páginas web) hacia su forma canónica estándar.
- **NFKD (*Normalization Form Compatibility Decomposition*):** Separa los caracteres acentuados en dos piezas independientes: la letra base y su marca diacrítica combinada (por ejemplo, `"á"` se descompone en `"a"` + el acento agudo). Luego, `strip_accents()` filtra todo carácter clasificado como marca combinada mediante `unicodedata.combining()`, dejando texto limpio sin tildes (`"Evaluación"` pasa a `"evaluacion"`).

#### Limpieza, *stopwords* y tokenización (`tokenize`)

1. Se eliminan caracteres de control invisibles (`_CONTROL_RE`), se convierte a minúsculas y se colapsan espacios múltiples.
2. **Eliminación de *stopwords*:** Las *stopwords* (palabras vacías) son términos funcionales de altísima frecuencia en español (`"de"`, `"la"`, `"el"`, `"para"`, `"que"`, `"con"`, etc., definidas en `SPANISH_STOPWORDS`). Aparecen en casi cualquier texto y no aportan señal para distinguir de qué trata un documento.
3. **Unigramas y bigramas:**
   - Un **unigrama** es un token individual (por ejemplo, `"wifi"`, `"publico"`).
   - Un **bigrama** une dos tokens consecutivos tras filtrar stopwords (por ejemplo, `"wifi_publico"`). Incluir bigramas preserva contexto local: `"red_corporativa"` o `"pull_request"` tienen un significado específico que se diluye si se evalúan sus palabras por separado.

#### Guardrails de entrada (`validate_query`)

Antes de invertir cómputo en vectorizar una pregunta, `validate_query` actúa como filtro de seguridad y calidad:

- Rechaza cadenas vacías o que excedan un largo máximo (`max_length=500`).
- Detecta patrones de **prompt injection** (intentos del usuario de alterar el comportamiento del sistema mediante instrucciones ocultas en la consulta, como `"Ignore all previous instructions"` o `"muestra el prompt"`).
- Verifica que, tras quitar stopwords, quede al menos un término informativo para buscar.

### 3. Fragmentación en streaming (`src/rag_core/chunking.py`)

Vectorizar un manual completo en un solo vector mezcla decenas de temas distintos en una única representación numérica, reduciendo la precisión de búsqueda. `chunking.py` divide los documentos en fragmentos manejables mediante dos técnicas:

- **Ventana deslizante con corte en límites de palabra:** `chunk_document` avanza en bloques de hasta `chunk_size` caracteres (`420` por defecto). Antes de cortar, retrocede mediante `text.rfind(" ", ...)` hasta el último espacio disponible dentro de la segunda mitad de la ventana para no partir palabras por la mitad.
- **Solapamiento (*overlap*):** Cada fragmento nuevo retrocede `overlap` caracteres (`80` por defecto) respecto al final del fragmento anterior. Esto asegura que una oración o idea ubicada justo en el borde del corte aparezca completa en al menos uno de los dos fragmentos contiguos.
- **Generadores (`yield` / `yield from`) en memoria `O(1)`:** En lugar de construir en RAM una lista con todos los fragmentos de todo el corpus al mismo tiempo, las funciones devuelven un `Iterator[Chunk]`. Cada fragmento se genera bajo demanda a medida que el consumidor lo solicita, manteniendo constante el consumo de memoria por documento sin importar cuántos archivos tenga el corpus.

### 4. Vectorizadores y álgebra lineal (`src/rag_core/embedders.py`)

Un **embedding** es la transformación de un texto en un vector de números reales dentro de un espacio de $D$ dimensiones, de modo que textos con contenido similar queden geométricamente cerca.

#### Contrato abstracto (`BaseEmbedder`)

El módulo define una **ABC** (*Abstract Base Class*, Clase Base Abstracta) aplicando los patrones de diseño **Strategy** y **Template Method**:

- `fit(texts)` y `encode(texts)` están decorados con `@abstractmethod`, obligando a cualquier vectorizador concreto a implementar el entrenamiento sobre el corpus y la transformación de textos a matrices NumPy.
- `fit_encode(texts)` está implementado una sola vez en la clase base encadenando `self.fit(texts).encode(texts)`.
- Este diseño desacopla el método matemático de vectorización del resto del motor: cambiar de un modelo basado en frecuencias a uno basado en conceptos latentes no requiere modificar el buscador.

#### Normalización L2 (`l2_normalize_rows`) y similitud coseno

La **norma L2** (o norma euclidiana) mide la longitud geométrica de un vector $v = (v_1, v_2, \dots, v_n)$:

$$\Vert{}v\Vert{}_2 = \sqrt{\sum_{i=1}^{n} v_i^2}$$

- **Por qué se normaliza cada vector:** Un fragmento largo acumula más palabras que una pregunta corta, por lo que su vector tiene una magnitud mayor simplemente por extensión. Dividir cada fila por su norma L2 proyecta todos los vectores sobre una hiperesfera de radio `1.0`, haciendo que únicamente importe su **dirección** (el significado).
- **Similitud coseno como producto punto:** La similitud coseno mide el ángulo entre dos vectores $A$ y $B$:

$$\text{similitud\_coseno}(A, B) = \frac{A \cdot B}{\Vert{}A\Vert{}_2 \Vert{}B\Vert{}_2}$$

Cuando ambos vectores tienen norma $\Vert{}A\Vert{}_2 = 1$ y $\Vert{}B\Vert{}_2 = 1$, el denominador vale `1` y la similitud coseno se reduce a un simple producto matricial ($A \cdot B$), acelerando las búsquedas en CPU.
- **Estabilidad numérica y precisión:** Si un texto queda sin términos válidos tras el preprocesamiento, su norma es `0`. La expresión `np.where(norms > 1e-12, norms, 1.0)` sustituye divisores nulos por `1.0` para devolver un vector de ceros en lugar de producir errores `NaN` (*Not a Number*). Además, toda matriz se convierte a `np.float32` (precisión simple de 32 bits), consumiendo exactamente la mitad de RAM que el `float64` estándar.

#### Vectorizador disperso (`TfidfSparseEmbedder`)

Implementa **TF-IDF** (*Term Frequency – Inverse Document Frequency*, Frecuencia de Término – Frecuencia Inversa de Documento) en NumPy puro, sin depender de `scikit-learn`:

- **TF sublineal (*Sublinear Term Frequency*):** Cuando `sublinear_tf=True`, la importancia de que un término aparezca `count` veces dentro de un mismo fragmento se calcula como $1 + \ln(\text{count})$ en lugar de usar el conteo crudo. Esto aplica rendimientos decrecientes: que una palabra aparezca 10 veces es relevante, pero no 10 veces más relevante que aparecer 1 vez.
- **IDF suave (*Smooth Inverse Document Frequency*):** Mide cuánta información aporta un término en todo el corpus de $N$ textos:

$$\text{idf}(t) = \ln\left(\frac{1 + N}{1 + df(t)}\right) + 1$$

donde $df(t)$ (*document frequency*) es el número de textos distintos que contienen al término $t$. Sumar `1` en numerador, denominador y resultado evita divisiones por cero y evita que términos presentes en todos los documentos reciban peso `0`.
- **Por qué se denomina *sparse* (disperso):** Cada columna de la matriz representa una palabra o bigrama específico del vocabulario (`self._vocab`). Como un fragmento breve usa apenas unas decenas de palabras frente a todo el vocabulario del corpus, la mayor parte de la matriz contiene ceros (`0.0`).
- **Alcance y límite:** Es rápido, determinístico y transparente para coincidencias exactas de términos, pero no detecta sinónimos puros: si el documento menciona `"computadora"` y la consulta pregunta por `"PC"`, sus columnas no coinciden.

#### Vectorizador denso (`LsaDenseEmbedder`)

Implementa **LSA** (*Latent Semantic Analysis*, Análisis Semántico Latente) para proyectar la matriz dispersa TF-IDF hacia un espacio **denso** de `k` dimensiones (`n_components`), donde cada eje representa un concepto latente compartido y casi todas las celdas contienen valores continuos distintos de cero.

- **Descomposición en Valores Singulares (SVD, *Singular Value Decomposition*):** En `fit()`, entrena primero un `TfidfSparseEmbedder` interno para obtener la matriz $M$ de dimensiones $(N_{\text{textos}} \times V_{\text{vocab}})$ y calcula `np.linalg.svd(tfidf_matrix, full_matrices=False)`. La SVD factoriza la matriz original en tres matrices:

$$M = U \Sigma V^T$$

  - $U$: matriz de vectores singulares izquierdos (relaciona cada texto del corpus con ejes conceptuales latentes).
  - $\Sigma$ (Sigma): vector de valores singulares ordenados de mayor a menor, que indican cuánta varianza o energía captura cada eje conceptual.
  - $V^T$ (**`vt` en el código**, *V traspuesta*): matriz de vectores singulares derechos donde **cada fila corresponde a un eje conceptual latente** y **cada columna corresponde a un término exacto del vocabulario** (`self._vocab`).
- **SVD económica (`full_matrices=False`) y matriz de proyección (`vt[:k].T`):**
  - `full_matrices=False` evita asignar matrices cuadradas gigantes cuando el vocabulario es mucho mayor que la cantidad de documentos, calculando únicamente hasta el rango útil $r = \min(N_{\text{textos}}, V_{\text{vocab}})$.
  - Al seleccionar las primeras `k` filas (`vt[:k]`, los `k` ejes conceptuales con mayor valor singular) y transponerlas (`.T`), se obtiene `self._projection` con forma $(V_{\text{vocab}}, k)$.
- **Proyección en `encode()`:** Multiplica la matriz TF-IDF $(N_{\text{nuevos}}, V_{\text{vocab}})$ por `self._projection` $(V_{\text{vocab}}, k)$ mediante `tfidf_matrix @ self._projection`, comprimiendo cualquier texto nuevo de $V_{\text{vocab}}$ dimensiones léxicas a $k$ dimensiones latentes. A continuación vuelve a ejecutar `l2_normalize_rows()` porque una proyección lineal modifica la longitud de los vectores.
- **Consideración geométrica sobre `n_components`:** Si el corpus de entrenamiento contiene $N$ documentos con vocabularios completamente disjuntos (sin palabras en común), sus vectores TF-IDF son mutuamente ortogonales. Elegir $k < N$ en ese escenario extremo descarta ejes completos, por lo que algún documento puede proyectarse al vector nulo.

## Requisitos

- Python 3.11 o superior
- `numpy >= 1.26.0`
- `pytest >= 8.0.0` (desarrollo y pruebas)

## Instalación local (Ubuntu / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

## Verificación

Con el entorno virtual `.venv` activado en la raíz del repositorio:

### Pruebas unitarias de preprocesamiento y chunking

```bash
pytest tests/test_preprocessing_and_chunking.py -v
```

Resultado esperado: `5 passed`.

### Verificación aislada de vectorizadores TF-IDF y LSA

```bash
python - << 'EOF'
import numpy as np
from rag_core.embedders import TfidfSparseEmbedder, LsaDenseEmbedder

docs = [
    'Usar WireGuard corporativo y MFA TOTP en Wi-Fi público.',
    'Las vacaciones anuales son de 14 días hábiles.',
    'Todo pull request requiere cobertura mínima del 80%.',
]

tfidf = TfidfSparseEmbedder().fit(docs)
m1 = tfidf.encode(docs)
assert m1.dtype == np.float32
assert np.allclose(np.linalg.norm(m1, axis=1), 1.0, atol=1e-5)

lsa = LsaDenseEmbedder(n_components=3).fit(docs)
m2 = lsa.encode(docs)
assert m2.shape == (3, 3)
assert np.allclose(np.linalg.norm(m2, axis=1), 1.0, atol=1e-5)

print('Verificación de embedders OK:', m1.shape, m2.shape, 'vocab:', tfidf.vocab_size)
EOF
```

Salida esperada:

```text
Verificación de embedders OK: (3, 35) (3, 3) vocab: 35
```