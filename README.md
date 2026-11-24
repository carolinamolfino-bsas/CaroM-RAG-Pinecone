# CaroM - Pre-entrega 4: Sistema RAG escalable en la nube con Pinecone
[![Python Tests](https://github.com/carolinamolfino-bsas/CaroM-RAG-Pinecone/actions/workflows/tests.yml/badge.svg)](https://github.com/carolinamolfino-bsas/CaroM-RAG-Pinecone/actions/workflows/tests.yml)

Módulo de recuperación escalable en Python 3.12:

- **Ingesta** de documentos técnicos (Markdown, PDF y JSON) a un índice **Pinecone Serverless**, con metadatos avanzados: fuente, página, categoría y etiquetas.
- **Recuperador híbrido**: BM25 (léxico) + búsqueda vectorial en Pinecone, combinados con `EnsembleRetriever` en la clase `RAGSystem`.
- **Evaluación** con un *Golden Set*: Precision@5, Recall@5 y MRR, comparando el modo híbrido con BM25 solo y con el vectorial solo.

Solo necesita una **API key gratuita de Pinecone**. Los embeddings también los genera Pinecone (`llama-text-embed-v2`), así que no hace falta una key de OpenAI.

```
data/ (md, pdf, json) ──► chunks de 600 tokens ──► embeddings ──► Pinecone Serverless
                                                                   índice · namespace "fastapi-es"
                                                                   texto + metadatos en cada vector
                                                                          │
pregunta ─┬─► BM25Retriever   (corpus leído del mismo índice) ─┐          │
          └─► Pinecone        (similitud coseno) ◄─────────────┼──────────┘
                                                               ▼
                                     EnsembleRetriever (Reciprocal Rank Fusion) ──► top-5
```

## Estructura

```
CaroM-RAG-Pinecone/
├── data/                  # Dataset: documentación oficial de FastAPI en español (MIT)
│   ├── <categoria>/*.md|.pdf|.json
│   ├── catalogo.json      # título y etiquetas de cada documento
│   └── LICENSE-FastAPI.txt
├── setup_index.py         # 1. Crea o verifica el índice Serverless
├── ingest.py              # 2. Carga, chunking por tokens y upsert a Pinecone (sincroniza cambios)
├── retriever.py           # 3. RAGSystem: EnsembleRetriever BM25 + Pinecone (también es CLI)
├── evaluate.py            # 4. Precision@5 / Recall@5 / MRR con el golden set
├── evals/golden_set.json  # 12 preguntas con su documento esperado
├── config.py · errores.py # configuración validada (.env) y excepciones
├── scripts/preparar_dataset.py   # regenera data/ desde el repo de FastAPI
├── tests/                 # 38 tests offline (Pinecone simulado en memoria)
└── .github/workflows/tests.yml
```

## Dataset

Son 14 páginas del tutorial oficial de **FastAPI en español**, tomadas de su repositorio. La licencia MIT se conserva en `data/LICENSE-FastAPI.txt`. Están organizadas en carpetas por categoría:

| Categoría | Documentos | Formato |
|---|---|---|
| parametros | path-params, query-params, query-params-str-validations | Markdown |
| cuerpo | body, body-nested-models | Markdown |
| respuestas | response-model, response-status-code | Markdown |
| errores | handling-errors | **JSON** (una entrada por sección) |
| dependencias · seguridad | dependencies · security | Markdown |
| operaciones | background-tasks, middleware, cors | Markdown |
| pruebas | testing | **PDF** (3 páginas) |

Se eligió documentación técnica con muchos identificadores (`response_model_exclude_unset`, `CORSMiddleware`, `HTTPException`) porque es justo donde la búsqueda híbrida marca diferencia. El PDF y el JSON se generaron a partir de esas mismas páginas con `scripts/preparar_dataset.py`, para demostrar los tres formatos que acepta la ingesta.

## Cómo replicar el índice

### 1. Instalación

```bash
git clone https://github.com/carolinamolfino-bsas/CaroM-RAG-Pinecone.git
cd CaroM-RAG-Pinecone
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt      # Windows
# Linux/macOS: .venv/bin/python -m pip install -r requirements-dev.txt
```

### 2. API key de Pinecone (gratis)

1. Creá una cuenta en https://app.pinecone.io. El plan **Starter** es gratuito.
2. En **API Keys**, copiá la key.
3. Copiá `.env.example` como `.env` y pegala en `PINECONE_API_KEY`.

### 3. Crear el índice Serverless

```bash
python setup_index.py
```

Crea el índice `carom-rag-fastapi`: Serverless, `aws/us-east-1` (la región del plan gratuito), métrica coseno y **1024 dimensiones**, que es la dimensión de `llama-text-embed-v2`. Si el índice ya existe, verifica que su dimensión coincida con el modelo de embeddings y frena con un error claro si no. Es el error común de "mismatch de dimensiones".

### 4. Ingesta

```bash
python ingest.py               # sube los 14 documentos al namespace "fastapi-es"
python ingest.py               # segunda vez: "Sin cambios (14)", no recalcula embeddings
python ingest.py --ver-chunks  # muestra los fragmentos (tokens, categoría, página, sección)
python ingest.py --rebuild     # vacía el namespace y vuelve a subir todo
```

### 5. Buscar

```bash
python retriever.py "¿Cómo devuelvo un error 404 si un ítem no existe?"
python retriever.py "response_model_exclude_unset" --modo bm25
python retriever.py "validar un parámetro" --categoria parametros
```

Cada resultado indica su fuente, su página o sección, y de qué recuperador vino: BM25, vectorial o ambos, con su posición en cada ranking.

### 6. Evaluar

```bash
python evaluate.py --guardar ejemplos/evaluacion_pinecone.json
```

## Uso desde código

```python
from dotenv import load_dotenv
from config import Settings
from retriever import RAGSystem, Modo

load_dotenv()
rag = RAGSystem(Settings.from_env())
for r in rag.buscar("¿Cómo uso TestClient?"):                 # top-5 híbrido
    print(r.posicion, r.fuente, r.pagina, r.seccion, r.origen)

rag.buscar("CORS", modo=Modo.BM25)                            # sólo léxico
rag.buscar("validación", categoria="parametros")              # filtro por metadata
# dentro de una función async:  await rag.abuscar("¿Cómo uso TestClient?")
```

## Evaluación: Precision@5 y Recall@5

`evals/golden_set.json` tiene **12 preguntas**, más que las 5 que pide la consigna, en el formato `{"pregunta", "documento_id_esperado", "tipo"}`. Son de dos tipos:

- **`termino_exacto`** (6): nombran un identificador (`TestClient`, `HTTPException`, `max_length`...). Es donde BM25 suele ganar.
- **`parafrasis`** (6): describen la necesidad con otras palabras, por ejemplo "enviar un correo después de responder" en lugar de `BackgroundTasks`. Es donde suele ganar la búsqueda vectorial.

Un fragmento recuperado es **relevante** si pertenece al documento esperado.

| Métrica | Qué mide |
|---|---|
| **Recall@5** | ¿Está el documento correcto entre los 5 recuperados? (1 o 0 por pregunta) |
| **Precision@5** | ¿Qué proporción de los 5 fragmentos son del documento correcto? |
| **MRR** | 1 / posición del primer fragmento relevante (1,0 si sale primero) |
| **Techo P@5** | Precisión máxima posible: si el documento correcto tiene solo 2 fragmentos, P@5 no puede superar 0,40 |

El reporte compara **híbrido vs. BM25 vs. vectorial** y desglosa el Recall por tipo de pregunta. Así se ve qué aporta cada recuperador.

### Resultados

> Pendiente: se completa con la corrida real contra Pinecone (`python evaluate.py --guardar ejemplos/evaluacion_pinecone.json`).

## Decisiones de diseño

**Ingesta inteligente.** Cada vector guarda el **texto completo del fragmento en su metadata** (`text`), junto con `documento_id`, `fuente`, `formato`, `categoria`, `etiquetas`, `titulo`, `seccion`, `pagina` (solo en PDF), `chunk`, `tokens`, `embedding_id` y una `firma`. La búsqueda devuelve el contenido sin consultar otra base de datos. Pinecone no acepta valores nulos en la metadata, así que los campos que no aplican se omiten.

**Sincronización en vez de re-subir todo.** Los ids son estables (`documento#n`). La `firma` combina el hash del archivo, el modelo de embeddings y los parámetros de chunking, y se guarda en cada fragmento. Al volver a correr la ingesta:
- un documento **sin cambios** se saltea, sin recalcular embeddings;
- uno **modificado** se reemplaza, borrando antes sus fragmentos viejos;
- uno **eliminado** de `data/` se borra del índice.

**Namespaces.** Todo vive en el namespace `fastapi-es` (configurable). Otro dataset u otro cliente usa su propio namespace en el mismo índice, sin mezclar resultados. Un test lo verifica.

**Chunking.** `RecursiveCharacterTextSplitter` de 600 tokens con 80 de overlap, medidos con `tiktoken` y validados entre 500 y 800. Corta primero antes de cada encabezado de Markdown, después por párrafos y oraciones. El PDF se divide por página, así cada fragmento conserva su número de página. El JSON se divide por sección.

**Embeddings.** Por defecto se usa `llama-text-embed-v2` alojado en Pinecone: es multilingüe (incluye español), de 1024 dimensiones y admite **2048 tokens por entrada**. Se descartó `multilingual-e5-large` porque corta en 507 tokens y truncaría fragmentos de 600. También se puede usar Ollama (`bge-m3`) u OpenAI (`text-embedding-3-small`, 1536 dimensiones). El modelo usado queda grabado en cada vector, y si se consulta con otro, `RAGSystem` lo rechaza (`EmbeddingMismatchError`).

**Recuperador híbrido (`RAGSystem`).**
- **BM25** usa un tokenizador en español: minúsculas, sin tildes ni stopwords, conserva identificadores como `response_model` y además los parte en sus piezas.
- El **corpus de BM25 se lee del mismo índice de Pinecone**, no de una copia local. Así los dos recuperadores trabajan siempre sobre los mismos fragmentos.
- Cada recuperador aporta 10 candidatos. `EnsembleRetriever` los fusiona con *Reciprocal Rank Fusion* (pesos 0,5 / 0,5, configurables con `PESO_BM25`), deduplicando por `chunk_id`, y se devuelven los **top-5**.
- La búsqueda corre BM25 y Pinecone **una sola vez** por pregunta y arma los tres rankings (híbrido, BM25 y vectorial) para la evaluación.
- El filtro `--categoria` se aplica en los dos recuperadores: un filtro de metadata `{"categoria": {"$eq": ...}}` en Pinecone y un BM25 sobre el subconjunto.

**Excepciones acotadas** (devolución de la Entrega 1). Solo se capturan los errores esperables de servicios externos: Pinecone, Ollama, OpenAI y red, definidos en `errores.py`. Un error de programación **no** se convierte en "error controlado" y se ve con su traceback. Hay un test para cada caso.

**Repo autocontenido** (devolución de la Entrega 3). No depende de las entregas anteriores ni de ningún repo vía `git`: se instala solo con `pip install -r requirements.txt`.

**Sobre preguntas trampa** (devolución de la Entrega 3). Esta entrega es de **recuperación**: devuelve fragmentos, no genera respuestas, así que no hay alucinaciones que probar. En su lugar, el golden set mezcla preguntas fáciles para un recuperador y difíciles para el otro (identificadores exactos y paráfrasis), y la evaluación muestra cómo le va a cada uno.

**Nota sobre `langchain-community`.** `BM25Retriever` (que pide la consigna) sigue estando en `langchain-community`, paquete que LangChain anunció que va a retirar. Se usa con versión acotada (`<0.5`). `EnsembleRetriever` viene de `langchain-classic`.

## Tests y CI

```bash
python -m pytest -q   # 38 tests, sin red ni API keys
ruff check .
mypy
```

Los tests usan un **Pinecone simulado en memoria** (mismos métodos que el SDK: `upsert`, `query`, `fetch`, `list`, `delete`) y embeddings determinísticos. Cubren:

- el dataset en sus tres formatos y la metadata válida para Pinecone;
- la creación y verificación del índice, incluido el mismatch de dimensiones;
- la ingesta idempotente: documento sin cambios, modificado y eliminado, más `--rebuild` y namespaces;
- el recuperador: top-5, los tres modos, el filtro por categoría, la versión async y la protección de embeddings;
- las excepciones acotadas y las métricas de evaluación;
- que los scripts sin API key fallen con un mensaje claro.

GitHub Actions corre ruff, mypy y pytest en cada push.
