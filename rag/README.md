# Fase 3 — Conocimiento: respuestas sobre la normativa, con citas

**Endpoint:** `POST /rag` · **Configuración servida:** chunking estructural, retriever híbrido
con λ = 0,3 y filtro por acuerdo; generador Qwen3-1.7B sin thinking

La base de conocimiento responde lo que las herramientas no dan: plazos, tolerancias, pruebas
de origen, el REX. Cada respuesta cita los fragmentos en los que se apoya, y si el corpus no
tiene la respuesta, lo dice.

## Resultados

Respuestas correctas en el conjunto dorado de 64 preguntas:

| Variante | Con respuesta (58) | Sin respuesta (6): «no lo sé» | Total |
|---|---|---|---|
| Mismo modelo sin RAG | 0 | 5 | 8 % |
| BM25 | 43 | 1 | 69 % |
| Denso | 50 | 4 | 84 % |
| **Híbrido con filtro por acuerdo** | **49** | **4** | **83 %** |

Recuperación de la configuración servida: Recall@5 = 0,905 y MRR = 0,726.

## Cómo está construido

- **Corpus** (`sources.py`, `download.py`): 29 documentos de 14 fuentes, con los capítulos de
  origen de seis acuerdos (EUR-Lex, vía Cellar), las notas explicativas de la Nomenclatura
  Combinada y guías de la Comisión y de la AEAT. `download.py` lo reconstruye y comprueba las
  huellas de `sources.lock.json`. Licencias: Decisión 2011/833/UE y condiciones de reutilización
  de la AEAT, citando la fuente.
- **Chunking** (`chunking.py`, `strategies.py`): recursivo, recursivo de 1.500 caracteres,
  semántico (umbral 0,7, justificado en `reports/phase3_semantic_distances.png`) y estructural,
  que corta por artículo, nota o pregunta. Gana el estructural. Todos llevan una cabecera
  `[documento › sección]`, que es lo que más pesa en la recuperación.
- **Retrievers** (`retriever.py`, `embed.py`): BM25, denso con Qwen3-Embedding-0.6B e índice
  persistido en `index/`, e híbrido `λ·BM25 + (1-λ)·denso` con puntuaciones reescaladas.
  λ = 0,3 se eligió por MRR y se comprobó en 200 particiones del dorado
  (`reports/phase3_eval_lambda.png`).
- **Filtro por acuerdo** (`agreements.py`): si la pregunta nombra un acuerdo, se descartan los
  pasajes de los demás antes del top 5.
- **Generación con citas** (`generate.py`): pasajes numerados, reglas en el mensaje de sistema y
  una frase fija cuando nada responde. `extract_citations` solo acepta fragmentos devueltos, así
  que toda cita existe.
- **Conjunto dorado** (`gold/gold.jsonl`): 64 preguntas escritas leyendo el corpus, cada una con
  la cita literal que la responde, de modo que sirve para cualquier chunking.

## Ficheros

| Fichero | Qué es |
|---|---|
| `sources.py`, `download.py`, `sources.lock.json` | Fuentes del corpus, descarga reproducible y huellas |
| `ingest.py` | Lee PDF, Markdown, texto y HTML |
| `chunking.py`, `strategies.py` | Las cuatro estrategias de troceado |
| `embed.py`, `retriever.py`, `agreements.py` | Embeddings, los tres retrievers y el filtro por acuerdo |
| `generate.py` | Prompt aumentado, generación y citas; detrás de `POST /rag` |
| `evaluate.py`, `evaluate_generation.py`, `evaluate_filter.py` | Recall@k y MRR, respuestas correctas y efecto del filtro |
| `semantic_analysis.py`, `ablations.py`, `rerank.py` | Umbral del semántico, cabecera e instrucción, y reranker |
| `gold/` | Conjunto dorado |
| `corpus/`, `index/` | Corpus e índice, fuera de git y regenerables |

## Cómo se ejecuta

Los comandos completos están en [`docs/fase3_reproducir.md`](../docs/fase3_reproducir.md):

```bash
uv run python -m rag.download                 # corpus (cuatro guías se descargan a mano)
uv run python -m rag.evaluate                 # chunkings, retrievers y barrido de λ
uv run python -m rag.evaluate_generation --retriever hybrid
```

El razonamiento detrás de cada decisión está en el [cuaderno](../EXPERIMENTS.md).