# Fase 4 — El agente: todo junto en un bucle

**Endpoint:** `POST /agent` · **Cerebro por defecto:** `rlm`, Qwen3-1.7B + LoRA `sft_think`
([`enriquefbrt/arca-tools-sft-think-lora`](https://huggingface.co/enriquefbrt/arca-tools-sft-think-lora))

Un agente ReAct que piensa, actúa y observa hasta responder. Usa las herramientas de la fase 2,
la base de conocimiento de la fase 3 como `search_knowledge_base` y, como cerebro, el modelo de
la fase 1 entrenado después para usar herramientas.

## Resultados

Banco de 20 tareas que encadenan al menos dos herramientas:

| Cerebro | Éxito | Llamadas exactas | Aciertos limpios | Pasos | Tokens | s/tarea |
|---|---|---|---|---|---|---|
| `base`: Qwen3-1.7B | 57,5 % | 5/17 | 4 | 3,5 | 13.333 | 16 |
| `thinking`: Qwen3-1.7B razonando | 57,5 % | 6/17 | 7 | 3,8 | 17.209 | 32 |
| **`rlm`: fase 1 + SFT de herramientas** | **60 %** | **12/17** | **10** | 4,0 | 15.325 | 26 |

*Llamadas exactas*: la llamada a `evaluate_origin` coincide con la de referencia. *Aciertos
limpios*: tareas superadas con esa llamada correcta. El éxito es la media de dos ejecuciones de
la versión final. Con el mismo modelo, un `CodeAgent` de smolagents resuelve el 15 %.

## Cómo está construido

- **El bucle** (`react_agent.py`): termina con `final_answer` o al llegar a `max_steps`; cada
  herramienta tiene un timeout (45 s por defecto) y sus errores vuelven al modelo como
  observación. Antes de ejecutar, unos controles rechazan llamadas repetidas, valores que no
  están en la tarea, importes en divisa sin convertir y un valor del envío que el usuario no dio,
  y le dicen al modelo qué llamada hacer.
- **Tres cerebros sobre un solo modelo:** `base` y `thinking` usan Qwen3-1.7B con el adaptador
  desactivado; `rlm` lo activa.
- **Enrutador de conocimiento** (`router.py`): un clasificador pequeño (regresión logística
  sobre n-gramas, en NumPy) detecta las preguntas de normativa y el bucle busca en la base de
  conocimiento antes del primer paso. En seis tareas de normativa que no vio, el éxito de `rlm`
  pasa del 33 % al 83 %.
- **Memoria** (`memory.py`): presupuesto de 6.000 tokens; al superarlo, resume los turnos
  antiguos de forma extractiva y conserva la tarea y los dos últimos pasos.
- **Confirmaciones:** `issue_origin_statement` solo se ejecuta si el usuario la pidió y dio
  factura, exportador y lugar; la política (`auto` o `deny`) va en `ARCA_AGENT_CONFIRM`.
- **Banco** (`bench/tasks.jsonl`): 20 tareas con las respuestas esperadas calculadas por el
  motor de origen, y 6 de normativa aparte (`bench/tasks_knowledge.jsonl`).

## Ficheros

| Fichero | Qué es |
|---|---|
| `react_agent.py` | El bucle ReAct; detrás de `POST /agent` |
| `router.py`, `router_examples.jsonl` | Enrutador de conocimiento y sus ejemplos |
| `memory.py` | Memoria con presupuesto y resumen extractivo |
| `prompts.py` | Prompt ReAct y reglas del dominio |
| `code_agent.py` | El `CodeAgent` de smolagents con las mismas herramientas, para comparar |
| `evaluate.py`, `analyze.py`, `run_evaluations.sh` | Éxito, pasos y tokens por cerebro, y las tablas de los informes |
| `ui.py` | Visor de trazas contra la API |
| `bench/` | Bancos de tareas |

## Cómo se ejecuta

```bash
docker compose up api                       # o uv run arca-api
uv run python -m agent.ui                   # visor de trazas
TAG=v3 sh agent/run_evaluations.sh main     # el banco con los tres cerebros
uv run python -m agent.analyze              # tablas en reports/
```

Cada versión del bucle y cada comparación están en el [cuaderno](../EXPERIMENTS.md).