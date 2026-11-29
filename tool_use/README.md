# Fase 2 — Herramientas: el modelo consulta, calcula y actúa

**Endpoint:** `POST /tools` · **Modelo servido:** Qwen3-1.7B + LoRA `sft_nothink`
([`enriquefbrt/arca-tools-sft-lora`](https://huggingface.co/enriquefbrt/arca-tools-sft-lora)),
sin thinking

El modelo decide qué herramienta llamar y con qué argumentos; la aplicación valida la llamada,
la ejecuta y le devuelve el resultado. El bucle de cinco pasos está escrito a mano, sin
frameworks de agentes.

## Las herramientas

| Herramienta | Tipo | Qué hace |
|---|---|---|
| `get_origin_rule` | Consulta | Regla oficial de la partida en el acuerdo (API del UK Trade Tariff) |
| `get_exchange_rate` | Consulta | Tipo de cambio medio mensual del BCE |
| `check_vat_number` | Consulta | Valida el NIF intracomunitario de un proveedor en VIES |
| `evaluate_origin` | Cálculo | El motor de origen sobre la regla oficial: veredicto, criterio, porcentaje y traza |
| `issue_origin_statement` | Acción | Escribe la declaración de origen con el texto exacto del acuerdo; pide confirmación y no sobrescribe |

Las definiciones son JSON Schema generado desde los tipos y las docstrings (`registry.py`), y
los argumentos se validan con Pydantic antes de ejecutar: un error vuelve al modelo como
observación para que se corrija.

## Resultados

| | Selección | Llamadas correctas | Respuestas correctas | s/caso |
|---|---|---|---|---|
| Qwen3-1.7B base | 88,5 % | 50,0 % | 52,9 % | 6,0 |
| **SFT de herramientas** | **96,5 %** | **87,0 %** | **92,9 %** | **4,0** |

Test sintético de 200 casos con productos que el modelo no vio al entrenar. En el banco de 31
casos (`bench/cases.jsonl`), el SFT acierta la herramienta en los 31. Sin herramientas, el
mismo modelo base solo responde bien el 6 % del banco; con ellas, el 72 %.

## Cómo está construido

- **El bucle** (`executor.py`): prompt con las definiciones, generación, parser de
  `<tool_call>`, ejecución y reinyección del resultado, con llamadas encadenadas y en paralelo.
  Se protege solo: reintentos ante caídas de las APIs, recuperación de llamadas sin etiquetas y
  la acción solo cuando es la única llamada de su mensaje.
- **La regla la aplica la herramienta.** `evaluate_origin` busca la regla oficial y la aplica
  con el motor; el modelo solo aporta los datos del producto. Fue el cambio que más mejoró la
  fase (cadenas correctas del 50 % al 85 %).
- **SFT para tool use** (`sft/`): 2.000 trayectorias sintéticas de 13 tipos, en español y en
  inglés, generadas con las herramientas reales funcionando sin red y reproducidas con el bucle
  real. Se entrena sobre el adaptador de la fase 1, que por sí solo usaba peor las herramientas
  que el modelo base.
- **Cobertura del motor** (`rule_coverage.py`): da veredicto en el 75,7 % de las reglas
  oficiales de un catálogo de 71 productos, y entre el 84,6 % y el 100 % en los capítulos del
  dominio. Lo que no puede aplicar lo manda a revisión manual.

## Ficheros

| Fichero | Qué es |
|---|---|
| `tools.py` | Las cinco herramientas de origen (y los dos ejemplos de la plantilla) |
| `registry.py` | `@tool`: definiciones JSON Schema y validación |
| `parser.py` | Detecta `<think>` y uno o varios `<tool_call>` |
| `executor.py` | El bucle de cinco pasos; detrás de `POST /tools` |
| `evaluate.py` | Métricas de selección, argumentos y respuesta sobre el banco |
| `rule_coverage.py` | Qué parte de las reglas oficiales puede aplicar el motor |
| `bench/cases.jsonl` | Banco de 31 casos, incluidos casos sin herramienta |
| `sft/` | Catálogo, datos descargados, generador de trayectorias, entrenamiento y evaluación del SFT |
| `weights/` | Adaptadores LoRA `sft_nothink` y `sft_think` (los pesos, fuera de git) |

## Cómo se ejecuta

```bash
hf download enriquefbrt/arca-tools-sft-lora --local-dir tool_use/weights/sft_nothink
uv run --extra train python -m tool_use.evaluate --bench tool_use/bench/cases.jsonl   # --no-tools: sin herramientas
uv run python -m tool_use.rule_coverage
sh tool_use/sft/run_evaluations.sh     # las configuraciones del SFT en el banco y en el test sintético
```

El detalle de cada versión del bucle y del SFT está en el [cuaderno](../EXPERIMENTS.md).