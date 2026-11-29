# Fase 1 — Razonamiento: un modelo que decide si un producto es originario

**Endpoint:** `POST /reasoning` · **Modelo servido:** Qwen3-1.7B + LoRA `grpo_pps3`
([`enriquefbrt/arca-grpo2-lora`](https://huggingface.co/enriquefbrt/arca-grpo2-lora))

El modelo recibe un caso de origen (la regla de la partida, el precio franco fábrica y la lista
de materiales), razona entre `<think>` y `</think>` y responde entre `<answer>` y `</answer>`
con un JSON:

```json
{"originario": true, "criterio": "MAXNOM", "pct_no_originario": 46.0}
```

Seguimos el camino de DeepSeek-R1 a pequeña escala: destilación de un profesor, SFT con LoRA y
GRPO con recompensas verificables.

## Resultados

pass@1 en 300 problemas no vistos (200 de test y 100 fuera de distribución, con reglas de
estilo UE-Mercosur que el modelo no ve al entrenar):

| Modelo | test | fuera de distribución | total | formato válido |
|---|---|---|---|---|
| Qwen3-1.7B base | 28,0 % | 33,0 % | 29,7 % | 19,7 % |
| SFT | 58,5 % | 59,0 % | 58,7 % | 84,0 % |
| GRPO 1 (1 problema por paso) | 62,5 % | 66,0 % | 63,7 % | 89,3 % |
| **GRPO 2 (3 problemas por paso)** | **66,0 %** | **70,0 %** | **67,3 %** | **91,3 %** |

El GRPO 2 mejora al SFT en 8,7 puntos (McNemar, p = 0,004). Las curvas de entrenamiento están
en [`reports/phase1_grpo_curves.png`](../reports/phase1_grpo_curves.png) y el análisis
completo, con los cinco fallos, en el [cuaderno](../EXPERIMENTS.md).

## Cómo está construido

1. **Problemas verificables.** `generate_problems.py` genera los casos con el motor de origen
   (`origin_engine.py`), que calcula la respuesta correcta. Incluye casos trampa: material de
   la misma partida, excepciones de partida, tolerancia, operaciones insuficientes, proveedor
   sin declaración y umbral exacto. 4.000 de entrenamiento, 200 de test y 100 fuera de
   distribución, reproducibles byte a byte con la semilla.
2. **Verificador.** `verifier.py` (`OriginVerifier`) exige el veredicto exacto, un criterio que
   la regla admita y se cumpla (`NINGUNO` si no es originario) y el porcentaje a ±0,5 puntos.
3. **Destilación.** `distill.py` genera 4 trazas por problema con Qwen3-4B en modo thinking y
   se queda con las que aprueba el verificador: 1.282 de 2.000 (64,1 %).
4. **SFT.** `train_sft.py`: LoRA de rango 16 sobre todas las capas lineales, 2 épocas,
   secuencias de hasta 4.096 tokens y validación separada por problema.
5. **GRPO.** `train_grpo.py`, con TRL y tres recompensas (`rewards.py`): exactitud (1,0),
   formato (0,2) y `domain_reward` (0,3), que exige una respuesta que el exportador pueda usar:
   las tres claves, `NINGUNO` si y solo si no es originario y un criterio que exista en la regla.
   Se reanuda solo entre sesiones de la DGX (`--resume-from-checkpoint last --max-hours`).
6. **El paso de GRPO a mano.** `grpo_step.py`: ventajas normalizadas por grupo, ratio de
   políticas, objetivo recortado, KL y pérdida, con sus tests en `tests/test_grpo_step.py`.
7. **Evaluación.** `evaluate.py` mide pass@1, formato, cortes y longitud con el mismo prompt
   que el entrenamiento; `analyze_eval.py` desglosa los fallos por regla y por trampa.

## Ficheros

| Fichero | Qué es |
|---|---|
| `origin_engine.py` | Motor de origen determinista; lo comparten el generador, el verificador y la herramienta `evaluate_origin` |
| `generate_problems.py` | Generador de problemas de origen, con reglas, productos y casos trampa |
| `verifier.py` | `OriginVerifier`, más los verificadores numérico y exacto de la plantilla |
| `rewards.py` | Recompensas de formato, exactitud y dominio |
| `data.py` | Prompt de sistema de R1-Zero y carga de datos |
| `distill.py` | Trazas del profesor filtradas por el verificador |
| `train_sft.py`, `train_grpo.py` | Entrenamiento SFT y GRPO |
| `grpo_step.py` | Un paso de GRPO escrito a mano |
| `evaluate.py`, `analyze_eval.py`, `plot_grpo_curves.py` | Evaluación, análisis de fallos y curvas |
| `try_model.py` | Ver razonar al modelo en un problema, token a token |
| `inference.py` | El modelo detrás de `POST /reasoning` |
| `pilot_subset_deprecated.py` | Elige los 20 problemas de los pilotos de destilación (entradas del 12/10 del cuaderno) |
| `data/` | Problemas y trazas; formato en `data/README.md` |
| `weights/` | Adaptadores LoRA, fuera de git (se descargan de Hugging Face) |

## Cómo se ejecuta

Los comandos completos, en orden, están en
[`docs/fase1_reproducir.md`](../docs/fase1_reproducir.md). El camino corto:

```bash
hf download enriquefbrt/arca-grpo2-lora --local-dir rlm/weights/grpo_pps3
uv run --extra train python -m rlm.evaluate --data rlm/data/test.jsonl \
    --adapters grpo2=rlm/weights/grpo_pps3
uv run --extra train python -m rlm.try_model 5     # un problema de test, razonando en directo
```