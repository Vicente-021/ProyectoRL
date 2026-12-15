# Protocolo de comparación — Navegación RL en Nether Fortress

**Versión:** 1.0  
**Fecha:** 2026-12-12  
**Estado:** congelado para la fase de experimentos  
**Ámbito:** comparación de métodos de RL en Minecraft Java 1.21.0 vía CraftGround

---

## Resumen ejecutivo

| Pregunta | Decisión |
|---|---|
| ¿Qué comparamos? | DQN propio vs DQN-SB3 vs PPO-SB3, con Random como baseline |
| ¿Bajo qué condición? | Currículum por ruta (25k/50k/125k) sobre la world seed `54321` |
| ¿Con qué presupuesto? | 200.000 pasos por algoritmo; training seed 0 como mínimo |
| ¿Cómo evaluamos? | 30 episodios deterministas por etapa, entorno base sin shaping |
| ¿Qué métrica manda? | Tasa de éxito en ruta completa; el resto es diagnóstico |
| ¿Qué falta? | Entrenar el DQN propio, implementar la evaluación y conseguir una seed de test |
| ¿Qué no se afirmará? | Generalización, mientras no exista una world seed de test verificada |

---

## 1. Objetivo

Comparar de forma controlada cuatro métodos sobre la misma tarea:

1. Política aleatoria (baseline).
2. DQN propio en PyTorch.
3. DQN de Stable-Baselines3 (referencia).
4. PPO de Stable-Baselines3 (otra familia de algoritmos).

La comparación principal responde a **H2** (diferencias entre algoritmos a igual
presupuesto). La ablación de recompensa responde a **H3** (sparse vs. shaping).
La generalización a seeds no vistas (**H1**) queda explícitamente condicionada a
disponer de al menos una seed de test verificada; hoy no la tenemos.

---

## 2. Definiciones

| Término | Significado |
|---|---|
| **World seed** | Seed de Minecraft que determina la fortaleza. Es una variable de generalización. |
| **Training seed** | Seed del algoritmo (inicialización, exploración, resets). Es una variable de varianza. |
| **Evaluation seed** | Seed fija que controla los resets durante la evaluación. No se usa para entrenar. |
| **Etapa** | Tramo del curriculum: `final_approach`, `detour_from_checkpoint3`, `full_route`. |
| **Métrica de entrenamiento** | Estadística calculada durante `learn()`; sirve para diagnosticar, no para la tabla final. |
| **Métrica de evaluación** | Estadística de una política determinista sobre episodios fijos; es la que se reporta. |
| **Éxito** | El agente entra en el AABB de la lava well room (`info["is_success"] == True`). |

Es obligatorio distinguir world seed, training seed y evaluation seed en nombres
de carpetas, tablas y afirmaciones. “Seed 0” no significa lo mismo que “mundo
54321”.

---

## 3. Qué se compara

### 3.1 Comparación principal (H2)

**Currículum por tramos sobre el mundo 54321, 200.000 pasos por algoritmo,
training seed 0 como mínimo.**

| Elemento | Valor |
|---|---|
| Algoritmos | `dqn-own`, `dqn-sb3`, `ppo-sb3` |
| World seed | `54321` |
| Training seed | `0` (mínimo); `1` y `2` como extensión de varianza |
| Recompensa | potencial por ruta (`waypoint_potential_shaping`) |
| Etapas | 25k / 50k / 125k pasos (pesos 1:2:5) |
| Total | 200k pasos por algoritmo |
| Evaluación | 30 episodios deterministas por etapa y modelo |

Esta condición se elige porque es la única que ya produjo éxitos en ruta
completa (PPO 11/268 y DQN-SB3 1/278 en la corrida 200k). Comparar los tres
algoritmos bajo la misma condición es más informativo que comparar PPO sparse
contra DQN con shaping, que no es una comparación pareada.

**Regla de reutilización:** las corridas 200k existentes de PPO-SB3 y DQN-SB3
solo cuentan para la tabla principal si su `config.json` coincide en world seed,
curriculum, `tick_rate`, `action_repeat`, `frame_stack`, `max_episode_steps` y
presupuesto. Si no coincide, se repiten o se reportan como pilotos separados.
La resolución de imagen y la vista previa solo afectan al throughput, no a la
observación vectorial; no invalidan la comparación de éxito, pero no se usan
para comparar tiempo.

### 3.2 Pilot de paridad (puerta, no resultado)

Antes de la corrida principal:

- 20.000 pasos por algoritmo, mundo 54321, ruta completa con shaping por ruta,
  training seed 0.
- Objetivo: verificar que los tres runners entrenan, registran las mismas
  métricas y producen checkpoints cargables.
- No se reporta como comparación final.

### 3.3 Ablación de recompensa (H3)

**DQN-SB3, mundo 54321, 20.000 pasos por condición, training seed 0.**

| Condición | Modo |
|---|---|
| Sparse | `sparse_terminal` |
| Distancia | `potential_distance_shaping` |
| Ruta | `waypoint_potential_shaping` con `configs/seed54321_route.json` |

Las tres condiciones usan el mismo entorno, observación, acciones y presupuesto.
Si el DQN propio va a compararse en esta ablación, debe repetir exactamente las
mismas tres condiciones y el mismo presupuesto.

### 3.4 Generalización (H1)

- Solo se evalúan modelos finales, sin reentrenar, en world seeds reservadas.
- Requiere al menos una seed de test verificada (fortaleza, spawn, meta y ruta).
- Hoy no existe esa seed; por tanto **no se afirmará generalización**.
- La seed `12345` se usa como validación, no como test: ya fue usada en pilotos
  y ajustes, por lo que no está limpia.

### 3.5 Baseline aleatoria

- Mundo 54321, ruta completa, 30 episodios, límite de 500 decisiones.
- Acciones uniformes sobre las seis macros.
- Se evalúa con el entorno base, sin shaping.
- Usa `tick_rate=40`, `action_repeat=4` y `frame_stack=4`, igual que los
  entrenamientos. La imagen puede ser 160×160 porque el baseline no usa RGB.
- El baseline de 100 decisiones que existe hoy no es comparable con los
  entrenamientos de 500; hay que repetirlo con el horizonte correcto.

### 3.6 Estado actual de la comparación

| Método | Evidencia disponible | ¿Entra en la tabla final? |
|---|---|---|
| Random | 0/30 éxitos con 500 decisiones (seed 54321) | Baseline listo |
| DQN-SB3 | 200k curriculum: 0/451 en ruta completa (entrenamiento); ablación 20k ruta: 1/41 | Falta evaluación determinista corregida por etapa |
| PPO-SB3 | 200k curriculum: 13/268 (4,85%) en ruta completa (entrenamiento) | Falta evaluación determinista corregida por etapa |
| DQN propio | 200k curriculum: 1/819 (0,12%) en ruta completa (entrenamiento) | Falta evaluación determinista corregida por etapa |

La evaluación determinista inicial se hizo con el modelo `full_route` en las tres
etapas; el evaluador fue corregido para usar el modelo de cada etapa
(`--model-source stage`, por defecto). Esa evaluación debe regenerarse. La tabla
final no se construye con métricas de entrenamiento: usa la evaluación
determinista descrita en la sección 8.

---

## 4. Variables controladas

Todas las condiciones de la comparación principal usan exactamente:

| Variable | Valor |
|---|---|
| Minecraft | Java 1.21.0 |
| CraftGround | 2.7.4 |
| Entorno | `NetherFortressEnv` |
| Observación | 3×3×3 bloques one-hot + pose, `frame_stack=4` |
| Acciones | 6 macros discretas (`forward`, `backward`, `strafe_left`, `strafe_right`, `turn_left`, `turn_right`) |
| `action_repeat` | 4 |
| `max_episode_steps` | 500 |
| `tick_rate` | 40 |
| Imagen | 160×90, sin preview (solo cliente visual) |
| Dispositivo | CPU |
| Mobs | desactivados (`difficulty peaceful`, `doMobSpawning false`) |
| Coordenadas de meta | solo recompensa/evaluación; nunca en la observación |

Cualquier cambio en observación, acciones, `action_repeat`, `frame_stack`,
`max_episode_steps` o `tick_rate` invalida la comparación y exige repetir todas
las condiciones afectadas.

---

## 5. Hiperparámetros fijos

No habrá búsqueda de hiperparámetros en la comparación principal. Si se hace una
búsqueda, debe tener el mismo presupuesto para todos los métodos y usar solo la
seed de validación.

### DQN propio y DQN de SB3

| Hiperparámetro | Valor |
|---|---|
| Red | MLP 256 × 256 |
| Learning rate | 1e-4 |
| Gamma | 0.99 |
| Batch size | 64 |
| Buffer size | 50.000 |
| Learning starts | 1.000 |
| Train frequency | 4 |
| Gradient steps | 1 |
| Target update interval | 1.000 updates |
| Exploration fraction | 0.5 |
| Epsilon final | 0.05 |
| Max grad norm | 10.0 |
| Target update | dura (`tau=1.0`) |
| Pérdida | Huber |

### PPO de SB3

| Hiperparámetro | Valor |
|---|---|
| Learning rate | 3e-4 |
| `n_steps` | 1024 |
| Batch size | 64 |
| `n_epochs` | 10 |
| Gamma | 0.99 |
| GAE lambda | 0.95 |
| Entropy coefficient | 0.01 |
| Red política/valor | 256 × 256 |

### Random

- Política uniforme sobre las seis acciones.
- Sin shaping, sin entrenamiento.

### Paridad pendiente

Antes de la corrida principal hay que verificar que la inicialización de pesos
del DQN propio y del DQN-SB3 sea equivalente, o documentar la diferencia. Si no
se alinean, la comparación mide “implementación + inicialización”, no solo el
algoritmo. Esta verificación no requiere entrenamiento.

---

## 6. Presupuestos y fases

A 5–10 decisiones/s, un run de 20k tarda ~35–65 min y uno de 200k ~5,5–11 h.

| Fase | Condición | Runs | Coste aproximado |
|---|---|---|---|
| P0 | Pilot paridad 20k, 3 algoritmos | 3 × 20k | 2–4 h |
| P0 | Baseline random 30×500 | 1 × 15k | 25–50 min |
| P1 | Principal 200k, 3 algoritmos, seed 0 | 3 × 200k | 17–33 h (o 6–11 h si se reutilizan PPO/SB3) |
| P1b | Varianza: seeds 1 y 2 | 6 × 200k | 34–67 h |
| P2 | Ablación recompensa 20k, 3 modos | 3 × 20k | 2–4 h |
| P3 | Generalización: evaluación held-out | 3 modelos × 3 seeds × 30 ep. | 4–8 h |

**Decisión de alcance:** la fase P1 con una training seed es el mínimo
defendible. P1b solo si el tiempo lo permite. P2 es obligatoria para H3. P3
solo si se prepara una seed de test.

Los costes de la tabla son de entrenamiento; la evaluación añade ~25–50 min por
modelo y etapa (30 episodios × 500 decisiones).

---

## 7. Seeds y partición

### Estado actual

| Rol | World seed | Estado |
|---|---|---|
| Entrenamiento | `54321` | Verificada: spawn, meta, ruta y curriculum |
| Validación | `12345` | Verificada, pero contaminada por pilotos previos |
| Test | — | **No existe** |

### Mínimo para el protocolo

- Entrenamiento: `54321`.
- Validación: `12345`.
- Test: una seed nueva, verificada y nunca usada en entrenamiento ni tuning.

### Objetivo si hay tiempo

- 7 seeds de entrenamiento, 1–2 de validación, 1–2 de test.
- Cada seed debe tener manifiesto con: versión, spawn, yaw, AABB de la lava
  well room, waypoints/radios verificados y pieza de estructura.

Mientras no exista la seed de test, las conclusiones se limitan a “pilot en un
mundo” y no a generalización.

---

## 8. Evaluación

### 8.1 Reglas

- Política **determinista**: `model.predict(obs, deterministic=True)` en SB3;
  `agent.act(obs, deterministic=True)` en el DQN propio.
- Entorno **base**, sin wrappers de shaping, para medir la tarea. El shaping solo
  se usa en entrenamiento.
- 30 episodios por etapa, modelo y world seed. Si la varianza es alta, subir a
  50 y reportarlo.
- Cada etapa se evalúa desde su spawn de curriculum; la meta y la observación
  son las mismas. Los waypoints solo se usan como diagnóstico.
- Seeds de evaluación fijas: `eval_seed_base + episode_index`, con
  `eval_seed_base=10000`.
- No se elige el modelo por el resultado en test. La selección, si existe, usa
  validación.
- No se reportan métricas de entrenamiento como si fueran evaluación.

### 8.2 Métricas

| Métrica | Definición |
|---|---|
| `success_rate` | Éxitos / episodios; métrica principal |
| `success_ci95` | Intervalo de Wilson al 95% |
| `success_steps` | Decisiones hasta el éxito (solo episodios exitosos) |
| `mean_steps_all` | Decisiones medias incluyendo fallos |
| `best_progress` | `1 - mejor_distancia / distancia_inicial` (proxy) |
| `waypoints_reached` | Máximo de checkpoints alcanzados |
| `death_rate` | Terminaciones por muerte |
| `timeout_rate` | Terminaciones por límite de pasos |
| `wall_seconds` | Tiempo de evaluación |
| `decisions_per_second` | Throughput de evaluación |

`best_progress` y `waypoints_reached` son diagnóstico, no reemplazan el éxito.

### 8.3 Formato de salida

Cada evaluación genera un JSON con, al menos:

```json
{
  "model": "dqn-own",
  "world_seed": "54321",
  "training_seed": 0,
  "stage": "full_route",
  "episodes": 30,
  "successes": 11,
  "success_rate": 0.3667,
  "success_ci95": [0.21, 0.55],
  "mean_steps_success": 412.3,
  "mean_steps_all": 468.0,
  "best_progress": 0.91,
  "mean_waypoints_reached": 6.2,
  "death_rate": 0.1,
  "timeout_rate": 0.53,
  "wall_seconds": 1800.0,
  "config": {}
}
```

---

## 9. Artefactos y nomenclatura

Cada run debe guardar:

```text
runs/<fase>/<algoritmo>_w<world>_t<train>/
  config.json
  episodes.jsonl
  summary.json
  model.pt | model.zip
  checkpoints/
  tensorboard/
```

Cada evaluación:

```text
results/<fase>_<algoritmo>_w<world>_t<train>_<stage>_eval.json
```

Los tres runners escriben `episodes.jsonl` con el mismo esquema y `summary.json`
con el agregado de episodios. `fortress-summarize-runs` consolida varios runs en
una tabla CSV/JSON común y también acepta `monitor`/`monitor.csv` de SB3 como
respaldo para runs antiguos. Con `--aggregate`, agrupa por algoritmo, etapa,
world seed y fuente, y calcula media ± desviación, `n_runs`, training seeds y
éxito agrupado.

El planner `fortress-plan-experiments` valida este protocolo y genera los
comandos de cada fase sin ejecutar Minecraft:

```bash
python -m fortress_rl.plan_experiments --check
python -m fortress_rl.plan_experiments --format shell \
  --output plans/experimentos.sh
```

Reglas:

- `runs/` está ignorado por Git; los modelos y checkpoints no se versionan.
- Se versionan `config.json`, `summary.json`, los JSON de evaluación y una tabla
  resumen en `results/`.
- Como `results/` está ignorado, usar una excepción en `.gitignore` o
  `git add -f` para los resúmenes pequeños.
- Cada tabla del informe debe poder reconstruirse desde esos JSON.

---

## 10. Reglas de reporte

- **Métrica principal:** `success_rate` de evaluación en ruta completa.
- **Secundarias:** pasos al éxito, mejor progreso, checkpoints, muertes/timeouts.
- Agregar entre training seeds con **media ± desviación estándar**; con una sola
  seed, indicar “n=1, sin estimación de varianza”.
- Reportar el número de episodios y el intervalo de confianza; no ocultar n.
- Separar claramente entrenamiento y evaluación.
- Incluir coste computacional y throughput.
- Reportar también los runs fallidos o interrumpidos.
- No afirmar generalización sin world seed de test.
- No mezclar en la misma tabla condiciones con distinto presupuesto o recompensa.

---

## 11. Puertas de decisión

| Puerta | Criterio | Si falla |
|---|---|---|
| G0 | La suite completa de tests pasa y el smoke del DQN propio funciona | Corregir antes de entrenar |
| G1 | Pilot 20k: los 3 algoritmos corren y registran métricas comparables | No escalar; revisar obs/acción/reward/logging |
| G2 | Principal 200k: al menos un algoritmo obtiene éxito en ruta completa | No escalar a varianza; analizar señal |
| G3 | Modelos congelados y evaluados en validación | No tocar test |
| G4 | Test evaluado una sola vez | No reajustar con test |

---

## 12. Estado actual y desviaciones

- **Primary 200k:** completado para DQN propio, DQN-SB3 y PPO-SB3 en la world
  seed `54321`, training seed 0. En ruta completa: PPO 13/268 (4,85%), DQN
  propio 1/819 (0,12%), DQN-SB3 0/451. Ver `docs/resultados_primary_200k.md`.
- **Ablación de recompensa:** ejecutada en DQN-SB3, 20k por modo, seed `54321`:
  sparse 0/117, distancia 0/71, waypoints 1/41. Ver
  `docs/resultados_ablacion_recompensa.md`. Son métricas de entrenamiento.
- **Baseline random:** 0/30 éxitos con 500 decisiones, 299,8 pasos medios,
  10,04 decisiones/s de interacción.
- **Evaluación determinista:** implementada, pero la primera corrida usó el
  modelo `full_route` en las tres etapas. El evaluador fue corregido para
  congelar y evaluar el modelo de cada etapa (`--model-source stage`, por
  defecto); falta regenerar la evaluación.
- **Pilotos 12345:** DQN sparse 7%, DQN distancia 31%, PPO 0. Distintos
  presupuestos; no pareados.
- **PPO ajustado (12345, 20.480 pasos):** usó hiperparámetros distintos
  (`gamma=0.995`, `gae_lambda=0.98`, `ent_coef=0.03`, `lr=1e-4`). Es un piloto,
  no entra en la comparación principal.
- **Seeds:** solo 12345 y 54321; no hay test.
- **SB3 local:** no está instalado en el entorno Linux actual; hay que
  instalarlo o usar la máquina de entrenamiento.
- **Preview:** la ablación se ejecutó con preview visible por pedido; la
  observación vectorial y las acciones no cambiaron, y no se comparan tiempos.

Cualquier cambio respecto de esta versión se documenta aquí y obliga a repetir
las condiciones afectadas.

---

## 13. Limitaciones y amenazas a la validez

- Observación local 3×3×3 (±1 bloque): el agente ve muy poco del corredor.
- Sin acción de salto; algunas seeds podrían requerir subir escalones.
- Macro fija de 4 ticks (~0,75 bloques): los waypoints con radio menor que el
  paso pueden saltarse.
- Recompensa potencial por ruta usa coordenadas privilegiadas solo en
  reward/eval; no se filtran a la observación.
- Solo una training seed en el mínimo: no hay estimación sólida de varianza.
- Una sola world seed de entrenamiento: no hay evidencia de generalización.
- Throughput CPU limitado (~5–10 decisiones/s): los presupuestos grandes son
  costosos.
- Versión única de Minecraft/CraftGround: no se evalúa robustez a cambios de
  versión.

---

## 14. Control de cambios

| Versión | Fecha | Cambio |
|---|---|---|
| 1.0 | 2026-12-12 | Protocolo inicial: comparación principal 200k curriculum, ablación 20k, evaluación determinista, seeds 54321/12345, test pendiente |

Los parámetros machine-readable están en
`configs/comparison_protocol.json`.
