# Ablación de reward shaping — DQN-SB3, seed 54321

## Condiciones

- 20.000 pasos por modo, DQN-SB3, training seed `0`.
- World seed `54321`, spawn y AABB de `configs/seed54321_route.json`.
- `tick_rate=40`, `action_repeat=4`, `frame_stack=4`,
  `max_episode_steps=500`, CPU.
- El preview se activó por solicitud del usuario. Solo muestra el POV ampliado;
  la observación vectorial, las acciones y la captura 160×90 se mantuvieron.
  No se comparan tiempos de pared.

## Resultados durante entrenamiento

| Reward | Episodios | Éxitos | Tasa (IC95% Wilson) | Pasos medios | Mejor progreso* | Progreso medio* | WP máx. | Muertes | Timeouts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sparse terminal | 117 | 0 | 0% (0–3,18%) | 170,8 | 69,8% | 8,5% | 0/7 | 102 | 15 |
| Potencial por distancia | 71 | 0 | 0% (0–5,13%) | 275,5 | 90,4% | 28,6% | 0/7 | 53 | 18 |
| Potencial por waypoints | 41 | 1 | 2,44% (0,43–12,60%) | 480,5 | 100% | 51,4% | 6/7 | 2 | 38 |

\* Progreso a la AABB, usado solo como proxy; no mide la longitud real de la ruta.

El shaping por ruta obtuvo la única llegada real y más progreso medio, pero con
solo un éxito y un IC amplio. Es una señal prometedora, no evidencia concluyente
de superioridad estadística. Son datos de entrenamiento, no evaluación
determinista ni generalización a otra seed.

## Artefactos

Los `config.json`, `episodes.jsonl`, `summary.json` y modelos están localmente
en `runs/ablation_visible/`. No se versionan modelos ni logs.
