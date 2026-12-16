# Cambios del entorno y resultados PPO del tramo intermedio

## Configuración de la prueba

- Algoritmo: PPO de Stable-Baselines3 (PPO-SB3).
- Mundo: seed `54321`.
- Etapa: `detour_from_checkpoint3`.
- Spawn: `(-701.5, 67, -390.5)`, yaw `-90°`.
- Presupuesto: `200.000` pasos; el checkpoint final se guardó en el paso 200.000.
- Ejecución: CPU, `tick_rate=40`, `n_steps=32`, `batch_size=8`, imagen `160×90`, sin vista previa.
- Waypoints: `configs/seed54321_intermediate_route.json`, con 4 waypoints específicos para este spawn.
- Modelo final: `runs/ppo_intermedio_200k_rapido/ppo_nether_fortress_final.zip`.

## Cambios del entorno

- **Reinicio por caída:** `--death-y 60` termina el episodio si la altura del jugador llega a Y=60 o menos. CraftGround/PPO inicia el siguiente episodio en el spawn configurado.
- **Penalización por fallo:** una caída (`fall`) o muerte (`death`) recibe recompensa terminal `-1` por defecto. `--failure-penalty` permite ajustar su magnitud. Los wrappers de shaping omiten el shaping del paso terminal en esos fallos para que no neutralice la penalización.
- **Reparación local de huecos:** `--repair-small-gaps` coloca nether bricks en un hueco de un bloque delante del agente cuando está en el suelo, el bloque reportado es aire y hay nether bricks a ambos lados. No rellena bordes abiertos ni terreno desconocido; no requiere que el agente salte.
- **Waypoints intermedios:** se agregó `configs/seed54321_intermediate_route.json`. El archivo define la etapa correcta: spawn `(-701.5, 67, -390.5)` y los cuatro waypoints del desvío. Las corridas previas `demo_intermedio` y `ppo_intermedio_2h` usaron por error los waypoints de la ruta completa.
- **Inspección de la fortaleza:** se escanearon los cuatro segmentos centrales de la ruta. El piso de nether bricks estaba continuo en el centro del recorrido, así que no se aplicaron parches estáticos de bloques a la estructura.

## Resultados del entrenamiento de 200.000 pasos

| Métrica | Resultado |
|---|---:|
| Episodios terminados registrados | 493 |
| Éxitos | 40 (8,11 %; IC95 %: 6,01–10,86 %) |
| Caídas o muertes | 119 |
| Episodios agotados en 500 pasos | 334 |
| Progreso medio hacia la meta | 20,46 % |
| Waypoints medios alcanzados | 1,94 de 4 |
| Máximo de waypoints alcanzados | 4 de 4 |
| Duración aproximada | 5 h 37 min |

La duración se estimó con las horas de creación de la configuración y guardado del modelo; el campo `total_wall_seconds` de `summary.json` quedó en cero. El último episodio registrado terminó en el paso 199.732; los pasos restantes corresponden a un episodio que seguía activo cuando acabó el entrenamiento.

El resultado muestra aprendizaje parcial: el agente llegó a la meta en algunos episodios, pero no de forma estable. La tasa de caídas y los timeouts siguen siendo altos.

## Reproducción exploratoria del modelo final

Después del entrenamiento se reprodujeron 8 episodios estocásticos del modelo con los mismos waypoints, el límite `death_y=60` y la reparación local activada:

- 1 éxito.
- 2 caídas, ambas alrededor de `x=-745`, `y=59,4`, `z=-409`, lejos del tramo verificado de la ruta.
- 5 timeouts de 500 pasos.

Esta muestra pequeña sugiere que algunas caídas ocurren después de que la política se aleja bastante del tramo verificado. No sustituye una evaluación estadística formal.
