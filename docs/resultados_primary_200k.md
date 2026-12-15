# Resultados primary — Nether Fortress seed 54321

> **Aviso de revisión:** la evaluación determinista de este documento se generó
> con el evaluador anterior, que usaba el modelo `full_route` en las tres etapas.
> Por tanto, las filas de `Entrada final` y `Desvío` no evalúan los modelos
> específicos de esas etapas. La evaluación corregida por etapa se obtiene con
> `--model-source stage` (ver README) y debe regenerarse sin reentrenar.

## Protocolo ejecutado

- Commit de entrenamiento: `976fc8998fc705fc41b1c6e8248de2c73c58d033`.
- World seed: `54321`; training seed: `0`.
- Presupuesto planificado: 200.000 pasos por algoritmo, repartidos en
  25k entrada final, 50k desvío desde checkpoint 3 y 125k ruta completa.
- Algoritmos, secuencialmente: DQN propio, DQN-SB3 y PPO-SB3.
- Tickrate objetivo: 40; imagen 160×90; `action_repeat=4`;
  `frame_stack=4`; máximo 500 decisiones por episodio; CPU.
- Recompensa: potencial por waypoints verificados; las coordenadas no se
  incorporan a la observación.
- PPO puede completar el rollout de 1.024 pasos y exceder ligeramente el
  presupuesto solicitado por etapa.

## Éxitos de entrenamiento por etapa

Cada celda indica **episodios exitosos / episodios terminados (tasa)**.

| Algoritmo | Entrada final | Desvío | Ruta completa |
|---|---:|---:|---:|
| DQN propio | 2694/2716 (99,19%) | 2/101 (1,98%) | 1/819 (0,12%) |
| DQN-SB3 | 1158/1187 (97,56%) | 8/112 (7,14%) | 0/451 (0%) |
| PPO-SB3 | 4040/4059 (99,53%) | 8/106 (7,55%) | **13/268 (4,85%)** |

En la ruta completa, el máximo de checkpoints observado fue 5/7 para DQN
propio, 4/7 para DQN-SB3 y 7/7 para PPO-SB3. El éxito se determina por entrar
en el AABB de la sala; no exige haber activado todos los checkpoints.

### Incertidumbre en la ruta completa

Intervalos Wilson del 95% para la tasa de éxito de entrenamiento:

- DQN propio: 1/819, 0,12% (IC95%: 0,02–0,69%).
- DQN-SB3: 0/451, 0% (IC95%: 0–0,84%).
- PPO-SB3: 13/268, 4,85% (IC95%: 2,86–8,12%).

## Evaluación determinista por etapas

30 episodios por modelo y tramo, en entorno base sin shaping, con acciones
deterministas. El intervalo es Wilson al 95%; `WP` indica waypoints medios
(máximo por episodio). `Timeout` cuenta episodios truncados a 500 pasos.

| Algoritmo | Tramo | Éxitos (IC95%) | Pasos éxito / media | Mejor progreso | WP medio (máx.) | Muerte / caída / timeout |
|---|---|---:|---:|---:|---:|---:|
| DQN propio | Entrada final | 30/30 (100%; 88,6–100%) | 96 / 96,0 | 100% | 1,00 (1) | 0 / 0 / 0 |
| DQN propio | Desvío | 0/30 (0%; 0–11,4%) | — / 500,0 | 0% | 0,97 (1) | 0 / 0 / 30 |
| DQN propio | Ruta completa | 0/30 (0%; 0–11,4%) | — / 500,0 | 0,1% | 0,00 (0) | 0 / 0 / 30 |
| DQN-SB3 | Entrada final | 16/30 (53,3%; 36,1–69,8%) | 6,1 / 236,6 | 100% | 0,47 (1) | 0 / 0 / 14 |
| DQN-SB3 | Desvío | 0/30 (0%; 0–11,4%) | — / 500,0 | 43,4% | 0,10 (1) | 0 / 0 / 30 |
| DQN-SB3 | Ruta completa | 0/30 (0%; 0–11,4%) | — / 500,0 | 59,2% | 1,00 (1) | 0 / 0 / 30 |
| PPO-SB3 | Entrada final | 0/30 (0%; 0–11,4%) | — / 500,0 | 1,3% | 0,00 (0) | 0 / 0 / 30 |
| PPO-SB3 | Desvío | 0/30 (0%; 0–11,4%) | — / 500,0 | 13,3% | 1,00 (1) | 0 / 0 / 30 |
| PPO-SB3 | Ruta completa | 0/30 (0%; 0–11,4%) | — / 500,0 | 0% | 0,00 (0) | 0 / 0 / 30 |

## Interpretación y límites

- La entrada final se aprendió bien desde los spawns cercanos, pero esa
  habilidad se transfirió poco a la ruta desde el spawn original. La evaluación
  determinista no encontró éxitos en la ruta completa para ninguno de los tres
  modelos.
- PPO-SB3 obtuvo la señal más clara y fue el único con éxito repetido en la
  etapa de ruta completa durante entrenamiento; esto no se reprodujo al evaluar
  su política determinista.
- El baseline aleatorio anterior fue 0/30 éxitos (299,8 pasos medios,
  10,04 decisiones/s de interacción).
- La evaluación usa 30 semillas de episodio fijas pero mantiene la misma world
  seed `54321`; no mide generalización a otras fortalezas/seeds.

## Artefactos

Los modelos, checkpoints y logs originales permanecen localmente en
`runs/primary/w54321_t0/`; los CSV/JSON agregados están bajo `results/`.
La evaluación está en `results/evaluation_w54321_t0.json` y el manifiesto con
hashes en `artifacts/frozen/primary_w54321_t0/`. Estos artefactos no se
versionan, siguiendo las instrucciones de la máquina de entrenamiento.
