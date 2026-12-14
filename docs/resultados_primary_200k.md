# Resultados primary — Nether Fortress seed 54321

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

## Interpretación y límites

- La entrada final se aprendió bien desde los spawns cercanos, pero esa
  habilidad se transfirió poco a la ruta desde el spawn original.
- PPO-SB3 obtuvo la señal más clara y fue el único con éxito repetido en la
  etapa de ruta completa; la política aún falla en la gran mayoría de episodios.
- El baseline aleatorio anterior fue 0/30 éxitos (299,8 pasos medios,
  10,04 decisiones/s de interacción).
- Estos son datos de entrenamiento en la seed `54321`, no evaluación
  independiente ni generalización. La evaluación determinista de 30 episodios
  por etapa/modelo y las seeds de test siguen pendientes.

## Artefactos

Los modelos, checkpoints y logs originales permanecen localmente en
`runs/primary/w54321_t0/`; los CSV/JSON agregados están bajo `results/`.
No se versionan aquí, siguiendo las instrucciones de la máquina de entrenamiento.
