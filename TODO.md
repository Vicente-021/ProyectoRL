# To-do — Navegación RL en Nether Fortress

Proyecto: Minecraft Java 1.21.0 + CraftGround
Integrantes: Vicente Hernández y Vicente Wiederhold

## Avance actual

- [x] Instalar Miniforge y crear el entorno `craftground-mc121` (Python 3.11, JDK 21).
- [x] Instalar CraftGround 2.7.4 y PyTorch CPU.
- [x] Comprobar que CraftGround puede devolver RGB y una observación estructurada
  con 27 bloques cercanos (3×3×3).
- [x] Ejecutar `reset()` y acciones no-op/forward en un mundo de prueba.
- [x] Usar `initial_extra_commands=["tick rate 20"]` para evitar el retraso visto
  con el tick rate predeterminado de 10.000.
- [x] Crear el primer wrapper Gymnasium en `src/fortress_rl/env.py`.
- [x] Pasar 5 pruebas unitarias y `gymnasium.check_env`.
- [x] Probar la factory del wrapper con CraftGround real y verificar que forward
  cambia la posición del jugador.

## Próximos pasos — Hito 2: prueba de factibilidad

- [x] Elegir seed piloto de Minecraft Java 1.21.0: `12345`.
- [x] Consultar `/locate` en el Nether: referencia de Nether Fortress en
  `X=112, Z=672` (chunk de inicio `7,42`).
- [x] Leer los datos de la estructura del mundo guardado con Amulet-core y
  confirmar la seed `12345` y la versión 1.21.0.
- [x] Identificar la lava well room por pieza de estructura `minecraft:nece`:
  AABB inclusiva `(66,55,668)`–`(78,68,680)`; el bloque de lava detectado está en
  `(72,60,674)`.
- [x] Identificar una entrada exterior candidata en pieza `minecraft:nebef`,
  AABB `(93,56,731)`–`(97,65,738)`, conectada a un corredor `minecraft:nesc`.
  Spawn piloto propuesto: `(95.5,61,736.5)`, yaw `0` (hacia `+Z`/interior).
- [x] Probar el spawn candidato con el wrapper: teleport a
  `(95.5,61,736.5)`, `is_on_ground` y ocho macros forward con
  `action_repeat=4` avanzaron por el corredor.
- [x] Probar la región objetivo con el wrapper: un spawn seguro dentro del AABB
  produjo reward `+1` y terminación exitosa.
- [x] Confirmar en el guardado de prueba que `difficulty=peaceful` y
  `doMobSpawning=false` quedaron aplicados.
- [x] Aprobado por el grupo como spawn piloto: `(95.5,61,736.5)`, yaw `0`.
- [x] Calibración inicial: `action_repeat=4`; giro ±90° produjo yaw ±89.9°.
  Forward avanzó ~2.98 bloques en 4 macros (~0.75 por macro); strafing avanzó
  ~1.2–1.5 bloques en 2 macros.
- [x] Se observó que retroceder desde el extremo del puente puede llevar a una
  caída; se mantiene la acción y se tratará la muerte/caída como fallo terminal.
- [x] Verificar cuatro `reset()` consecutivos en la fortress: mismo spawn, yaw 0,
  jugador en el suelo; `close()` dejó cero procesos de esa instancia.
- [x] Verificar ciclo de éxito real: reward `+1`/`terminated=True`, luego `reset()`
  al spawn piloto y otro `step()` válido.
- [x] Verificar ciclo tras muerte: el episodio aleatorio 5 terminó por muerte al
  paso 50 y el episodio 6 hizo reset y continuó hasta el límite.
- [ ] Si se necesita una figura para la presentación, conseguir una captura/mapa
  visual cargado del punto de inicio; no bloquea el piloto del wrapper.
- [x] Verificar cuatro resets reales en la entrada: posición, yaw y suelo válidos.
- [ ] Revisar los bloques 3×3×3, la transformación a observación egocéntrica y
  frame stacking en la fortaleza real.
- [ ] Refinar la calibración en varias zonas de la fortaleza y probar escaleras,
  colisiones y desplazamiento seguro; los valores actuales son piloto.
- [ ] Revisar el diseño del espacio de acciones para Minecraft real: comparar el
  macro fijo actual con duraciones/avance variables y definir una medida de progreso
  ligada a la ruta transitable, no solo a distancia euclidiana.
- [ ] Verificar muerte por lava y timeout dentro de CraftGround (la muerte normal
  y el reset posterior ya se comprobaron).
- [x] Medición CraftGround: 10 episodios, límite 100 decisiones (950 ejecutadas);
  arranque inicial 64.2 s, resets posteriores 0.05–0.90 s, throughput de
  interacciones 5.03 decisiones/s, steady state 4.92/s, end-to-end 3.69/s.
- [x] Confirmar que el throughput permite pilotos directos; queda limitado para
  experimentos largos, por lo que se conserva el simulador como alternativa.
- [x] Hacer configurable el tickrate del entorno (predeterminado 20 TPS).
- [x] Benchmark preliminar de tickrate (3 episodios × 50 decisiones, seed 0):
  20 TPS = 5.34 decisiones/s de interacción; 40 TPS = 10.30 decisiones/s.
  Cuatro macros forward avanzaron 2.978 bloques a ambas tasas. Repetir con más
  episodios antes de fijar 40 TPS como configuración por defecto.

## Entrenamiento y evaluación

- [ ] Preparar mundos/seeds y separar por seed: 70% train, 15% validación, 15% test.
- [x] Preparar seed piloto adicional `54321`: fortaleza localizada en `(-720,-384)`,
  lava well room extraída de NBT y spawn de entrada comprobado en suelo.
- [x] Implementar runner reproducible de baseline aleatorio con métricas de
  éxito, duración, distribución de acciones y throughput.
- [x] Ejecutar baseline aleatorio: 0/10 éxitos; 1 episodio terminó en muerte al
  paso 50 y los otros 9 llegaron al límite de 100. Esto es una referencia, no
  evidencia estadística de que el agente entrenado no pueda aprender.
- [x] Confirmar factibilidad de pilotos directos en CraftGround: se ejecutaron
  más de 100k pasos acumulados de PPO; el throughput (~4.92 decisiones/s steady
  state) es suficiente para pilotos, aunque limita experimentos largos.
- [x] Implementar DQN propio en PyTorch (`src/fortress_rl/dqn.py`,
  `fortress_rl.train_dqn`): replay buffer, red objetivo, epsilon-greedy,
  checkpoints reanudables y TensorBoard opcional.
- [x] Implementar runner PPO de Stable-Baselines3 sobre CraftGround, con checkpoints.
- [x] Preparar runner piloto DQN de Stable-Baselines3 con medición de progreso.
- [x] Comparar DQN propio con DQN-SB3 y PPO-SB3 en el primary de 200k por
  algoritmo, misma seed, entorno, acciones y curriculum.
- [x] Ejecutar piloto DQN SB3 sparse (19,571 pasos, seed `12345`): 0 éxitos,
  mejor reducción de distancia a la meta 7% (proxy, no ruta real).
- [x] Probar DQN SB3 con shaping potencial (20k pasos, seed `12345`): 0 éxitos,
  mejor reducción de distancia 31% (proxy; no equivale al 31% del camino real).
- [x] Ejecutar piloto PPO SB3 en Minecraft (103,569 pasos acumulados, seed `12345`):
  0 éxitos con recompensa terminal dispersa; requiere análisis/recompensa alternativa.
- [x] Probar PPO ajustado (20,480 pasos; `gamma=0.995`, `gae_lambda=0.98`,
  `ent_coef=0.03`, `learning_rate=1e-4`): 0 éxitos con recompensa sparse.
- [x] Probar reward shaping potencial como ablación separada.
- [x] Ejecutar ablación DQN-SB3 de 20k por modo en seed `54321`: sparse 0/117,
  distancia 0/71, waypoints 1/41; ver `docs/resultados_ablacion_recompensa.md`.
  El preview se activó por solicitud y se mantuvo el vector de observación.
- [x] Implementar wrapper de potencial con sub-metas ordenadas por una ruta
  transitable conocida.
- [ ] Extraer/verificar waypoints de corredores para la seed piloto antes de
  entrenar con shaping por ruta; no usar puntos inventados en línea recta.
- [x] Extraer waypoints NBT de una ruta candidata para seed `54321` y verificar
  físicamente el spawn más el primer tramo de escaleras.
- [x] Ejecutar DQN con shaping por ruta en `54321` (20k pasos): varios episodios
  alcanzaron 3/3 checkpoints y 90% de reducción de distancia (proxy), pero 0 éxitos.
- [x] Validar en Minecraft el desvío desde el tercer checkpoint hasta la AABB:
  este por el pasillo, norte, oeste y sur; llegada observada en
  `(-707.75, 67, -394.87)` con `is_success=True`.
- [x] Reanudar DQN `54321` 10k pasos con la ruta completa: 0 éxitos,
  máximo 6/7 checkpoints y 90% de reducción proxy. Evaluación greedy no
  completó la ruta.
- [x] Ablación de radios específicos en el giro final (`0.6` y `0.8` bloques):
  10k pasos adicionales, 0 éxitos y máximo 6/7 checkpoints; sin mejora observable.
- [x] Implementar curriculum común para los tres algoritmos: entrada final (25k),
  desvío desde checkpoint 3 (50k), ruta completa desde spawn (125k); las
  coordenadas quedan fuera de la observación.
- [x] Definir protocolo de comparación congelado
  (`docs/protocolo_comparacion.md`, `configs/comparison_protocol.json`):
  comparación principal 200k curriculum, 30 episodios de evaluación por etapa,
  seeds de entrenamiento/validación/test separadas.
- [x] Implementar logging común de episodios (`episodes.jsonl`, `summary.json`)
  para PPO-SB3, DQN-SB3 y DQN propio, y resumidor
  `fortress-summarize-runs` que también lee `monitor.csv` de SB3.
- [x] Agregación multi-seed en el resumidor: media ± desviación, `n_runs`,
  training seeds, éxito agrupado e intervalo de Wilson.
- [x] Planner de experimentos (`fortress-plan-experiments`): valida el protocolo
  y genera los comandos de pilot, primary, evaluación, varianza, ablación y
  baseline sin ejecutar Minecraft.
- [x] Documentar instalación Windows/Linux (`docs/instalacion.md`),
  `environment.yml`, `scripts/preflight.py` y CI multiplataforma de tests.
- [x] Ejecutar primary con 200k pasos por algoritmo: full route PPO 13/268
  (4,85%), DQN propio 1/819 (0,12%), DQN-SB3 0/451; ver reporte de resultados.
- [x] Implementar evaluador determinista por etapa (30 episodios, entorno base,
  IC95, pasos, progreso, waypoints, muertes y timeouts).
- [ ] Re-ejecutar evaluación determinista con el modelo de cada etapa
  (`--model-source stage`), corrigiendo la evaluación previa que usó el modelo
  `full_route` en las tres etapas.
- [ ] Evaluar en una world seed de validación/test verificada y congelar modelos
  antes de afirmar generalización.
- [ ] Preparar coordenadas verificadas de fortress/entrada/lava well room para
  al menos una segunda seed antes de entrenar o reportar generalización.
- [x] Ejecutar DQN-SB3 como referencia pareada al DQN propio.
- [x] Mantener iguales observación, acciones, presupuesto de interacciones y seed
  en el primary.
- [x] Evaluar por etapa tasas de éxito, IC95, pasos, progreso, waypoints, muertes
  y timeouts; generalización en seeds reservadas sigue pendiente.
- [ ] Si hace falta, implementar simulador Gymnasium compacto como respaldo.
- [ ] Documentar resultados, limitaciones y reproducibilidad.

## Pendiente para continuar

La seed `54321`, el AABB de lava well room y la ruta verificable están fijados.
El primary y la evaluación determinista por etapas se completaron; no hubo éxitos
deterministas en ruta completa. Falta validar en seeds reservadas antes de
generalizar y ampliar el análisis de variabilidad.
