# Handoff — Máquina de entrenamiento

**Para:** agente de IA que operará la máquina de entrenamiento  
**Proyecto:** Navegación RL en Nether Fortress con Minecraft Java 1.21.0 + CraftGround  
- **Repo:** `git@github.com:Vicente-021/ProyectoRL.git`
- **Rama:** `main`
- **Baseline de código de este handoff:** commit `957d643`
- **Instalación:** [`docs/instalacion.md`](instalacion.md) (Windows y Linux)
- **Verificación rápida:** `python scripts/preflight.py`
- **Documento:** este archivo se agregó en un commit posterior, solo de documentación.

Tu tarea es **ejecutar y reportar**, no rediseñar el protocolo. Si algo no coincide con este documento, detente y reporta antes de gastar horas de cómputo.

---

## 0. Contexto: qué cambió desde el último pull

El último estado conocido antes de este trabajo era `769efe3` (“Show curriculum agent preview by default”). Desde entonces se agregó:

### DQN propio

- `src/fortress_rl/dqn.py`: implementación compacta en PyTorch con replay buffer, target network, epsilon-greedy, Huber loss, gradient clipping, checkpoints y carga.
- `src/fortress_rl/train_dqn.py`: runner del DQN propio, compatible con el mismo entorno, observación, acciones y wrappers de recompensa que SB3.
- `train_curriculum.py` acepta el algoritmo `dqn-own`.
- Tests: `test_dqn.py`, `test_train_dqn.py`, `test_train_dqn_integration.py`.

### Logging común

- `src/fortress_rl/episode_logging.py`: esquema común `episodes.jsonl`, acumulador de episodios, `summary.json` y callback para SB3.
- PPO-SB3, DQN-SB3 y DQN propio escriben el mismo formato.
- `src/fortress_rl/summarize_runs.py`: resumidor CSV/JSON; con `--aggregate` agrupa por algoritmo, etapa, world seed y fuente, con media ± desviación, `n_runs`, training seeds y éxito agrupado.
- Tests: `test_episode_logging.py`, `test_episode_logging_callback.py`, `test_summarize_runs.py`.

### Protocolo

- `docs/protocolo_comparacion.md`: protocolo congelado versión 1.0.
- `configs/comparison_protocol.json`: parámetros machine-readable.
- Comparación principal: DQN propio vs DQN-SB3 vs PPO-SB3, currículum por ruta sobre world seed `54321`, 200k pasos por algoritmo, training seed 0 como mínimo.
- Evaluación: 30 episodios deterministas por etapa, entorno base sin shaping.
- Generalización: deshabilitada hasta tener world seed de test verificada.
- Tests: `test_comparison_protocol.py`.

### Planner

- `src/fortress_rl/plan_experiments.py`: valida el protocolo y genera comandos de `pilot`, `primary`, `variance`, `ablation` y `baseline` sin ejecutar nada.
- Tests: `test_plan_experiments.py`.

### Correcciones menores

- `WaypointPotentialReward` ahora anula el potencial en cualquier estado terminal, no solo en éxito.
- `preview.py` se refactorizó para ser reutilizable por SB3 y por el DQN propio.
- `pyproject.toml` agrega `torch` a `training` y los entry points `fortress-train-dqn`, `fortress-summarize-runs`, `fortress-plan-experiments`.
- README/TODO/RESUMEN actualizados.

**Suite actual:** 92 tests unitarios, sin SB3 ni Minecraft.

---

## 1. Estado experimental actual

- El protocolo principal está congelado.
- El primary de 200k se completó localmente para DQN propio, DQN-SB3 y PPO-SB3;
  sus artefactos viven en `runs/primary/w54321_t0/` y no se versionan.
- La evaluación determinista por etapas está implementada. La primera corrida
  usó el modelo `full_route` en las tres etapas; el evaluador fue corregido para
  usar el modelo de cada etapa (`--model-source stage`, por defecto). Falta
  re-ejecutar la evaluación corregida en la world seed `54321`.
- En la evaluación anterior (modelo `full_route` en todas las etapas) la ruta
  completa dio 0/30 para los tres algoritmos.
- No existe una world seed de test verificada.
- Por tanto:
  - no afirmes generalización,
  - no compares PPO sparse contra DQN con shaping como si fuera pareado.

---

## 2. Preflight obligatorio

Ejecuta desde la raíz del proyecto.

### 2.1 Git

```bash
git pull
git status
git log --oneline -5
```

Requisitos:

- Rama `main`.
- Working tree limpio.
- Código base mínimo: `957d643`. Si el HEAD es posterior, revisa qué cambió antes de continuar.
- Anota el hash exacto: `git rev-parse HEAD`.

### 2.2 Entorno

Activa el entorno de CraftGround (Windows/Miniforge o Linux/Conda):

```bash
conda activate craftground-mc121
python -m pip install -e ".[minecraft,training]"
```

Verifica:

```bash
python --version
python -c "import torch, gymnasium, stable_baselines3, craftground; print(torch.__version__, gymnasium.__version__, stable_baselines3.__version__)"
java -version
javac -version
cmake --version
```

Requisitos:

- Python 3.11.
- JDK 21 completo (`java` y `javac`).
- CMake >= 3.28 en Linux; >= 4.2 en Windows.
- CraftGround 2.7.4.
- PyTorch CPU (o CUDA si está disponible, pero el protocolo fija `cpu`).
- Stable-Baselines3 `>=2.4,<3`.
- `tensorboard` y `psutil`.

La guía de instalación completa, con Windows y Linux, está en
[`docs/instalacion.md`](instalacion.md). El resumen de verificación es:

```bash
python scripts/preflight.py
```

### 2.3 Tests y protocolo

```bash
python -m unittest discover -s tests
python -m fortress_rl.plan_experiments --check
```

Esperado:

- 92 tests OK (o más si el repo avanzó).
- `Protocolo válido: configs/comparison_protocol.json`.

### 2.4 Generar el plan

```bash
python -m fortress_rl.plan_experiments --format shell \
  --output plans/experimentos.sh
```

El plan completo tiene 11 comandos:

- 3 pilot
- 1 primary (seed 0)
- 1 evaluation (30 episodios deterministas por etapa/modelo)
- 2 variance (seeds 1 y 2)
- 3 ablation
- 1 baseline

**No ejecutes el script completo de una vez.** Sigue las puertas de este documento.

### 2.5 Recursos

- Puerto `8023` libre.
- Sin procesos Java/Minecraft huérfanos.
- Disco suficiente para `runs/` (modelos MLP pequeños; los checkpoints suman, pero no deberían ser GB).
- RAM suficiente para el buffer DQN (50k × 992 floats × 2 ≈ 400 MB por agente DQN).
- Un solo Minecraft/CraftGround a la vez.

En Windows, el script del planner es `bash`. Puedes ejecutar los comandos uno a uno en PowerShell o usar Git Bash/WSL. Los comandos en sí son multiplataforma.

---

## 3. Smoke test (puerta G0)

**No lances 20k ni 200k sin este paso.**

Usa `--max-episode-steps 10` para que los episodios terminen rápido y se pruebe el logging. Usa directorios nuevos bajo `runs/smoke/`.

### 3.1 DQN propio

```bash
python -m fortress_rl.train_dqn \
  --world-seed 54321 --spawn -689.5 74 -382.5 --yaw 180 \
  --goal-min -715 62 -395 --goal-max -703 75 -383 \
  --waypoints-file configs/seed54321_route.json \
  --total-timesteps 64 --max-episode-steps 10 \
  --learning-starts 16 --batch-size 8 --buffer-size 200 \
  --checkpoint-freq 32 --hidden-sizes 32 \
  --device cpu --tick-rate 40 --image-size 160 90 \
  --no-preview --no-tensorboard --quiet-gradle \
  --run-dir runs/smoke/dqn_own
```

### 3.2 DQN-SB3

```bash
python -m fortress_rl.train_dqn_sb3 \
  --world-seed 54321 --spawn -689.5 74 -382.5 --yaw 180 \
  --goal-min -715 62 -395 --goal-max -703 75 -383 \
  --waypoints-file configs/seed54321_route.json \
  --total-timesteps 64 --max-episode-steps 10 \
  --learning-starts 16 --batch-size 8 --buffer-size 200 \
  --checkpoint-freq 32 \
  --device cpu --tick-rate 40 --image-size 160 90 \
  --no-preview --quiet-gradle \
  --run-dir runs/smoke/dqn_sb3
```

### 3.3 PPO-SB3

```bash
python -m fortress_rl.train_ppo \
  --world-seed 54321 --spawn -689.5 74 -382.5 --yaw 180 \
  --goal-min -715 62 -395 --goal-max -703 75 -383 \
  --waypoints-file configs/seed54321_route.json \
  --total-timesteps 64 --max-episode-steps 10 \
  --n-steps 64 --batch-size 16 --n-epochs 1 \
  --device cpu --tick-rate 40 --image-size 160 90 \
  --no-preview --quiet-gradle \
  --run-dir runs/smoke/ppo_sb3
```

### 3.4 Criterios de aceptación

Para cada smoke run:

- CraftGround arranca y cierra sin dejar procesos.
- Existe `config.json`.
- Existe `episodes.jsonl` **con al menos una línea**.
- Existe `summary.json`.
- El DQN propio guarda un `.pt` cargable.
- SB3 guarda checkpoints/modelo.
- Se genera `monitor`/TensorBoard en SB3.
- El callback de SB3 escribe episodios. **Este punto es el más importante**: el callback se probó con un `BaseCallback` falso, no contra SB3 real.
- Revisa `episodes.jsonl`: debe tener `algorithm`, `episode`, `steps`, `return`, `success`, `progress`, `waypoints_reached`, etc.

Si el callback no escribe episodios:

- Revisa la versión de SB3 y si `self.locals` incluye `dones`.
- No lances corridas largas hasta corregirlo.
- Reporta el error con traceback y versión exacta.

---

## 4. Baseline aleatorio

Es evaluación, no entrenamiento. Dura ~25–50 min.

```bash
python -m fortress_rl.baseline \
  --world-seed 54321 --spawn -689.5 74 -382.5 --yaw 180 \
  --goal-min -715 62 -395 --goal-max -703 75 -383 \
  --episodes 30 --max-episode-steps 500 \
  --tick-rate 40 --image-size 160 \
  --action-repeat 4 --frame-stack 4 --seed 0 \
  --output results/random_w54321.json
```

Guarda el JSON y reporta la tasa de éxito. El baseline de 100 decisiones que existía antes **no es comparable** con este de 500.

---

## 5. Pilot 20k (puerta G1)

Objetivo: validar el pipeline y obtener señal inicial, no la tabla final.

Genera los comandos:

```bash
python -m fortress_rl.plan_experiments --phase pilot --format shell
```

O ejecuta los tres comandos que imprime el planner. Condición:

- World seed `54321`.
- Ruta completa con `--waypoints-file configs/seed54321_route.json`.
- 20k pasos por algoritmo.
- Training seed 0.
- `tick_rate=40`, `image_size=160x90`, sin preview.

Duración aproximada: 2–4 h para los tres.

Después:

```bash
python -m fortress_rl.summarize_runs runs/pilot --aggregate \
  --output results/pilot_summary.csv
```

Criterio de la puerta:

- Si no hay ningún progreso/checkpoints/señal, **detente** y reporta.
- Si hay señal, continúa.

---

## 6. Primary 200k (puerta G2)

### 6.1 Decisión sobre el 200k existente

Antes de correr:

- Si tu compañero entregó los `config.json`/`monitor`/modelos del 200k, verifica que coincidan con el protocolo:
  - world seed `54321`
  - curriculum `configs/seed54321_curriculum.json`
  - `tick_rate=40`
  - `action_repeat=4`
  - `frame_stack=4`
  - `max_episode_steps=500`
  - 200k pasos por algoritmo
  - pesos 1:2:5
  - training seed 0
- Si coincide, puedes reutilizar PPO-SB3 y DQN-SB3. El DQN propio probablemente haya que correrlo aparte.
- Si no coincide, **no lo reutilices**; se reporta como piloto y se repite.

`train_curriculum` rechaza un `--run-dir` existente y no vacío. Usa directorios nuevos.

### 6.2 Comando principal

```bash
python -m fortress_rl.plan_experiments --phase primary --format shell
```

El comando generado es equivalente a:

```bash
python -m fortress_rl.train_curriculum \
  --curriculum configs/seed54321_curriculum.json \
  --algorithms dqn-own dqn ppo \
  --total-timesteps 200000 \
  --tick-rate 40 --image-size 160 90 \
  --action-repeat 4 --frame-stack 4 --max-episode-steps 500 \
  --seed 0 --device cpu \
  --run-dir runs/primary/w54321_t0 --no-preview
```

Duración aproximada:

- Desde cero, tres algoritmos: 17–33 h.
- Solo DQN propio: 5,5–11 h.
- Añade evaluación aparte.

Mientras corre:

- No edites código, observación, acciones, recompensa, radios ni protocolo.
- Revisa `episodes.jsonl` y `summary.json` por etapa.
- Si hay cierres inesperados, guarda logs y no reinicies a ciegas.

Criterio de la puerta:

- Al menos un algoritmo debe obtener algún éxito en ruta completa.
- Si todos quedan en 0, reporta y no escales a varianza.

---

## 7. Varianza y ablación

### Varianza

```bash
python -m fortress_rl.plan_experiments --phase variance --format shell
```

Son seeds 1 y 2; 34–67 h extra. Solo si el tiempo lo permite y primary pasó.

### Ablación de recompensa

```bash
python -m fortress_rl.plan_experiments --phase ablation --format shell
```

Son 3 × 20k (sparse, distancia, ruta): 2–4 h. Es la ablación de H3.

---

## 8. Artefactos y evaluación

### 8.1 Qué guardar de cada run

- `config.json`
- `episodes.jsonl`
- `summary.json`
- `monitor` o `monitor.csv`
- `tensorboard/` (si existe)
- modelo final (`.pt` o `.zip`)
- checkpoints (opcional; no versionar)

`runs/` y `results/` están ignorados por Git. Copia los artefactos a almacenamiento compartido; no los commitees.

### 8.2 Congelamiento

Antes de evaluar en test:

- Copia modelos finales y configs a una carpeta `artifacts/frozen/<run>/`.
- Calcula SHA256.
- Registra el commit exacto y las versiones.
- No sobrescribas esos artefactos.

El evaluador copia por defecto los modelos, configs y waypoints de cada etapa a
`artifacts/frozen/<run>/<algoritmo>/<etapa>/`, calcula SHA256 y registra el
commit antes de evaluar. El directorio congelado no se sobrescribe.

### 8.3 Evaluación

Con el evaluador corregido, cada etapa se evalúa con su propio modelo desde su
propio spawn:

- Política determinista.
- Entorno base sin shaping.
- 30 episodios por etapa/modelo.
- Seeds de evaluación fijas.
- JSON con éxito, IC95, pasos, progreso, checkpoints, muertes y timeouts.

El comando por defecto (`--model-source stage`) guarda el resultado en
`results/primary_stage_evaluation_w54321_t0.json` y los modelos congelados en
`artifacts/frozen/primary_stage_w54321_t0/`. Para el análisis de transferencia
anterior, usar `--model-source full_route` con otro `--output` y `--frozen-dir`.

Para repetir sin sobrescribir, genera los comandos con el planner:

```bash
python -m fortress_rl.plan_experiments --phase evaluation --format shell
```

No hay world seed de test; esta evaluación no permite afirmar generalización.

---

## 9. Resumen y reporte

Con los logs copiados:

```bash
python -m fortress_rl.summarize_runs runs/ --aggregate \
  --output results/run_summary_aggregate.csv
```

Reporta:

- commit hash y versiones;
- comandos exactos;
- duración y throughput;
- por etapa: episodios, éxitos, tasa, pasos, checkpoints, muertes/timeouts;
- anomalías;
- rutas de artefactos;
- qué se reutilizó y qué se repitió.

Métricas de entrenamiento solo como diagnóstico. La tabla final usa evaluación determinista.

---

## 10. Qué no hacer

- No cambiar la observación 3×3×3, acciones, `action_repeat`, `frame_stack`, `max_episode_steps` ni `tick_rate`.
- No cambiar radios de waypoints ni reward shaping sin actualizar el protocolo y repetir condiciones.
- No ajustar hiperparámetros después de ver test.
- No evaluar en test antes de congelar.
- No lanzar dos Minecraft en el puerto 8023.
- No commitear `runs/`, `results/`, modelos ni checkpoints.
- No usar la tabla de la captura 200k como resultado final.
- No lanzar el script completo del planner sin pasar por smoke y pilot.

---

## 11. Comandos rápidos

```bash
# Preflight
git pull
conda activate craftground-mc121
python -m pip install -e ".[minecraft,training]"
python -m unittest discover -s tests
python -m fortress_rl.plan_experiments --check

# Plan
python -m fortress_rl.plan_experiments --format shell --output plans/experimentos.sh

# Fases
python -m fortress_rl.plan_experiments --phase pilot --format shell
python -m fortress_rl.plan_experiments --phase primary --format shell
python -m fortress_rl.plan_experiments --phase variance --format shell
python -m fortress_rl.plan_experiments --phase ablation --format shell
python -m fortress_rl.plan_experiments --phase baseline --format shell

# Resumen
python -m fortress_rl.summarize_runs runs/ --aggregate --output results/run_summary_aggregate.csv
```

Si algo falla, prioriza: **detener, guardar logs, reportar**. No improvises cambios de protocolo en la máquina de entrenamiento.
