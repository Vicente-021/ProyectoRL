# ProyectoRL

Agente de RL para navegar desde una entrada conocida de una Nether Fortress
hacia la lava well room. El entorno principal es Minecraft Java 1.21.0 mediante
CraftGround; el simulador propio se reserva como respaldo.

El diseño experimental congelado está en
[`docs/protocolo_comparacion.md`](docs/protocolo_comparacion.md) y sus parámetros
machine-readable en
[`configs/comparison_protocol.json`](configs/comparison_protocol.json). La
comparación principal es DQN propio vs DQN-SB3 vs PPO-SB3 bajo el mismo
curriculum de ruta, con evaluación determinista por etapa.

Puedes validar el protocolo y generar los comandos exactos sin ejecutar nada:

```bash
python -m fortress_rl.plan_experiments --check
python -m fortress_rl.plan_experiments --format shell \
  --output plans/experimentos.sh
python -m fortress_rl.plan_experiments --phase primary --format shell
```

El planner no instala dependencias ni lanza Minecraft; solo genera las fases
`pilot`, `primary`, `variance`, `ablation` y `baseline` del protocolo.

## Instalación

La guía completa para **Windows y Linux** está en
[`docs/instalacion.md`](docs/instalacion.md). Incluye:

- crear el entorno Conda desde [`environment.yml`](environment.yml),
- JDK 21, CMake, compilador C++ y librerías nativas,
- PyTorch CPU y `pip install -e ".[minecraft,training]"`,
- verificación con `python scripts/preflight.py`,
- ejecución con o sin pantalla,
- problemas comunes.

Resumen mínimo, desde la raíz del repo:

```bash
conda env create -f environment.yml
conda activate craftground-mc121
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[minecraft,training]"
python scripts/preflight.py
python -m unittest discover -s tests -v
```

## Wrapper inicial

El wrapper `fortress_rl.NetherFortressEnv` convierte CraftGround en un entorno
Gymnasium con seis macros discretas, observación local de bloques (one-hot),
frame stacking y recompensa terminal dispersa. La coordenada de meta solo se
usa internamente para recompensa/evaluación, no se entrega a la política.

La máquina que crea CraftGround debe incluir `tick rate 20` en sus comandos de
inicialización. Los smoke tests del proyecto encontraron que el tick rate
predeterminado de 10.000 puede producir retrasos severos en este equipo.

Ejemplo de creación (usar coordenadas medidas para una fortress real de la
misma seed y versión):

```python
from fortress_rl import (
    GoalBounds,
    NetherFortressEnv,
    SpawnPoint,
    make_craftground_env,
)

env = make_craftground_env(
    world_seed=seed,
    goal_bounds=GoalBounds((xmin, ymin, zmin), (xmax, ymax, zmax)),
    spawn_points=[SpawnPoint(x, y, z, yaw=90)],
)
try:
    observation, info = env.reset(seed=0)
    observation, reward, terminated, truncated, info = env.step(
        NetherFortressEnv.ACTION_FORWARD
    )
finally:
    env.close()
```

`close()` termina CraftGround y limpia también el cliente/Gradle asociado a esta
instancia, sin buscar ni cerrar otras instancias de Minecraft. Las entradas y
coordenadas objetivo todavía deben prepararse para cada seed.
Las pruebas unitarias del wrapper se ejecutan con:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Baseline aleatorio y benchmark

El runner ejecuta acciones uniformemente aleatorias y reporta tasa de éxito,
duración de episodios, acciones por tipo y decisiones por segundo. El seed
controla tanto la secuencia aleatoria como los resets. Con el entorno
`craftground-mc121` activo, se puede correr un piloto corto en la fortress
aprobada así:

```bash
PYTHONPATH=src python -m fortress_rl.baseline \
  --episodes 5 --max-episode-steps 100 --seed 0 \
  --output results/random_baseline.json
```

Por defecto usa el mundo seed `12345`, spawn `(95.5,61,736.5)` y la región meta
`(66,55,668)`–`(78,68,680)`. Se pueden cambiar con `--world-seed`, `--spawn`,
`--yaw`, `--goal-min` y `--goal-max`. Los informes bajo `results/` se ignoran
en Git; `env.close()` se ejecuta también si el benchmark falla.

## Entrenamiento PPO en Minecraft

El script entrena PPO de Stable-Baselines3 **directamente en Minecraft Java
1.21.0**, lanzado y controlado por CraftGround; no usa el simulador de respaldo.
Durante `learn()`, PPO muestrea estocásticamente una de las seis acciones desde
su distribución categórica; no elige siempre la acción de mayor probabilidad.
La duración de cada macro sigue fija (`action_repeat=4`); lo estocástico es qué
movimiento selecciona la política.
La configuración predeterminada es el mundo piloto documentado: seed `12345`,
entrada `(95.5, 61, 736.5)` mirando al norte (`yaw=0`) y meta
`(66,55,668)`–`(78,68,680)`. Si se cambia la seed, también hay que indicar las
coordenadas de entrada y meta correspondientes a esa seed. El cliente usa por
defecto resolución visible de `640×360`; `--image-size 64 64` la reduce para
priorizar throughput.

En Windows, usar Miniforge/Conda con Python 3.11, JDK 21 y las bibliotecas
nativas necesarias. CraftGround compila su módulo C++ al primer arranque; se
requieren Visual Studio con las herramientas de C++ y CMake 4.2 o superior
(Visual Studio 18 necesita CMake 4.2+). La guía completa para Windows y Linux
está en [`docs/instalacion.md`](docs/instalacion.md); resumen para Windows:

```bash
conda create -n craftground-mc121 python=3.11 -y
conda activate craftground-mc121
conda install -c conda-forge openjdk=21 cmake=4.4 glew libpng libzlib -y
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[minecraft,training]"
```

Después de instalar Miniforge o ejecutar `conda init powershell`, cierra y abre
una terminal nueva para que `conda activate` quede disponible.

El primer arranque de CraftGround descarga y compila Minecraft; puede tardar
varios minutos. El runner muestra por defecto el progreso de Gradle. Usa
`--quiet-gradle` solo si quieres ocultarlo.
CraftGround minimiza inicialmente su cliente. En Windows, el runner muestra por
defecto una ventana de vista previa en vivo con el POV que recibe el agente;
usa `--no-preview` para desactivarla. `--hide-window` deja además minimizado el
cliente nativo de CraftGround.
El audio está silenciado por defecto para evitar fallos del backend OpenAL de
Windows; puedes activarlo con `--audio`.

### Tickrate y velocidad de entrenamiento

CraftGround sincroniza cada acción del agente con un tick del cliente y otro
del servidor. Por eso un tickrate mayor no implica automáticamente más acciones
de RL por segundo; también puede alterar la física o sobrecargar el juego. El
valor estable medido hasta ahora es `20`. Un primer benchmark corto (3 episodios,
50 decisiones) dio 5.34 decisiones/s a 20 TPS y 10.30 decisiones/s a 40 TPS;
cuatro macros forward recorrieron 2.978 bloques a ambas tasas. Es evidencia
preliminar, no una comparación estadística definitiva. Se puede probar otro valor en el
baseline, PPO o DQN con `--tick-rate`, manteniendo iguales los demás parámetros:

```bash
python -m fortress_rl.baseline --episodes 3 --max-episode-steps 100 --seed 0 --tick-rate 20 --output results/tps20.json
python -m fortress_rl.baseline --episodes 3 --max-episode-steps 100 --seed 0 --tick-rate 40 --output results/tps40.json
```

Compara `policy_steps_per_second` y la mediana de tiempo de episodio. `40` es un
candidato prometedor para el siguiente piloto; conserva `20` como referencia y
repite la medición si se necesita una conclusión rigurosa.

Iniciar el entrenamiento con los valores piloto:

```bash
python -m fortress_rl.train_ppo --total-timesteps 100000
```

Para comprobar rápidamente la integración Minecraft–PPO sin ejecutar 1024 pasos
de rollout, usa una actualización pequeña:

```bash
python -m fortress_rl.train_ppo --total-timesteps 64 --n-steps 64 \
  --batch-size 16 --n-epochs 1 --device cpu
```

También queda disponible el comando `fortress-train-ppo`. Cada ejecución crea
un directorio fechado bajo `runs/` y guarda allí el modelo final, checkpoints,
configuración y registro de episodios; TensorBoard puede abrirse con
`tensorboard --logdir runs`. Para una prueba corta del pipeline se puede usar
`--total-timesteps 2048`. Se puede reanudar desde un checkpoint con
`--resume-from ruta/al/checkpoint.zip`; en ese caso, `--total-timesteps` indica
cuántas acciones nuevas entrenar. La recompensa actual es dispersa (solo se
recibe al llegar a la sala), así que una ejecución corta comprueba la
integración, no que el agente ya haya aprendido la ruta.

Para terminar un episodio antes de una caída profunda y rellenar pequeños
huecos de un bloque en el piso de la fortaleza, PPO acepta `--death-y` y
`--repair-small-gaps`. Una caída o muerte termina el episodio con recompensa
negativa `-1` por defecto; `--failure-penalty` permite ajustar su magnitud. El
shaping del paso terminal se omite ante fallos para conservar esa señal. El
parche solo coloca un bloque de nether bricks delante
del agente cuando el hueco es aire y hay piso de nether bricks a ambos lados;
no cubre bordes abiertos ni terreno desconocido. El bloque queda en el mundo
durante la ejecución. Ajusta `--death-y` a una altura inferior al piso normal
del tramo:

```bash
python -m fortress_rl.train_ppo --world-seed 54321 \
  --spawn -701.5 67 -390.5 --yaw -90 \
  --goal-min -715 62 -395 --goal-max -703 75 -383 \
  --waypoints-file configs/seed54321_route.json \
  --death-y 60 --repair-small-gaps --preview
```

Para empezar en el desvío desde el checkpoint 3, usa los waypoints de esa etapa,
que comienzan en `(-699.5, 67, -390.5)`. El archivo `configs/seed54321_intermediate_route.json`
corresponde al spawn `(-701.5, 67, -390.5)` y no debe combinarse con los waypoints
de la ruta completa:

```bash
python -m fortress_rl.train_ppo --world-seed 54321 \
  --spawn -701.5 67 -390.5 --yaw -90 \
  --goal-min -715 62 -395 --goal-max -703 75 -383 \
  --waypoints-file configs/seed54321_intermediate_route.json \
  --death-y 60 --repair-small-gaps --failure-penalty 1 --preview
```

Para el piloto PPO ajustado, un comando de ejemplo es:

```bash
python -m fortress_rl.train_ppo --total-timesteps 20000 \
  --gamma 0.995 --gae-lambda 0.98 --ent-coef 0.03 --learning-rate 0.0001
```

## Piloto DQN de Stable-Baselines3

Para comparar otra familia de algoritmos en el mismo entorno y con la misma
recompensa sparse:

```bash
python -m fortress_rl.train_dqn_sb3 --total-timesteps 20000
```

El piloto informa también la mayor reducción de distancia a la AABB de la meta.
Es un proxy de progreso, no la longitud exacta del camino. Si no alcanza el 25%,
el siguiente experimento será una ablación separada con reward shaping:

```bash
python -m fortress_rl.train_dqn_sb3 --total-timesteps 20000 --reward-shaping
```

El shaping potencial solo usa posición y meta para modificar la recompensa; no
añade esas coordenadas a la observación de la política.

### Sub-metas por ruta transitable

La distancia euclídea puede premiar acercarse a través de una pared o de la
lava. Para usar checkpoints sobre corredores verificados, prepara un JSON con
coordenadas seguras de la ruta, en orden:

```json
{
  "waypoints": [[X1, Y1, Z1], [X2, Y2, Z2]],
  "radius": 1.5
}
```

Entrena DQN con potencial sobre la ruta:

```bash
python -m fortress_rl.train_dqn_sb3 --total-timesteps 20000 \
  --waypoints-file ruta/waypoints_seed_12345.json --tick-rate 40
```

Las coordenadas se usan solo en recompensa/métricas, nunca se agregan a la
observación del agente. **No inventes waypoints interpolando entre spawn y meta**:
deben estar dentro de corredores transitables y comprobarse en Minecraft. El
runner informa checkpoints alcanzados y distancia a la meta para evaluar.

### Curriculum por tramos

Para enseñar primero la entrada final, después el desvío y por último toda la
ruta desde el spawn, usa el curriculum verificado para la seed `54321`:

```bash
python -m fortress_rl.train_curriculum \
  --algorithms ppo dqn --total-timesteps 200000 --tick-rate 40
```

El presupuesto es **por algoritmo** y se reparte en 25k, 50k y 125k pasos.
PPO-SB3 y DQN-SB3 se ejecutan secuencialmente; cada etapa continúa los pesos de
la anterior y reinicia su contador. En DQN también reinicia la agenda de
exploración. El curriculum usa el mismo entorno, acciones y checkpoints
verificados, sin incluir las coordenadas en la observación. `runs/` conserva
configuración, modelos y métricas por algoritmo y etapa. Por defecto se abre una
vista PPO/DQN a `640x360`; `--no-preview --image-size 160 90` permite priorizar
velocidad en corridas sin pantalla. La resolución solo afecta al cliente visual:
el agente recibe el vector local de bloques, no los píxeles. La vista previa
amplía capturas pequeñas hasta 640×360 únicamente para mostrarlas.

El DQN propio también se puede usar en el curriculum:

```bash
python -m fortress_rl.train_curriculum \
  --algorithms dqn-own --total-timesteps 200000 --tick-rate 40
```

## DQN propio en PyTorch

`src/fortress_rl/dqn.py` implementa un DQN compacto e independiente de
Stable-Baselines3: replay buffer, red objetivo con actualización dura,
exploración epsilon-greedy, pérdida Huber, recorte de gradiente, checkpoints y
reanudación. El runner `fortress_rl.train_dqn` comparte el mismo entorno,
observación, acciones y wrappers de recompensa que los runners de SB3, de modo
que la comparación solo cambia la implementación del algoritmo.

```bash
python -m fortress_rl.train_dqn --total-timesteps 20000
```

La ablación con shaping por distancia y el entrenamiento con ruta usan los
mismos flags que el DQN de SB3:

```bash
python -m fortress_rl.train_dqn --total-timesteps 20000 --reward-shaping

python -m fortress_rl.train_dqn --total-timesteps 20000 \
  --waypoints-file configs/seed54321_route.json \
  --world-seed 54321 --spawn -689.5 74 -382.5 --yaw 180 \
  --goal-min -715 62 -395 --goal-max -703 75 -383
```

Los checkpoints son archivos `.pt` (no `.zip` de SB3) y se guardan bajo
`runs/dqn_own_<fecha>/checkpoints/`; `--resume-from` acepta uno de esos archivos
y `--reset-num-timesteps` reinicia contador y exploración para una etapa de
curriculum. Cada ejecución escribe `config.json`, `episodes.jsonl`,
`summary.json` y, salvo `--no-tensorboard`, curvas en `tensorboard/`. La opción
`--hidden-sizes 256 256` permite cambiar la arquitectura del MLP.

## Logs y resumen de runs

PPO-SB3, DQN-SB3 y el DQN propio escriben el mismo archivo
`runs/<run>/episodes.jsonl`, con una línea por episodio y los campos:
`algorithm`, `world_seed`, `training_seed`, `episode`, `steps`, `return`,
`terminal_reward`, `shaping_reward`, `success`, `failure_reason`, `progress`,
`waypoints_reached`, `waypoints_total` y `epsilon`. Al terminar, cada runner
escribe también `summary.json` con el agregado de episodios.

Para convertir todos los runs en una tabla común:

```bash
python -m fortress_rl.summarize_runs runs/ \
  --output results/run_summary.csv
```

Para la tabla multi-seed del protocolo, agrega por algoritmo, etapa, world seed
y fuente:

```bash
python -m fortress_rl.summarize_runs runs/ --aggregate \
  --output results/run_summary_aggregate.csv
```

La tabla agregada incluye `n_runs`, `training_seeds`, éxito agrupado, intervalo
de Wilson y media ± desviación de retorno, pasos, progreso y checkpoints. Con
una sola training seed, `success_rate_std` queda en 0 y `n_runs` deja explícita
la limitación.

El comando también está disponible como `fortress-summarize-runs`. Si un run
antiguo no tiene `episodes.jsonl`, el resumidor lee `monitor`/`monitor.csv` de
SB3 como respaldo, aunque en ese caso faltan checkpoints y progreso.
`results/` está ignorado por Git; para versionar tablas pequeñas usa
`git add -f` o una excepción en `.gitignore`.

## Evaluación determinista por etapas

Después de congelar los modelos primarios, evalúalos sin reward shaping sobre
30 episodios por etapa y algoritmo:

```bash
python -m fortress_rl.evaluate_curriculum \
  --protocol configs/comparison_protocol.json \
  --runs-root runs/primary/w54321_t0 \
  --frozen-dir artifacts/frozen/primary_stage_w54321_t0 \
  --output results/primary_stage_evaluation_w54321_t0.json \
  --model-source stage
```

Por defecto `--model-source stage` congela y evalúa el modelo de cada etapa
(`final_approach`, `detour_from_checkpoint3`, `full_route`) en su propio spawn.
Para reproducir el análisis de transferencia anterior, que evalúa el modelo
`full_route` desde las tres etapas, usar `--model-source full_route`.

El evaluador copia modelos, configs y waypoints congelados y registra sus
SHA256 antes de ejecutar. El JSON contiene tasa de éxito con IC95%, pasos,
progreso, waypoints, muertes, caídas, timeouts y throughput. Las coordenadas de
la ruta solo se usan para métricas; no se agregan a la observación. El comando
también está disponible como `fortress-evaluate-curriculum`.
