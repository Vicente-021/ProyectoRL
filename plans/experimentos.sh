#!/usr/bin/env bash
set -euo pipefail

# Protocolo 1.0 (frozen)
# Ejecutar desde la raíz del proyecto con el entorno craftground-mc121 activo.
# El planner solo genera comandos; no lanza Minecraft ni entrenamiento.
# No evaluar en la seed de test hasta congelar los modelos.

# === pilot ===
# pilot/dqn-own_w54321_t0
# Pilot de paridad; no se reporta como resultado final.
# Ruta completa con waypoint potential shaping.
python -m fortress_rl.train_dqn --world-seed 54321 --spawn -689.5 74.0 -382.5 --yaw 180.0 --goal-min -715.0 62.0 -395.0 --goal-max -703.0 75.0 -383.0 --tick-rate 40 --image-size 160 90 --action-repeat 4 --frame-stack 4 --max-episode-steps 500 --device cpu --no-preview --quiet-gradle --total-timesteps 20000 --seed 0 --waypoints-file configs/seed54321_route.json --run-dir runs/pilot/dqn-own_w54321_t0
# pilot/dqn-sb3_w54321_t0
# Pilot de paridad; no se reporta como resultado final.
# Ruta completa con waypoint potential shaping.
python -m fortress_rl.train_dqn_sb3 --world-seed 54321 --spawn -689.5 74.0 -382.5 --yaw 180.0 --goal-min -715.0 62.0 -395.0 --goal-max -703.0 75.0 -383.0 --tick-rate 40 --image-size 160 90 --action-repeat 4 --frame-stack 4 --max-episode-steps 500 --device cpu --no-preview --quiet-gradle --total-timesteps 20000 --seed 0 --waypoints-file configs/seed54321_route.json --run-dir runs/pilot/dqn-sb3_w54321_t0
# pilot/ppo-sb3_w54321_t0
# Pilot de paridad; no se reporta como resultado final.
# Ruta completa con waypoint potential shaping.
python -m fortress_rl.train_ppo --world-seed 54321 --spawn -689.5 74.0 -382.5 --yaw 180.0 --goal-min -715.0 62.0 -395.0 --goal-max -703.0 75.0 -383.0 --tick-rate 40 --image-size 160 90 --action-repeat 4 --frame-stack 4 --max-episode-steps 500 --device cpu --no-preview --quiet-gradle --total-timesteps 20000 --seed 0 --waypoints-file configs/seed54321_route.json --run-dir runs/pilot/ppo-sb3_w54321_t0

# === primary ===
# primary/w54321_t0
# Comparación principal; mismas etapas y presupuesto para los tres algoritmos.
# Reutilizar PPO/DQN-SB3 existentes solo si su config.json coincide.
python -m fortress_rl.train_curriculum --curriculum configs/seed54321_curriculum.json --algorithms dqn-own dqn ppo --total-timesteps 200000 --tick-rate 40 --image-size 160 90 --action-repeat 4 --frame-stack 4 --max-episode-steps 500 --seed 0 --device cpu --run-dir runs/primary/w54321_t0 --no-preview

# === evaluation ===
# evaluation/w54321_t0
# Política determinista en entorno base sin shaping.
# Congela el modelo de cada etapa y lo evalúa en su propio spawn.
python -m fortress_rl.evaluate_curriculum --protocol configs/comparison_protocol.json --runs-root runs/primary/w54321_t0 --frozen-dir artifacts/frozen/primary_stage_w54321_t0 --output results/primary_stage_evaluation_w54321_t0.json --episodes-per-stage 30 --seed-base 10000 --model-source stage

# === variance ===
# variance/w54321_t1
# Extensión de varianza; ejecutar solo después de la fase primary.
# Misma condición y presupuesto que primary.
python -m fortress_rl.train_curriculum --curriculum configs/seed54321_curriculum.json --algorithms dqn-own dqn ppo --total-timesteps 200000 --tick-rate 40 --image-size 160 90 --action-repeat 4 --frame-stack 4 --max-episode-steps 500 --seed 1 --device cpu --run-dir runs/variance/w54321_t1 --no-preview
# variance/w54321_t2
# Extensión de varianza; ejecutar solo después de la fase primary.
# Misma condición y presupuesto que primary.
python -m fortress_rl.train_curriculum --curriculum configs/seed54321_curriculum.json --algorithms dqn-own dqn ppo --total-timesteps 200000 --tick-rate 40 --image-size 160 90 --action-repeat 4 --frame-stack 4 --max-episode-steps 500 --seed 2 --device cpu --run-dir runs/variance/w54321_t2 --no-preview

# === ablation ===
# ablation/sparse_terminal_w54321_t0
# Condición de recompensa: sparse_terminal.
# Mismo mundo, observación, acciones y presupuesto.
python -m fortress_rl.train_dqn_sb3 --world-seed 54321 --spawn -689.5 74.0 -382.5 --yaw 180.0 --goal-min -715.0 62.0 -395.0 --goal-max -703.0 75.0 -383.0 --tick-rate 40 --image-size 160 90 --action-repeat 4 --frame-stack 4 --max-episode-steps 500 --device cpu --no-preview --quiet-gradle --total-timesteps 20000 --seed 0 --run-dir runs/ablation/sparse_terminal_w54321_t0
# ablation/potential_distance_shaping_w54321_t0
# Condición de recompensa: potential_distance_shaping.
# Mismo mundo, observación, acciones y presupuesto.
python -m fortress_rl.train_dqn_sb3 --world-seed 54321 --spawn -689.5 74.0 -382.5 --yaw 180.0 --goal-min -715.0 62.0 -395.0 --goal-max -703.0 75.0 -383.0 --tick-rate 40 --image-size 160 90 --action-repeat 4 --frame-stack 4 --max-episode-steps 500 --device cpu --no-preview --quiet-gradle --total-timesteps 20000 --seed 0 --run-dir runs/ablation/potential_distance_shaping_w54321_t0 --reward-shaping
# ablation/waypoint_potential_shaping_w54321_t0
# Condición de recompensa: waypoint_potential_shaping.
# Mismo mundo, observación, acciones y presupuesto.
python -m fortress_rl.train_dqn_sb3 --world-seed 54321 --spawn -689.5 74.0 -382.5 --yaw 180.0 --goal-min -715.0 62.0 -395.0 --goal-max -703.0 75.0 -383.0 --tick-rate 40 --image-size 160 90 --action-repeat 4 --frame-stack 4 --max-episode-steps 500 --device cpu --no-preview --quiet-gradle --total-timesteps 20000 --seed 0 --run-dir runs/ablation/waypoint_potential_shaping_w54321_t0 --waypoints-file configs/seed54321_route.json

# === baseline ===
# baseline/random_w54321
# Política uniforme; no usa RGB ni shaping.
# Mismo horizonte de 500 decisiones que la evaluación.
python -m fortress_rl.baseline --world-seed 54321 --spawn -689.5 74.0 -382.5 --yaw 180.0 --goal-min -715.0 62.0 -395.0 --goal-max -703.0 75.0 -383.0 --episodes 30 --max-episode-steps 500 --tick-rate 40 --image-size 160 --action-repeat 4 --frame-stack 4 --seed 0 --output results/random_w54321.json

# SKIP generalization: Falta al menos una world seed de test verificada
