"""Train the project's own PyTorch DQN directly in Minecraft.

This runner mirrors the Stable-Baselines3 DQN pilot but uses
:class:`fortress_rl.dqn.DQNAgent`. It shares the CraftGround environment,
observation, action space and reward wrappers with the other runners, so the
comparison only changes the learning implementation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .env import GoalBounds, craftground_commands
from .episode_logging import (
    EpisodeAccumulator,
    EpisodeLogger,
    distance_to_goal,
)
from .preview import CraftGroundPreview
from .reward_shaping import PotentialDistanceReward, WaypointPotentialReward
from .train_ppo import (
    PILOT_GOAL_MAX,
    PILOT_GOAL_MIN,
    PILOT_SPAWN,
    PILOT_WORLD_SEED,
    configure_craftground_window,
    create_environment,
    validate_craftground_toolchain,
)


FINAL_MODEL_NAME = "dqn_nether_fortress_final.pt"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Entrena el DQN propio en PyTorch sobre Minecraft vía CraftGround, "
            "con la misma observación y acciones que los runners de SB3."
        )
    )
    parser.add_argument("--world-seed", default=PILOT_WORLD_SEED)
    parser.add_argument(
        "--spawn", type=float, nargs=3, default=PILOT_SPAWN, metavar=("X", "Y", "Z")
    )
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument(
        "--goal-min", type=float, nargs=3, default=PILOT_GOAL_MIN, metavar=("X", "Y", "Z")
    )
    parser.add_argument(
        "--goal-max", type=float, nargs=3, default=PILOT_GOAL_MAX, metavar=("X", "Y", "Z")
    )
    parser.add_argument("--port", type=int, default=8023)
    parser.add_argument("--tick-rate", type=int, default=20)
    parser.add_argument(
        "--image-size", type=int, nargs=2, default=(640, 360), metavar=("WIDTH", "HEIGHT")
    )

    parser.add_argument("--total-timesteps", type=int, default=20_000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-size", type=int, default=50_000)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--target-update-interval", type=int, default=1_000)
    parser.add_argument("--exploration-fraction", type=float, default=0.5)
    parser.add_argument("--exploration-final-eps", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument(
        "--hidden-sizes",
        type=int,
        nargs="+",
        default=(256, 256),
        metavar="SIZE",
        help="Capas ocultas del MLP, por ejemplo --hidden-sizes 256 256.",
    )

    parser.add_argument(
        "--reward-shaping",
        action="store_true",
        help="Usa shaping potencial por distancia; registra esta ejecución como ablación.",
    )
    parser.add_argument("--shaping-scale", type=float, default=0.05)
    parser.add_argument(
        "--waypoints-file",
        type=Path,
        help=(
            "JSON con checkpoints transitables [[x,y,z], ...]. "
            "Usa potencial por ruta en vez de distancia euclídea."
        ),
    )
    parser.add_argument("--waypoint-radius", type=float, default=1.5)

    parser.add_argument("--action-repeat", type=int, default=4)
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint-freq", type=int, default=5_000)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument(
        "--reset-num-timesteps",
        action="store_true",
        help="Al reanudar, reinicia contador y exploración para una etapa de curriculum.",
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Registra curvas en runs/<run>/tensorboard (requiere tensorboard).",
    )
    parser.add_argument("--quiet-gradle", action="store_true")
    parser.add_argument("--audio", action="store_true")
    parser.add_argument("--hide-window", action="store_true")
    parser.add_argument(
        "--preview",
        action=argparse.BooleanOptionalAction,
        default=os.name == "nt",
        help="Muestra en vivo el POV que recibe el agente.",
    )
    return parser


def _distance_to_goal(
    position: tuple[float, float, float],
    goal_min: tuple[float, float, float],
    goal_max: tuple[float, float, float],
) -> float:
    return distance_to_goal(position, goal_min, goal_max)


def _read_waypoints(
    path: Path, default_radius: float
) -> tuple[
    tuple[tuple[float, float, float], ...],
    tuple[float, ...] | None,
    float,
]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_waypoints = data["waypoints"]
        if not isinstance(raw_waypoints, list) or not raw_waypoints:
            raise ValueError("waypoints must be a non-empty list")
        waypoints = tuple(
            tuple(float(axis) for axis in point) for point in raw_waypoints
        )
        if any(
            len(point) != 3 or not all(math.isfinite(axis) for axis in point)
            for point in waypoints
        ):
            raise ValueError("each waypoint must be a finite [x, y, z]")
        radius = float(default_radius)
        if "radius" in data and default_radius == 1.5:
            radius = float(data["radius"])
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and greater than zero")
        raw_radii = data.get("waypoint_radii")
        if raw_radii is None:
            radii = None
        else:
            if not isinstance(raw_radii, list) or len(raw_radii) != len(waypoints):
                raise ValueError("waypoint_radii must match the waypoint count")
            radii = tuple(float(value) for value in raw_radii)
            if any(not math.isfinite(value) or value <= 0 for value in radii):
                raise ValueError("every waypoint radius must be finite and positive")
        return waypoints, radii, radius
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Waypoints JSON debe tener formato "
            '{"waypoints": [[x, y, z], ...], "radius": 1.5}.'
        ) from error


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.total_timesteps < 1:
        parser.error("--total-timesteps debe ser mayor que cero")
    if args.seed < 0:
        parser.error("--seed no puede ser negativo")
    if args.batch_size < 2 or args.buffer_size < args.batch_size:
        parser.error("--buffer-size debe ser >= --batch-size y el batch al menos 2")
    if args.learning_starts < 0:
        parser.error("--learning-starts no puede ser negativo")
    if args.train_freq < 1 or args.gradient_steps < 1:
        parser.error("--train-freq y --gradient-steps deben ser positivos")
    if args.target_update_interval < 1:
        parser.error("--target-update-interval debe ser positivo")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate debe ser un número finito mayor que cero")
    if not math.isfinite(args.gamma) or not 0.0 <= args.gamma <= 1.0:
        parser.error("--gamma debe estar entre 0 y 1")
    if not 0.0 < args.exploration_fraction <= 1.0:
        parser.error("--exploration-fraction debe estar en (0, 1]")
    if not 0.0 <= args.exploration_final_eps <= 1.0:
        parser.error("--exploration-final-eps debe estar entre 0 y 1")
    if not math.isfinite(args.max_grad_norm) or args.max_grad_norm < 0:
        parser.error("--max-grad-norm debe ser finito y no negativo")
    if not args.hidden_sizes or any(size < 1 for size in args.hidden_sizes):
        parser.error("--hidden-sizes debe contener enteros positivos")
    if args.reward_shaping and args.waypoints_file is not None:
        parser.error("--reward-shaping y --waypoints-file son opciones excluyentes")
    if (args.reward_shaping or args.waypoints_file is not None) and (
        not math.isfinite(args.shaping_scale) or args.shaping_scale <= 0
    ):
        parser.error("--shaping-scale debe ser un número finito mayor que cero")
    if args.waypoints_file is not None and not args.waypoints_file.is_file():
        parser.error(f"No existe el archivo de waypoints: {args.waypoints_file}")
    if not math.isfinite(args.waypoint_radius) or args.waypoint_radius <= 0:
        parser.error("--waypoint-radius debe ser un número finito mayor que cero")
    if args.action_repeat < 1 or args.frame_stack < 1:
        parser.error("--action-repeat y --frame-stack deben ser positivos")
    if args.max_episode_steps < 1 or args.checkpoint_freq < 1:
        parser.error("--max-episode-steps y --checkpoint-freq deben ser positivos")
    if not 1 <= args.port <= 65_535:
        parser.error("--port debe estar entre 1 y 65535")
    try:
        craftground_commands(args.tick_rate)
    except ValueError as error:
        parser.error(str(error))
    if any(dimension < 64 for dimension in args.image_size):
        parser.error("Cada dimensión de --image-size debe ser al menos 64")
    if args.resume_from is not None and not args.resume_from.is_file():
        parser.error(f"No existe el checkpoint indicado: {args.resume_from}")
    try:
        GoalBounds(tuple(args.goal_min), tuple(args.goal_max))
    except ValueError as error:
        parser.error(str(error))
    coordinates = (*args.spawn, args.yaw, *args.goal_min, *args.goal_max)
    if not all(math.isfinite(value) for value in coordinates):
        parser.error("Las coordenadas y la orientación deben ser valores finitos")


def _make_writer(enabled: bool, run_dir: Path):
    if not enabled:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("TensorBoard no está instalado; se omite el registro de curvas.")
        return None
    return SummaryWriter(str(run_dir / "tensorboard"))


def train(args: argparse.Namespace) -> Path:
    try:
        import torch  # noqa: F401
        from .dqn import DQNAgent, resolve_device
    except ImportError as error:
        raise SystemExit(
            "Faltan dependencias del DQN propio. Instala torch con "
            '`python -m pip install -e ".[training]"`.'
        ) from error

    validate_craftground_toolchain()
    if not args.audio:
        os.environ["ALSOFT_DRIVERS"] = "null"
    configure_craftground_window(args.hide_window or args.preview)

    if args.run_dir is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.run_dir = Path("runs") / f"dqn_own_{run_id}"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    waypoints = None
    waypoint_radii = None
    waypoint_radius = args.waypoint_radius
    if args.waypoints_file is not None:
        try:
            waypoints, waypoint_radii, waypoint_radius = _read_waypoints(
                args.waypoints_file, args.waypoint_radius
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        args.waypoint_radius = waypoint_radius

    try:
        resolved_device = resolve_device(args.device)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    base_environment = create_environment(args)
    environment = base_environment
    if waypoints is not None:
        environment = WaypointPotentialReward(
            base_environment,
            base_environment.goal_bounds,
            waypoints,
            gamma=args.gamma,
            scale=args.shaping_scale,
            waypoint_radius=waypoint_radius,
            waypoint_radii=waypoint_radii,
        )
    elif args.reward_shaping:
        environment = PotentialDistanceReward(
            base_environment,
            base_environment.goal_bounds,
            gamma=args.gamma,
            scale=args.shaping_scale,
        )

    observation_size = int(np.prod(environment.observation_space.shape))
    action_size = int(environment.action_space.n)
    if args.resume_from is not None:
        try:
            agent = DQNAgent.load(args.resume_from, device=resolved_device)
        except (OSError, ValueError) as error:
            environment.close()
            raise SystemExit(str(error)) from error
        if (
            agent.observation_size != observation_size
            or agent.action_size != action_size
        ):
            environment.close()
            raise SystemExit(
                "El checkpoint no coincide con el entorno actual: "
                f"esperaba obs/acciones {(observation_size, action_size)} y "
                f"encontró {(agent.observation_size, agent.action_size)}."
            )
    else:
        agent = DQNAgent(
            observation_size,
            action_size,
            hidden_sizes=tuple(args.hidden_sizes),
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            train_freq=args.train_freq,
            gradient_steps=args.gradient_steps,
            target_update_interval=args.target_update_interval,
            exploration_fraction=args.exploration_fraction,
            exploration_final_eps=args.exploration_final_eps,
            max_grad_norm=args.max_grad_norm,
            device=resolved_device,
            seed=args.seed,
        )
    agent.set_schedule(
        args.total_timesteps,
        reset_timesteps=args.resume_from is None or args.reset_num_timesteps,
    )

    writer = _make_writer(args.tensorboard, args.run_dir)
    preview = None
    if args.preview:
        preview = CraftGroundPreview(
            base_environment, "Minecraft 1.21 - Vista DQN propio (CraftGround)"
        )
        try:
            preview.open()
        except Exception as error:  # Tk/Pillow may be unavailable in headless runs.
            print(f"No se pudo abrir la vista previa: {error}")
            try:
                preview.close()
            except Exception:
                pass
            preview = None

    config: dict[str, Any] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["algorithm"] = "DQN-own"
    config["reward_mode"] = (
        "waypoint_potential_shaping"
        if waypoints is not None
        else (
            "potential_distance_shaping"
            if args.reward_shaping
            else "sparse_terminal"
        )
    )
    config["observation_size"] = observation_size
    config["action_size"] = action_size
    config["device"] = str(agent.device)
    if waypoints is not None:
        config["waypoints"] = waypoints
    if waypoint_radii is not None:
        config["waypoint_radii"] = waypoint_radii
    (args.run_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    initial_distance = _distance_to_goal(
        tuple(args.spawn), tuple(args.goal_min), tuple(args.goal_max)
    )
    waypoints_total = len(waypoints) if waypoints is not None else 0
    start_time = time.perf_counter()
    episodes_path = args.run_dir / "episodes.jsonl"
    logger = EpisodeLogger(
        episodes_path, append=args.resume_from is not None
    )
    accumulator = EpisodeAccumulator(
        algorithm="DQN-own",
        initial_distance=initial_distance,
        goal_min=tuple(args.goal_min),
        goal_max=tuple(args.goal_max),
        world_seed=str(args.world_seed),
        training_seed=args.seed,
    )

    def _write_scalar(tag: str, value: float, step: int) -> None:
        if writer is not None:
            writer.add_scalar(tag, value, step)

    try:
        observation, reset_info = environment.reset(seed=args.seed)
    except Exception:
        environment.close()
        raise
    accumulator.set_spawn_index(reset_info.get("spawn_index"))

    print(
        "Entrenamiento DQN propio "
        f"(seed del mundo: {args.world_seed}; pasos: {args.total_timesteps}; "
        f"dispositivo: {agent.device})."
    )
    try:
        for step in range(1, args.total_timesteps + 1):
            action = agent.act(observation)
            next_observation, reward, terminated, truncated, info = environment.step(
                action
            )
            agent.observe(
                observation,
                action,
                reward,
                next_observation,
                terminated=terminated,
                truncated=truncated,
            )

            done = bool(terminated or truncated)
            record = accumulator.update(
                reward,
                info,
                done=done,
                global_step=step,
                epsilon=agent.epsilon,
            )
            if record is not None:
                logger.log(record)

                _write_scalar("rollout/episode_return", record["return"], step)
                _write_scalar(
                    "rollout/episode_terminal_reward",
                    record["terminal_reward"],
                    step,
                )
                _write_scalar("rollout/episode_steps", record["steps"], step)
                _write_scalar("rollout/progress", record["progress"], step)
                _write_scalar("rollout/success", float(record["success"]), step)
                _write_scalar(
                    "rollout/waypoints_reached", record["waypoints_reached"], step
                )

                if (
                    record["success"]
                    or record["episode"] == 1
                    or record["episode"] % 25 == 0
                ):
                    print(
                        f"[progreso DQN propio] episodio={record['episode']} "
                        f"pasos={record['steps']} "
                        f"retorno={record['return']:.3f} "
                        f"progreso={record['progress']:.0%} "
                        f"checkpoints={record['waypoints_reached']}/"
                        f"{record['waypoints_total']} "
                        f"éxito={record['success']}"
                    )

                observation, reset_info = environment.reset(
                    seed=args.seed + record["episode"]
                )
                accumulator.start_episode(reset_info.get("spawn_index"))
            else:
                observation = next_observation

            if preview is not None:
                preview.refresh()

            if step % 1_000 == 0:
                _write_scalar("train/epsilon", agent.epsilon, step)
                _write_scalar("train/buffer_size", float(len(agent.buffer)), step)
                if agent.last_loss is not None:
                    _write_scalar("train/loss", agent.last_loss, step)

            if step % args.checkpoint_freq == 0:
                checkpoint_path = agent.save(
                    checkpoint_dir / f"dqn_own_{step}_steps.pt"
                )
                print(f"Checkpoint guardado en: {checkpoint_path}")
    except KeyboardInterrupt:
        interrupted_path = args.run_dir / "dqn_nether_fortress_interrupted.pt"
        agent.save(interrupted_path)
        print(f"Interrupción recibida; modelo guardado en: {interrupted_path}")
        raise
    finally:
        if preview is not None:
            preview.close()
        if writer is not None:
            writer.close()
        environment.close()

    wall_seconds = time.perf_counter() - start_time
    model_path = args.run_dir / FINAL_MODEL_NAME
    agent.save(model_path)
    summary = logger.summary()
    summary.update(
        {
            "algorithm": "DQN-own",
            "world_seed": str(args.world_seed),
            "training_seed": args.seed,
            "env_steps_this_run": args.total_timesteps,
            "agent_env_steps": agent.env_steps,
            "waypoints_total": waypoints_total,
            "wall_seconds": wall_seconds,
            "gradient_updates": agent.gradient_updates,
            "final_epsilon": agent.epsilon,
            "device": str(agent.device),
            "reward_mode": config["reward_mode"],
        }
    )
    summary["mean_episode_steps"] = summary["mean_steps"]
    (args.run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "Resumen DQN propio: "
        f"episodios={summary['episodes']} éxitos={summary['successes']} "
        f"({summary['success_rate']:.1%}) "
        f"mejor_progreso={summary['best_progress']:.0%} "
        f"checkpoints={summary['best_waypoints']}/{waypoints_total}"
    )
    print(f"Modelo guardado en: {model_path}")
    print(f"Métricas y checkpoints: {args.run_dir}")
    return model_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    train(args)


if __name__ == "__main__":
    main()
