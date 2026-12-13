"""Sequential curriculum training for the SB3 agents in real Minecraft."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CURRICULUM = PROJECT_ROOT / "configs" / "seed54321_curriculum.json"
MODEL_NAMES = {
    "ppo": ("fortress_rl.train_ppo", "ppo_nether_fortress_final.zip"),
    "dqn": ("fortress_rl.train_dqn_sb3", "dqn_sb3_nether_fortress_final.zip"),
    "dqn-own": ("fortress_rl.train_dqn", "dqn_nether_fortress_final.pt"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Entrena PPO-SB3, DQN-SB3 y el DQN propio secuencialmente con curriculum."
        )
    )
    parser.add_argument("--curriculum", type=Path, default=DEFAULT_CURRICULUM)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=tuple(MODEL_NAMES),
        default=("ppo", "dqn"),
        help="Algoritmos a ejecutar, en orden y sin paralelismo.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=200_000,
        help="Presupuesto adicional por algoritmo, repartido entre las etapas.",
    )
    parser.add_argument("--tick-rate", type=int, default=40)
    parser.add_argument("--port", type=int, default=8023)
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=(640, 360),
        metavar=("WIDTH", "HEIGHT"),
    )
    parser.add_argument("--action-repeat", type=int, default=4)
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--preview",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Muestra la vista del POV (usa --no-preview para desactivarla).",
    )
    return parser


def allocate_stage_steps(total_timesteps: int, weights: Sequence[int]) -> tuple[int, ...]:
    if total_timesteps < 1:
        raise ValueError("total_timesteps must be positive")
    if not weights or any(
        not isinstance(weight, int) or isinstance(weight, bool) or weight <= 0
        for weight in weights
    ):
        raise ValueError("stage weights must be positive integers")
    if total_timesteps < len(weights):
        raise ValueError("total_timesteps must allocate at least one step per stage")

    weight_sum = sum(weights)
    allocated = [
        total_timesteps * weight // weight_sum
        for weight in weights[:-1]
    ]
    allocated.append(total_timesteps - sum(allocated))
    return tuple(allocated)


def _validate_curriculum(data: object) -> dict:
    if not isinstance(data, dict):
        raise ValueError("curriculum root must be a JSON object")
    stages = data.get("stages")
    weights = data.get("stage_weights")
    if not isinstance(stages, list) or not stages:
        raise ValueError("curriculum must have at least one stage")
    if not isinstance(weights, list) or len(weights) != len(stages):
        raise ValueError("stage_weights must match the stage count")
    if any(
        not isinstance(weight, int) or isinstance(weight, bool) or weight <= 0
        for weight in weights
    ):
        raise ValueError("stage weights must be positive integers")
    if any(not isinstance(stage, dict) for stage in stages):
        raise ValueError("each curriculum stage must be an object")

    for stage in stages:
        if not isinstance(stage.get("name"), str) or not stage["name"]:
            raise ValueError("each stage needs a non-empty name")
        if len(stage.get("spawn", ())) != 3:
            raise ValueError("each stage spawn must contain three coordinates")
        waypoints = stage.get("waypoints")
        radii = stage.get("waypoint_radii")
        if not isinstance(waypoints, list) or not waypoints:
            raise ValueError("each stage needs at least one waypoint")
        if not isinstance(radii, list) or len(radii) != len(waypoints):
            raise ValueError("stage waypoint_radii must match its waypoints")
        numbers = [*stage["spawn"], stage.get("yaw", 0.0)]
        for point in waypoints:
            if not isinstance(point, list) or len(point) != 3:
                raise ValueError("waypoints must be [x, y, z] lists")
            numbers.extend(point)
        if any(not math.isfinite(float(value)) for value in numbers):
            raise ValueError("curriculum coordinates must be finite")
        if any(not math.isfinite(float(radius)) or radius <= 0 for radius in radii):
            raise ValueError("waypoint radii must be finite and positive")
    return data


def _build_stage_command(
    algorithm: str,
    args: argparse.Namespace,
    curriculum: dict,
    stage: dict,
    stage_steps: int,
    route_path: Path,
    stage_dir: Path,
    resume_from: Path | None,
) -> list[str]:
    module, _ = MODEL_NAMES[algorithm]
    command = [
        sys.executable,
        "-m",
        module,
        "--world-seed",
        str(curriculum["world_seed"]),
        "--spawn",
        *(str(value) for value in stage["spawn"]),
        "--yaw",
        str(stage.get("yaw", 0.0)),
        "--goal-min",
        *(str(value) for value in curriculum["goal_min"]),
        "--goal-max",
        *(str(value) for value in curriculum["goal_max"]),
        "--port",
        str(args.port),
        "--tick-rate",
        str(args.tick_rate),
        "--image-size",
        *(str(value) for value in args.image_size),
        "--total-timesteps",
        str(stage_steps),
        "--waypoints-file",
        str(route_path),
        "--waypoint-radius",
        "1.5",
        "--action-repeat",
        str(args.action_repeat),
        "--frame-stack",
        str(args.frame_stack),
        "--max-episode-steps",
        str(args.max_episode_steps),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--checkpoint-freq",
        str(args.checkpoint_freq),
        "--run-dir",
        str(stage_dir),
        "--quiet-gradle",
        "--no-preview",
    ]
    if args.preview:
        command[-1] = "--preview"
    if resume_from is not None:
        command.extend(
            ["--resume-from", str(resume_from), "--reset-num-timesteps"]
        )
    return command


def run_curriculum(args: argparse.Namespace) -> Path:
    try:
        curriculum = _validate_curriculum(
            json.loads(args.curriculum.read_text(encoding="utf-8"))
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise SystemExit(f"Curriculum inválido: {error}") from error
    try:
        if args.total_timesteps < 1 or args.checkpoint_freq < 1:
            raise ValueError("timestep and checkpoint budgets must be positive")
        if any(dimension < 64 for dimension in args.image_size):
            raise ValueError("image dimensions must be at least 64")
        if args.action_repeat < 1 or args.frame_stack < 1:
            raise ValueError("action_repeat and frame_stack must be positive")
        if args.max_episode_steps < 1 or not 1 <= args.port <= 65_535:
            raise ValueError("episode steps or port are invalid")
    except ValueError as error:
        raise SystemExit(str(error)) from error

    if args.run_dir is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.run_dir = Path("runs") / f"curriculum_seed54321_{run_id}"
    elif args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise SystemExit(f"El directorio de salida ya existe y no está vacío: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    budgets = allocate_stage_steps(args.total_timesteps, curriculum["stage_weights"])
    print(
        f"Curriculum: {args.total_timesteps} pasos por algoritmo; "
        f"etapas={budgets}; algoritmos={','.join(args.algorithms)}",
        flush=True,
    )
    for algorithm in args.algorithms:
        resume_from = None
        print(f"=== Inicio {algorithm.upper()} ===", flush=True)
        for stage, stage_steps in zip(curriculum["stages"], budgets):
            stage_dir = args.run_dir / algorithm / stage["name"]
            stage_dir.mkdir(parents=True, exist_ok=True)
            route_path = stage_dir / "waypoints.json"
            route_data = {
                "waypoints": stage["waypoints"],
                "waypoint_radii": stage["waypoint_radii"],
                "radius": 1.5,
            }
            route_path.write_text(json.dumps(route_data, indent=2), encoding="utf-8")
            command = _build_stage_command(
                algorithm,
                args,
                curriculum,
                stage,
                stage_steps,
                route_path.resolve(),
                stage_dir.resolve(),
                resume_from.resolve() if resume_from is not None else None,
            )
            print(
                f"--- {algorithm.upper()} / {stage['name']}: "
                f"{stage_steps} pasos ---",
                flush=True,
            )
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
            _, model_filename = MODEL_NAMES[algorithm]
            resume_from = stage_dir / model_filename
            if not resume_from.is_file():
                raise RuntimeError(f"No se generó el modelo esperado: {resume_from}")

        print(f"=== Fin {algorithm.upper()}: {resume_from} ===", flush=True)

    print(f"Curriculum completado: {args.run_dir}", flush=True)
    return args.run_dir


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_curriculum(args)


if __name__ == "__main__":
    main()
