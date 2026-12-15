"""Deterministic, unshaped evaluation of frozen curriculum policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dqn import DQNAgent
from .episode_logging import distance_to_goal, wilson_interval
from .env import GoalBounds, SpawnPoint, make_craftground_env


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = PROJECT_ROOT / "configs" / "comparison_protocol.json"
DEFAULT_RUNS_ROOT = PROJECT_ROOT / "runs" / "primary" / "w54321_t0"
DEFAULT_FROZEN_DIR = PROJECT_ROOT / "artifacts" / "frozen" / "primary_stage_w54321_t0"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "primary_stage_evaluation_w54321_t0.json"
MODEL_FILES = {
    "dqn-own": ("dqn_nether_fortress_final.pt", "dqn"),
    "dqn-sb3": ("dqn_sb3_nether_fortress_final.zip", "dqn"),
    "ppo-sb3": ("ppo_nether_fortress_final.zip", "ppo"),
}
RUN_DIRECTORY_NAMES = {
    "dqn-own": "dqn-own",
    "dqn-sb3": "dqn",
    "ppo-sb3": "ppo",
}


def _point_distance(
    left: Sequence[float], right: Sequence[float]
) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def advance_waypoint_count(
    position: Sequence[float],
    waypoints: Sequence[Sequence[float]],
    radii: Sequence[float],
    reached: int,
) -> int:
    """Advance ordered route metrics without wrapping or shaping the environment."""
    while reached < len(waypoints):
        if _point_distance(position, waypoints[reached]) > radii[reached]:
            break
        reached += 1
    return reached


def summarize_episodes(
    episodes: Sequence[dict[str, Any]],
    *,
    decisions: int,
    wall_seconds: float,
) -> dict[str, Any]:
    total = len(episodes)
    successes = sum(bool(episode["success"]) for episode in episodes)
    deaths = sum(episode.get("failure_reason") == "death" for episode in episodes)
    falls = sum(episode.get("failure_reason") == "fall" for episode in episodes)
    timeouts = sum(bool(episode["timeout"]) for episode in episodes)
    successful_steps = [
        int(episode["steps"]) for episode in episodes if episode["success"]
    ]
    progress = [float(episode["best_progress"]) for episode in episodes]
    waypoint_counts = [
        int(episode["waypoints_reached"]) for episode in episodes
    ]
    low, high = wilson_interval(successes, total)
    return {
        "episodes": total,
        "successes": successes,
        "success_rate": successes / total if total else 0.0,
        "success_ci95": [low, high],
        "mean_steps_success": (
            sum(successful_steps) / len(successful_steps)
            if successful_steps
            else None
        ),
        "mean_steps_all": (
            sum(int(episode["steps"]) for episode in episodes) / total
            if total
            else 0.0
        ),
        "best_progress": max(progress, default=0.0),
        "mean_progress": sum(progress) / total if total else 0.0,
        "mean_waypoints_reached": (
            sum(waypoint_counts) / total if total else 0.0
        ),
        "max_waypoints_reached": max(waypoint_counts, default=0),
        "deaths": deaths,
        "death_rate": deaths / total if total else 0.0,
        "falls": falls,
        "timeouts": timeouts,
        "timeout_rate": timeouts / total if total else 0.0,
        "decisions": decisions,
        "wall_seconds": wall_seconds,
        "decisions_per_second": (
            decisions / wall_seconds if wall_seconds > 0 else 0.0
        ),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _installed_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def resolve_model_paths(
    runs_root: Path,
    algorithms: Sequence[str],
    stages: Sequence[dict[str, Any]],
    *,
    model_source: str = "stage",
) -> dict[tuple[str, str], Path]:
    """Return the model file to evaluate for each algorithm and stage.

    ``stage`` evaluates each stage's own final model on its own spawn.
    ``full_route`` keeps the previous transfer analysis: the full-route model
    is evaluated from every stage spawn.
    """
    if model_source not in ("stage", "full_route"):
        raise ValueError(
            f"model_source desconocido: {model_source!r}; usa 'stage' o 'full_route'"
        )
    paths: dict[tuple[str, str], Path] = {}
    for algorithm in algorithms:
        model_name, _ = MODEL_FILES[algorithm]
        for stage in stages:
            directory = (
                stage["name"] if model_source == "stage" else "full_route"
            )
            paths[(algorithm, stage["name"])] = (
                runs_root
                / RUN_DIRECTORY_NAMES[algorithm]
                / directory
                / model_name
            )
    return paths


def freeze_models(
    runs_root: Path,
    frozen_dir: Path,
    algorithms: Sequence[str],
    *,
    training_commit: str,
    model_source: str = "stage",
    stages: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Copy models/configs once and record hashes before evaluation.

    With ``model_source='stage'`` each algorithm/stage model is frozen under
    ``<frozen_dir>/<algorithm>/<stage>/``. With ``model_source='full_route'``
    the previous transfer layout ``<frozen_dir>/<algorithm>/<model>`` is kept.
    """
    if frozen_dir.exists():
        raise FileExistsError(
            f"El directorio congelado ya existe; no se sobrescribirá: {frozen_dir}"
        )
    if model_source not in ("stage", "full_route"):
        raise ValueError(
            f"model_source desconocido: {model_source!r}; usa 'stage' o 'full_route'"
        )
    stages = list(stages or [])
    if model_source == "stage" and not stages:
        raise ValueError("model_source='stage' requiere la lista de etapas")

    entries: list[tuple[Path, Path]] = []
    for algorithm in algorithms:
        if model_source == "stage":
            for stage in stages:
                stage_name = stage["name"]
                entries.append(
                    (
                        runs_root
                        / RUN_DIRECTORY_NAMES[algorithm]
                        / stage_name,
                        frozen_dir / algorithm / stage_name,
                    )
                )
        else:
            entries.append(
                (
                    runs_root
                    / RUN_DIRECTORY_NAMES[algorithm]
                    / "full_route",
                    frozen_dir / algorithm,
                )
            )

    sources: dict[str, Path] = {}
    for source_dir, destination_dir in entries:
        algorithm = destination_dir.relative_to(frozen_dir).parts[0]
        model_name, _ = MODEL_FILES[algorithm]
        for filename in (model_name, "config.json", "waypoints.json"):
            source = source_dir / filename
            if not source.is_file():
                raise FileNotFoundError(f"Falta artefacto requerido: {source}")
            key = (
                destination_dir.relative_to(frozen_dir) / filename
            ).as_posix()
            sources[key] = source

    for filename in ("comparison_protocol.json", "seed54321_curriculum.json"):
        source = PROJECT_ROOT / "configs" / filename
        if not source.is_file():
            raise FileNotFoundError(f"Falta artefacto de protocolo: {source}")
        sources[filename] = source
    training_commit_path = runs_root / "training_commit.txt"
    if not training_commit_path.is_file():
        raise FileNotFoundError(
            f"Falta registrar el commit de entrenamiento: {training_commit_path}"
        )
    sources["training_commit.txt"] = training_commit_path

    frozen_dir.mkdir(parents=True)
    artifacts: dict[str, dict[str, str]] = {}
    for key, source in sources.items():
        destination = frozen_dir / key
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        artifacts[key] = {
            "sha256": _sha256(destination),
            "bytes": destination.stat().st_size,
        }

    try:
        evaluation_code_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        evaluation_code_commit = "unknown"

    manifest = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_commit": training_commit,
        "evaluation_code_commit": evaluation_code_commit,
        "world_seed": "54321",
        "training_seed": 0,
        "algorithms": list(algorithms),
        "model_source": model_source,
        "stages": (
            [stage["name"] for stage in stages]
            if model_source == "stage"
            else ["full_route"]
        ),
        "runtime_versions": {
            "python": platform.python_version(),
            "gymnasium": _installed_version("gymnasium"),
            "numpy": _installed_version("numpy"),
            "torch": _installed_version("torch"),
            "stable_baselines3": _installed_version("stable-baselines3"),
            "craftground": _installed_version("craftground"),
            "craftground_runtime_mc121": _installed_version(
                "craftground-runtime-mc121"
            ),
        },
        "artifacts": artifacts,
    }
    (frozen_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _load_model(algorithm: str, model_path: Path, env: Any):
    if algorithm == "dqn-own":
        return DQNAgent.load(model_path, device="cpu")
    if algorithm == "dqn-sb3":
        from stable_baselines3 import DQN

        return DQN.load(str(model_path), env=env, device="cpu")
    if algorithm == "ppo-sb3":
        from stable_baselines3 import PPO

        return PPO.load(str(model_path), env=env, device="cpu")
    raise ValueError(f"Algoritmo de evaluación desconocido: {algorithm}")


def evaluate_stage(
    algorithm: str,
    model_path: Path,
    protocol: dict[str, Any],
    stage: dict[str, Any],
    *,
    stage_index: int,
    episodes_per_stage: int,
    seed_base: int,
) -> dict[str, Any]:
    environment_config = protocol["environment"]
    world = protocol["worlds"]["train"]
    goal = GoalBounds(tuple(world["goal_min"]), tuple(world["goal_max"]))
    started = time.perf_counter()
    env = make_craftground_env(
        world_seed=world["seed"],
        goal_bounds=goal,
        spawn_points=[SpawnPoint(*stage["spawn"], yaw=stage["yaw"])],
        port=8023,
        image_size=tuple(environment_config["image_size"]),
        action_repeat=environment_config["action_repeat"],
        frame_stack=environment_config["frame_stack"],
        max_episode_steps=environment_config["max_episode_steps"],
        verbose_gradle=not environment_config.get("quiet_gradle", True),
        tick_rate=environment_config["tick_rate"],
    )
    model = None
    episode_results: list[dict[str, Any]] = []
    decisions = 0
    try:
        model = _load_model(algorithm, model_path, env)
        waypoints = tuple(tuple(point) for point in stage["waypoints"])
        radii = tuple(float(radius) for radius in stage["waypoint_radii"])
        for episode_index in range(episodes_per_stage):
            episode_seed = (
                seed_base + stage_index * episodes_per_stage + episode_index
            )
            observation, info = env.reset(seed=episode_seed)
            initial_distance = distance_to_goal(
                tuple(info["position"]),
                tuple(world["goal_min"]),
                tuple(world["goal_max"]),
            )
            best_progress = 0.0
            waypoints_reached = 0
            terminated = False
            truncated = False
            failure_reason = None
            final_position = tuple(info["position"])

            for step_index in range(environment_config["max_episode_steps"]):
                if algorithm == "dqn-own":
                    action = model.act(observation, deterministic=True)
                else:
                    action, _ = model.predict(observation, deterministic=True)
                    action = int(np.asarray(action).reshape(-1)[0])

                observation, _, terminated, truncated, info = env.step(action)
                decisions += 1
                final_position = tuple(info["position"])
                failure_reason = info.get("failure_reason")
                if initial_distance > 0:
                    progress = 1.0 - distance_to_goal(
                        final_position,
                        tuple(world["goal_min"]),
                        tuple(world["goal_max"]),
                    ) / initial_distance
                    best_progress = max(
                        best_progress, min(1.0, max(0.0, progress))
                    )
                if info.get("is_success", False):
                    best_progress = 1.0
                waypoints_reached = advance_waypoint_count(
                    final_position,
                    waypoints,
                    radii,
                    waypoints_reached,
                )
                if terminated or truncated:
                    break

            episode_result = {
                "episode": episode_index + 1,
                "eval_seed": episode_seed,
                "steps": step_index + 1,
                "success": bool(info.get("is_success", False)),
                "best_progress": best_progress,
                "waypoints_reached": waypoints_reached,
                "waypoints_total": len(waypoints),
                "failure_reason": failure_reason,
                "timeout": bool(truncated and not info.get("is_success", False)),
                "final_position": list(final_position),
            }
            episode_results.append(episode_result)
            print(
                f"[eval {algorithm}/{stage['name']}] "
                f"episodio={episode_index + 1:02d}/{episodes_per_stage} "
                f"éxito={episode_result['success']} pasos={episode_result['steps']} "
                f"progreso={best_progress:.0%} "
                f"waypoints={waypoints_reached}/{len(waypoints)} "
                f"fallo={failure_reason or ('timeout' if truncated else 'none')}",
                flush=True,
            )
    finally:
        env.close()

    wall_seconds = time.perf_counter() - started
    summary = summarize_episodes(
        episode_results,
        decisions=decisions,
        wall_seconds=wall_seconds,
    )
    summary.update(
        {
            "algorithm": algorithm,
            "stage": stage["name"],
            "model_path": str(model_path),
            "world_seed": str(world["seed"]),
            "deterministic": True,
            "base_environment": True,
            "episodes_detail": episode_results,
        }
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evalúa determinísticamente modelos congelados por etapa."
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--frozen-dir", type=Path, default=DEFAULT_FROZEN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episodes-per-stage", type=int)
    parser.add_argument("--seed-base", type=int)
    parser.add_argument(
        "--model-source",
        choices=("stage", "full_route"),
        default="stage",
        help=(
            "stage: evalúa el modelo de cada etapa en su propio spawn; "
            "full_route: evalúa el modelo full_route en las tres etapas "
            "(análisis de transferencia)."
        ),
    )
    parser.add_argument("--quiet-gradle", action="store_true")
    return parser


def run_evaluation(args: argparse.Namespace) -> Path:
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    evaluation = protocol["evaluation"]
    if not evaluation.get("deterministic") or not evaluation.get(
        "use_base_environment"
    ):
        raise ValueError("El protocolo requiere evaluación determinista sin shaping")
    episodes_per_stage = args.episodes_per_stage or evaluation["episodes_per_stage"]
    seed_base = args.seed_base if args.seed_base is not None else evaluation["eval_seed_base"]
    algorithms = protocol["primary_comparison"]["algorithms"]
    stages = json.loads(
        (PROJECT_ROOT / protocol["primary_comparison"]["curriculum"]).read_text(
            encoding="utf-8"
        )
    )["stages"]

    if args.output.exists():
        raise FileExistsError(
            f"El informe de evaluación ya existe; no se sobrescribirá: {args.output}"
        )
    model_paths = resolve_model_paths(
        args.runs_root,
        algorithms,
        stages,
        model_source=args.model_source,
    )
    for (algorithm, stage_name), model_path in model_paths.items():
        if not model_path.is_file():
            raise FileNotFoundError(
                f"No existe el modelo para {algorithm}/{stage_name}: {model_path}"
            )

    training_commit_path = args.runs_root / "training_commit.txt"
    if not training_commit_path.is_file():
        raise FileNotFoundError(
            "Falta registrar el commit usado para entrenar en "
            f"{training_commit_path}"
        )
    training_commit = training_commit_path.read_text(encoding="utf-8").strip()
    if not training_commit:
        raise ValueError(f"El commit de entrenamiento está vacío: {training_commit_path}")

    frozen_manifest = freeze_models(
        args.runs_root,
        args.frozen_dir,
        algorithms,
        training_commit=training_commit,
        model_source=args.model_source,
        stages=stages,
    )
    result: dict[str, Any] = {
        "protocol_version": protocol["version"],
        "training_commit": frozen_manifest["training_commit"],
        "world_seed": str(protocol["worlds"]["train"]["seed"]),
        "training_seed": protocol["primary_comparison"]["training_seeds"][0],
        "model_source": args.model_source,
        "frozen_manifest": frozen_manifest,
        "evaluation": {
            "deterministic": True,
            "base_environment": True,
            "model_source": args.model_source,
            "episodes_per_stage": episodes_per_stage,
            "eval_seed_base": seed_base,
        },
        "frozen_dir": str(args.frozen_dir),
        "algorithms": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for algorithm in algorithms:
        result["algorithms"][algorithm] = {}
        for stage_index, stage in enumerate(stages):
            summary = evaluate_stage(
                algorithm,
                model_paths[(algorithm, stage["name"])],
                protocol,
                stage,
                stage_index=stage_index,
                episodes_per_stage=episodes_per_stage,
                seed_base=seed_base,
            )
            summary["model_source"] = args.model_source
            result["algorithms"][algorithm][stage["name"]] = summary
            args.output.write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )
    print(f"Evaluación guardada en: {args.output}", flush=True)
    print(f"Modelos congelados en: {args.frozen_dir}", flush=True)
    return args.output


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run_evaluation(args)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Evaluación abortada: {error}") from error


if __name__ == "__main__":
    main()
