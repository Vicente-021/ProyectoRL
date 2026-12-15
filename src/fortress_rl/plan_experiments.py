"""Generate reproducible commands from the comparison protocol.

The planner never launches Minecraft or starts training. It validates the
protocol and renders the exact commands for the training machine.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .train_curriculum import allocate_stage_steps


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = PROJECT_ROOT / "configs" / "comparison_protocol.json"

ALGORITHM_TO_CURRICULUM = {
    "dqn-own": "dqn-own",
    "dqn-sb3": "dqn",
    "ppo-sb3": "ppo",
}

KNOWN_MODES = {
    "sparse_terminal",
    "potential_distance_shaping",
    "waypoint_potential_shaping",
}


@dataclass(frozen=True)
class PlannedCommand:
    phase: str
    name: str
    command: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "name": self.name,
            "command": list(self.command),
            "notes": list(self.notes),
        }


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    path = Path(path)
    try:
        protocol = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"No se pudo leer el protocolo {path}: {error}") from error
    if not isinstance(protocol, dict):
        raise ValueError("El protocolo debe ser un objeto JSON")
    return protocol


def _check_world(world: object, name: str, errors: list[str]) -> None:
    if not isinstance(world, dict):
        errors.append(f"worlds.{name} debe ser un objeto")
        return
    for key in ("seed", "spawn", "yaw", "goal_min", "goal_max"):
        if key not in world:
            errors.append(f"worlds.{name}.{key} falta")


def validate_protocol(
    protocol: dict[str, Any], project_root: str | Path = PROJECT_ROOT
) -> None:
    """Validate the protocol and the paths it references."""
    project_root = Path(project_root)
    errors: list[str] = []

    environment = protocol.get("environment")
    if not isinstance(environment, dict):
        errors.append("environment debe ser un objeto")
        environment = {}
    for key in ("tick_rate", "action_repeat", "frame_stack", "max_episode_steps"):
        value = environment.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            errors.append(f"environment.{key} debe ser un entero positivo")
    image_size = environment.get("image_size")
    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 1
            for value in image_size
        )
    ):
        errors.append("environment.image_size debe ser [width, height] positivos")

    worlds = protocol.get("worlds")
    if not isinstance(worlds, dict):
        errors.append("worlds debe ser un objeto")
        worlds = {}
    for name in ("train", "validation"):
        _check_world(worlds.get(name), name, errors)
    train_world = worlds.get("train") if isinstance(worlds.get("train"), dict) else {}
    validation_world = (
        worlds.get("validation")
        if isinstance(worlds.get("validation"), dict)
        else {}
    )
    if train_world.get("seed") == validation_world.get("seed"):
        errors.append("worlds.train y worlds.validation no pueden compartir seed")

    methods = protocol.get("methods")
    if not isinstance(methods, dict):
        errors.append("methods debe ser un objeto")
        methods = {}
    for name in ("random", "dqn-own", "dqn-sb3", "ppo-sb3"):
        method = methods.get(name)
        if not isinstance(method, dict) or not isinstance(method.get("runner"), str):
            errors.append(f"methods.{name}.runner falta")

    pilot = protocol.get("pilot")
    if not isinstance(pilot, dict):
        errors.append("pilot debe ser un objeto")
        pilot = {}
    primary = protocol.get("primary_comparison")
    if not isinstance(primary, dict):
        errors.append("primary_comparison debe ser un objeto")
        primary = {}
    for section_name, section in (("pilot", pilot), ("primary_comparison", primary)):
        algorithms = section.get("algorithms")
        if not isinstance(algorithms, list) or not algorithms:
            errors.append(f"{section_name}.algorithms debe ser una lista no vacía")
        else:
            for algorithm in algorithms:
                if algorithm not in ALGORITHM_TO_CURRICULUM:
                    errors.append(
                        f"{section_name}.algorithms contiene {algorithm!r} desconocido"
                    )
        seeds = section.get("training_seeds")
        if not isinstance(seeds, list) or not seeds:
            errors.append(f"{section_name}.training_seeds debe ser una lista no vacía")
        if section.get("world") not in worlds:
            errors.append(f"{section_name}.world debe existir en worlds")
    pilot_total = pilot.get("total_timesteps")
    if not isinstance(pilot_total, int) or isinstance(pilot_total, bool) or pilot_total < 1:
        errors.append("pilot.total_timesteps debe ser un entero positivo")

    total_timesteps = primary.get("total_timesteps")
    if not isinstance(total_timesteps, int) or total_timesteps < 1:
        errors.append("primary_comparison.total_timesteps debe ser positivo")
    weights = primary.get("stage_weights")
    if (
        not isinstance(weights, list)
        or not weights
        or any(not isinstance(weight, int) or weight < 1 for weight in weights)
    ):
        errors.append("primary_comparison.stage_weights debe ser una lista positiva")
    elif isinstance(total_timesteps, int) and total_timesteps > 0:
        try:
            allocate_stage_steps(total_timesteps, weights)
        except ValueError as error:
            errors.append(f"primary_comparison.stage_weights inválidos: {error}")

    curriculum_path = primary.get("curriculum")
    if not isinstance(curriculum_path, str):
        errors.append("primary_comparison.curriculum falta")
    else:
        path = project_root / curriculum_path
        if not path.is_file():
            errors.append(f"No existe el curriculum: {path}")
        else:
            try:
                curriculum = json.loads(path.read_text(encoding="utf-8"))
                if str(curriculum.get("world_seed")) != str(train_world.get("seed")):
                    errors.append(
                        "El curriculum no coincide con worlds.train.seed"
                    )
                stages = curriculum.get("stages")
                if not isinstance(stages, list) or len(stages) != len(weights):
                    errors.append(
                        "El número de etapas del curriculum no coincide con stage_weights"
                    )
            except (OSError, json.JSONDecodeError) as error:
                errors.append(f"Curriculum inválido: {error}")

    ablation = protocol.get("reward_ablation")
    if not isinstance(ablation, dict):
        errors.append("reward_ablation debe ser un objeto")
        ablation = {}
    if ablation.get("algorithm") not in methods:
        errors.append("reward_ablation.algorithm debe existir en methods")
    modes = ablation.get("modes")
    if not isinstance(modes, list) or not modes:
        errors.append("reward_ablation.modes debe ser una lista no vacía")
    else:
        for mode in modes:
            if mode not in KNOWN_MODES:
                errors.append(f"reward_ablation.modes contiene {mode!r} desconocido")
    route_path = ablation.get("route")
    if not isinstance(route_path, str):
        errors.append("reward_ablation.route falta")
    elif not (project_root / route_path).is_file():
        errors.append(f"No existe la ruta: {project_root / route_path}")

    baseline = protocol.get("baseline")
    if not isinstance(baseline, dict):
        errors.append("baseline debe ser un objeto")
        baseline = {}
    if baseline.get("algorithm") != "random":
        errors.append("baseline.algorithm debe ser 'random'")
    if baseline.get("world") not in worlds:
        errors.append("baseline.world debe existir en worlds")
    for key in ("episodes", "max_episode_steps"):
        value = baseline.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            errors.append(f"baseline.{key} debe ser un entero positivo")

    ablation_seeds = ablation.get("training_seeds")
    if not isinstance(ablation_seeds, list) or not ablation_seeds:
        errors.append("reward_ablation.training_seeds debe ser una lista no vacía")
    ablation_total = ablation.get("total_timesteps")
    if (
        not isinstance(ablation_total, int)
        or isinstance(ablation_total, bool)
        or ablation_total < 1
    ):
        errors.append("reward_ablation.total_timesteps debe ser un entero positivo")
    if ablation.get("world") not in worlds:
        errors.append("reward_ablation.world debe existir en worlds")

    evaluation = protocol.get("evaluation")
    if not isinstance(evaluation, dict):
        errors.append("evaluation debe ser un objeto")
        evaluation = {}
    if not isinstance(evaluation.get("episodes_per_stage"), int) or (
        evaluation.get("episodes_per_stage", 0) < 1
    ):
        errors.append("evaluation.episodes_per_stage debe ser positivo")
    if not evaluation.get("deterministic", False):
        errors.append("evaluation.deterministic debe ser true")
    if not evaluation.get("use_base_environment", False):
        errors.append("evaluation.use_base_environment debe ser true")

    generalization = protocol.get("generalization", {})
    if not isinstance(generalization, dict):
        errors.append("generalization debe ser un objeto")
    elif generalization.get("enabled") and not generalization.get("world_seeds"):
        errors.append(
            "generalization está habilitada pero no tiene world_seeds"
        )

    if errors:
        raise ValueError(
            "Protocolo inválido:\n- " + "\n- ".join(errors)
        )


def _numbers(values: Iterable[Any]) -> list[str]:
    return [str(value) for value in values]


def _portable_path(path: Path) -> str:
    """Render generated command paths identically on Windows and POSIX."""
    return path.as_posix()


def _portable_project_path(path: str | Path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _world(protocol: dict[str, Any], name: str) -> dict[str, Any]:
    return protocol["worlds"][name]


def _common_runner_args(
    world: dict[str, Any], environment: dict[str, Any]
) -> list[str]:
    args = [
        "--world-seed",
        str(world["seed"]),
        "--spawn",
        *_numbers(world["spawn"]),
        "--yaw",
        str(world["yaw"]),
        "--goal-min",
        *_numbers(world["goal_min"]),
        "--goal-max",
        *_numbers(world["goal_max"]),
        "--tick-rate",
        str(environment["tick_rate"]),
        "--image-size",
        *_numbers(environment["image_size"]),
        "--action-repeat",
        str(environment["action_repeat"]),
        "--frame-stack",
        str(environment["frame_stack"]),
        "--max-episode-steps",
        str(environment["max_episode_steps"]),
        "--device",
        str(environment.get("device", "cpu")),
    ]
    if not environment.get("preview", False):
        args.append("--no-preview")
    if environment.get("quiet_gradle", False):
        args.append("--quiet-gradle")
    return args


def _runner(protocol: dict[str, Any], algorithm: str) -> str:
    return str(protocol["methods"][algorithm]["runner"])


def _pilot_commands(
    protocol: dict[str, Any],
    *,
    run_root: Path,
) -> list[PlannedCommand]:
    world = _world(protocol, protocol["pilot"]["world"])
    environment = protocol["environment"]
    commands: list[PlannedCommand] = []
    for seed in protocol["pilot"]["training_seeds"]:
        for algorithm in protocol["pilot"]["algorithms"]:
            name = f"pilot/{algorithm}_w{world['seed']}_t{seed}"
            command = [
                "python",
                "-m",
                _runner(protocol, algorithm),
                *_common_runner_args(world, environment),
                "--total-timesteps",
                str(protocol["pilot"]["total_timesteps"]),
                "--seed",
                str(seed),
                "--waypoints-file",
                str(world["route"]),
                "--run-dir",
                _portable_path(run_root / name),
            ]
            commands.append(
                PlannedCommand(
                    phase="pilot",
                    name=name,
                    command=tuple(command),
                    notes=(
                        "Pilot de paridad; no se reporta como resultado final.",
                        "Ruta completa con waypoint potential shaping.",
                    ),
                )
            )
    return commands


def _primary_command(
    protocol: dict[str, Any],
    seed: int,
    *,
    phase: str,
    run_root: Path,
) -> PlannedCommand:
    world = _world(protocol, protocol["primary_comparison"]["world"])
    environment = protocol["environment"]
    algorithms = [
        ALGORITHM_TO_CURRICULUM[algorithm]
        for algorithm in protocol["primary_comparison"]["algorithms"]
    ]
    name = f"{phase}/w{world['seed']}_t{seed}"
    command = [
        "python",
        "-m",
        "fortress_rl.train_curriculum",
        "--curriculum",
        str(protocol["primary_comparison"]["curriculum"]),
        "--algorithms",
        *algorithms,
        "--total-timesteps",
        str(protocol["primary_comparison"]["total_timesteps"]),
        "--tick-rate",
        str(environment["tick_rate"]),
        "--image-size",
        *_numbers(environment["image_size"]),
        "--action-repeat",
        str(environment["action_repeat"]),
        "--frame-stack",
        str(environment["frame_stack"]),
        "--max-episode-steps",
        str(environment["max_episode_steps"]),
        "--seed",
        str(seed),
        "--device",
        str(environment.get("device", "cpu")),
        "--run-dir",
        _portable_path(run_root / name),
        "--no-preview",
    ]
    notes = (
        "Comparación principal; mismas etapas y presupuesto para los tres algoritmos.",
        "Reutilizar PPO/DQN-SB3 existentes solo si su config.json coincide.",
    )
    if phase == "variance":
        notes = (
            "Extensión de varianza; ejecutar solo después de la fase primary.",
            "Misma condición y presupuesto que primary.",
        )
    return PlannedCommand(
        phase=phase,
        name=name,
        command=tuple(command),
        notes=notes,
    )


def _primary_commands(
    protocol: dict[str, Any],
    *,
    phase: str,
    seeds: Sequence[int],
    run_root: Path,
) -> list[PlannedCommand]:
    return [
        _primary_command(protocol, seed, phase=phase, run_root=run_root)
        for seed in seeds
    ]


def _ablation_commands(
    protocol: dict[str, Any],
    *,
    run_root: Path,
) -> list[PlannedCommand]:
    ablation = protocol["reward_ablation"]
    world = _world(protocol, ablation["world"])
    environment = protocol["environment"]
    runner = _runner(protocol, ablation["algorithm"])
    commands: list[PlannedCommand] = []
    for seed in ablation["training_seeds"]:
        for mode in ablation["modes"]:
            name = f"ablation/{mode}_w{world['seed']}_t{seed}"
            command = [
                "python",
                "-m",
                runner,
                *_common_runner_args(world, environment),
                "--total-timesteps",
                str(ablation["total_timesteps"]),
                "--seed",
                str(seed),
                "--run-dir",
                _portable_path(run_root / name),
            ]
            if mode == "potential_distance_shaping":
                command.append("--reward-shaping")
            elif mode == "waypoint_potential_shaping":
                command.extend(["--waypoints-file", str(ablation["route"])])
            elif mode != "sparse_terminal":
                raise ValueError(f"Modo de ablación desconocido: {mode}")
            commands.append(
                PlannedCommand(
                    phase="ablation",
                    name=name,
                    command=tuple(command),
                    notes=(
                        f"Condición de recompensa: {mode}.",
                        "Mismo mundo, observación, acciones y presupuesto.",
                    ),
                )
            )
    return commands


def _baseline_command(
    protocol: dict[str, Any],
    *,
    results_root: Path,
) -> PlannedCommand:
    baseline = protocol["baseline"]
    world = _world(protocol, baseline["world"])
    environment = protocol["environment"]
    image_size = baseline.get("image_size", environment["image_size"][0])
    command = [
        "python",
        "-m",
        "fortress_rl.baseline",
        "--world-seed",
        str(world["seed"]),
        "--spawn",
        *_numbers(world["spawn"]),
        "--yaw",
        str(world["yaw"]),
        "--goal-min",
        *_numbers(world["goal_min"]),
        "--goal-max",
        *_numbers(world["goal_max"]),
        "--episodes",
        str(baseline["episodes"]),
        "--max-episode-steps",
        str(baseline["max_episode_steps"]),
        "--tick-rate",
        str(baseline.get("tick_rate", environment["tick_rate"])),
        "--image-size",
        str(image_size),
        "--action-repeat",
        str(baseline.get("action_repeat", environment["action_repeat"])),
        "--frame-stack",
        str(baseline.get("frame_stack", environment["frame_stack"])),
        "--seed",
        "0",
        "--output",
        _portable_path(results_root / f"random_w{world['seed']}.json"),
    ]
    return PlannedCommand(
        phase="baseline",
        name=f"baseline/random_w{world['seed']}",
        command=tuple(command),
        notes=(
            "Política uniforme; no usa RGB ni shaping.",
            "Mismo horizonte de 500 decisiones que la evaluación.",
        ),
    )


def _evaluation_commands(
    protocol: dict[str, Any],
    *,
    protocol_path: str | Path,
    run_root: Path,
    results_root: Path,
) -> list[PlannedCommand]:
    primary = protocol["primary_comparison"]
    world = _world(protocol, primary["world"])
    evaluation = protocol["evaluation"]
    commands: list[PlannedCommand] = []
    for seed in primary["training_seeds"]:
        name = f"evaluation/w{world['seed']}_t{seed}"
        command = [
            "python",
            "-m",
            "fortress_rl.evaluate_curriculum",
            "--protocol",
            _portable_project_path(protocol_path),
            "--runs-root",
            _portable_path(run_root / f"primary/w{world['seed']}_t{seed}"),
            "--frozen-dir",
            _portable_path(
                Path("artifacts/frozen")
                / f"primary_stage_w{world['seed']}_t{seed}"
            ),
            "--output",
            _portable_path(
                results_root
                / f"primary_stage_evaluation_w{world['seed']}_t{seed}.json"
            ),
            "--episodes-per-stage",
            str(evaluation["episodes_per_stage"]),
            "--seed-base",
            str(evaluation["eval_seed_base"]),
            "--model-source",
            "stage",
        ]
        commands.append(
            PlannedCommand(
                phase="evaluation",
                name=name,
                command=tuple(command),
                notes=(
                    "Política determinista en entorno base sin shaping.",
                    "Congela el modelo de cada etapa y lo evalúa en su propio spawn.",
                ),
            )
        )
    return commands


def build_plan(
    protocol: dict[str, Any],
    *,
    project_root: str | Path = PROJECT_ROOT,
    protocol_path: str | Path = Path("configs/comparison_protocol.json"),
    run_root: str | Path = Path("runs"),
    results_root: str | Path = Path("results"),
    phases: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a deterministic plan (commands only; nothing is executed)."""
    validate_protocol(protocol, project_root)
    run_root = Path(run_root)
    results_root = Path(results_root)
    requested = set(
        phases
        or ("pilot", "primary", "evaluation", "variance", "ablation", "baseline")
    )

    planned: dict[str, list[PlannedCommand]] = {}
    if "pilot" in requested:
        planned["pilot"] = _pilot_commands(protocol, run_root=run_root)
    if "primary" in requested:
        planned["primary"] = _primary_commands(
            protocol,
            phase="primary",
            seeds=protocol["primary_comparison"]["training_seeds"],
            run_root=run_root,
        )
    if "evaluation" in requested:
        planned["evaluation"] = _evaluation_commands(
            protocol,
            protocol_path=protocol_path,
            run_root=run_root,
            results_root=results_root,
        )
    if "variance" in requested:
        variance_seeds = protocol["primary_comparison"].get(
            "variance_training_seeds", []
        )
        planned["variance"] = _primary_commands(
            protocol,
            phase="variance",
            seeds=variance_seeds,
            run_root=run_root,
        )
    if "ablation" in requested:
        planned["ablation"] = _ablation_commands(protocol, run_root=run_root)
    if "baseline" in requested:
        planned["baseline"] = [_baseline_command(protocol, results_root=results_root)]

    skipped = []
    generalization = protocol.get("generalization", {})
    if not generalization.get("enabled", False):
        skipped.append(
            {
                "phase": "generalization",
                "reason": generalization.get(
                    "reason", "Generalización deshabilitada en el protocolo."
                ),
            }
        )

    return {
        "protocol_version": protocol.get("version"),
        "protocol_status": protocol.get("status"),
        "notes": [
            "Ejecutar desde la raíz del proyecto con el entorno craftground-mc121 activo.",
            "El planner solo genera comandos; no lanza Minecraft ni entrenamiento.",
            "No evaluar en la seed de test hasta congelar los modelos.",
        ],
        "phases": {
            phase: [command.as_dict() for command in commands]
            for phase, commands in planned.items()
        },
        "skipped": skipped,
    }


def render_shell(plan: dict[str, Any]) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"# Protocolo {plan.get('protocol_version')} ({plan.get('protocol_status')})",
    ]
    lines.extend(f"# {note}" for note in plan.get("notes", []))
    for phase, commands in plan["phases"].items():
        if not commands:
            continue
        lines.extend(["", f"# === {phase} ==="])
        for command in commands:
            lines.append(f"# {command['name']}")
            lines.extend(f"# {note}" for note in command.get("notes", []))
            lines.append(shlex.join(command["command"]))
    if plan.get("skipped"):
        lines.append("")
        for skipped in plan["skipped"]:
            lines.append(f"# SKIP {skipped['phase']}: {skipped['reason']}")
    return "\n".join(lines).rstrip() + "\n"


def render_json(plan: dict[str, Any]) -> str:
    return json.dumps(plan, indent=2) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Valida el protocolo de comparación y genera los comandos de las "
            "fases sin ejecutar nada."
        )
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument(
        "--format",
        choices=("shell", "json"),
        default="shell",
        help="Formato de salida.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--phase",
        choices=(
            "all",
            "pilot",
            "primary",
            "evaluation",
            "variance",
            "ablation",
            "baseline",
        ),
        default="all",
    )
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="Solo valida el protocolo y sale.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        protocol = load_protocol(args.protocol)
        validate_protocol(protocol, PROJECT_ROOT)
        if args.check:
            print(f"Protocolo válido: {args.protocol}")
            return
        phases = None if args.phase == "all" else [args.phase]
        plan = build_plan(
            protocol,
            project_root=PROJECT_ROOT,
            protocol_path=args.protocol,
            run_root=args.run_root,
            results_root=args.results_root,
            phases=phases,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error

    output = render_json(plan) if args.format == "json" else render_shell(plan)
    if args.output is None:
        sys.stdout.write(output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8", newline="\n")
        print(f"Plan escrito en: {args.output}")


if __name__ == "__main__":
    main()
