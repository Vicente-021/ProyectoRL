"""Summarize per-episode logs from one or more runs into a common table."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from .episode_logging import read_episodes, summarize_records, wilson_interval


STAGE_NAMES = {"final_approach", "detour_from_checkpoint3", "full_route"}
OUTPUT_COLUMNS = [
    "algorithm",
    "stage",
    "world_seed",
    "training_seed",
    "episodes",
    "successes",
    "success_rate",
    "success_ci95_low",
    "success_ci95_high",
    "mean_return",
    "mean_terminal_reward",
    "mean_shaping_reward",
    "mean_steps",
    "best_progress",
    "mean_progress",
    "best_waypoints",
    "mean_waypoints",
    "deaths",
    "timeouts",
    "total_wall_seconds",
    "source",
    "run",
    "path",
]

AGGREGATE_COLUMNS = [
    "algorithm",
    "stage",
    "world_seed",
    "source",
    "n_runs",
    "training_seeds",
    "episodes_total",
    "successes_total",
    "success_rate_pooled",
    "success_rate_mean",
    "success_rate_std",
    "success_ci95_low",
    "success_ci95_high",
    "mean_return_mean",
    "mean_return_std",
    "mean_terminal_reward_mean",
    "mean_terminal_reward_std",
    "mean_shaping_reward_mean",
    "mean_shaping_reward_std",
    "mean_steps_mean",
    "mean_steps_std",
    "best_progress_mean",
    "best_progress_std",
    "best_progress_max",
    "mean_progress_mean",
    "mean_progress_std",
    "mean_waypoints_mean",
    "mean_waypoints_std",
    "best_waypoints_max",
    "deaths_total",
    "timeouts_total",
    "total_wall_seconds",
]


def _parse_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y")
    try:
        return bool(float(value))
    except (TypeError, ValueError):
        return False


def load_monitor_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read the CSV written by SB3's Monitor, skipping its comment line."""
    path = Path(path)
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    ]
    records: list[dict[str, Any]] = []
    for index, row in enumerate(csv.DictReader(lines), start=1):
        try:
            steps = int(float(row.get("l", 0) or 0))
        except (TypeError, ValueError):
            steps = 0
        try:
            episode_return = float(row.get("r", 0) or 0)
        except (TypeError, ValueError):
            episode_return = 0.0
        try:
            wall_seconds = float(row.get("t", 0) or 0)
        except (TypeError, ValueError):
            wall_seconds = 0.0
        records.append(
            {
                "schema_version": 1,
                "algorithm": None,
                "world_seed": None,
                "training_seed": None,
                "episode": index,
                "global_step": None,
                "spawn_index": None,
                "steps": steps,
                "return": episode_return,
                "terminal_reward": None,
                "shaping_reward": None,
                "success": _parse_bool(row.get("is_success", False)),
                "failure_reason": None,
                "progress": None,
                "waypoints_reached": None,
                "waypoints_total": None,
                "epsilon": None,
                "wall_seconds": wall_seconds,
            }
        )
    return records


def infer_algorithm(path: str | Path) -> str | None:
    text = str(path).lower().replace("\\", "/")
    if "dqn_own" in text or "dqn-own" in text:
        return "DQN-own"
    if "dqn_sb3" in text or "dqn-sb3" in text:
        return "DQN-SB3"
    if "/dqn/" in text or "dqn_" in text or "dqn-" in text:
        return "DQN-SB3"
    if "/ppo/" in text or "ppo_" in text or "ppo-" in text:
        return "PPO-SB3"
    return None


def infer_stage(path: str | Path) -> str | None:
    parent = Path(path).parent.name
    return parent if parent in STAGE_NAMES else None


def _iter_matching(paths: Iterable[str | Path], filename: str) -> list[Path]:
    files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_file():
            if path.name == filename:
                files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob(filename)))
    return sorted(set(files))


def _is_monitor_file(path: Path) -> bool:
    name = path.name.lower()
    return name in ("monitor", "monitor.csv") or name.endswith(".monitor.csv")


def _iter_monitor_files(paths: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_file():
            if _is_monitor_file(path):
                files.append(path)
        elif path.is_dir():
            files.extend(
                candidate
                for candidate in sorted(path.rglob("*"))
                if candidate.is_file() and _is_monitor_file(candidate)
            )
    return sorted(set(files))


def _flatten(row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    interval = row.pop("success_ci95", [0.0, 0.0])
    row["success_ci95_low"] = interval[0]
    row["success_ci95_high"] = interval[1]
    return row


def _numeric(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        value = float(value)
        if math.isfinite(value):
            return value
    return None


def _mean_std(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    present = [value for value in values if value is not None]
    if not present:
        return None, None
    mean = sum(present) / len(present)
    if len(present) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in present) / (
        len(present) - 1
    )
    return mean, math.sqrt(variance)


def _unique_sorted(values: Iterable[Any]) -> list[Any]:
    unique = []
    for value in values:
        if value is not None and value not in unique:
            unique.append(value)
    try:
        return sorted(unique)
    except TypeError:
        return sorted(unique, key=str)


def aggregate_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-run summaries across training seeds.

    Groups by algorithm, stage, world seed and source. Standard deviations are
    sample standard deviations; with a single run they are reported as 0.0 and
    ``n_runs`` makes the limitation explicit.
    """
    groups: dict[tuple[Any, Any, Any, Any], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row.get("algorithm"),
            row.get("stage"),
            row.get("world_seed"),
            row.get("source"),
        )
        groups.setdefault(key, []).append(row)

    aggregated: list[dict[str, Any]] = []
    for key in sorted(
        groups, key=lambda item: tuple("" if value is None else str(value) for value in item)
    ):
        algorithm, stage, world_seed, source = key
        group = groups[key]
        episodes_total = sum(
            int(_numeric(row, "episodes") or 0) for row in group
        )
        successes_total = sum(
            int(_numeric(row, "successes") or 0) for row in group
        )
        success_ci = wilson_interval(successes_total, episodes_total)
        success_rate_mean, success_rate_std = _mean_std(
            [_numeric(row, "success_rate") for row in group]
        )
        mean_return_mean, mean_return_std = _mean_std(
            [_numeric(row, "mean_return") for row in group]
        )
        terminal_mean, terminal_std = _mean_std(
            [_numeric(row, "mean_terminal_reward") for row in group]
        )
        shaping_mean, shaping_std = _mean_std(
            [_numeric(row, "mean_shaping_reward") for row in group]
        )
        steps_mean, steps_std = _mean_std(
            [_numeric(row, "mean_steps") for row in group]
        )
        best_progress_values = [
            value
            for value in (_numeric(row, "best_progress") for row in group)
            if value is not None
        ]
        best_progress_mean, best_progress_std = _mean_std(best_progress_values)
        mean_progress_mean, mean_progress_std = _mean_std(
            [_numeric(row, "mean_progress") for row in group]
        )
        waypoints_mean, waypoints_std = _mean_std(
            [_numeric(row, "mean_waypoints") for row in group]
        )
        best_waypoints_values = [
            int(value)
            for value in (_numeric(row, "best_waypoints") for row in group)
            if value is not None
        ]

        aggregated.append(
            {
                "algorithm": algorithm,
                "stage": stage,
                "world_seed": world_seed,
                "source": source,
                "n_runs": len(group),
                "training_seeds": _unique_sorted(
                    row.get("training_seed") for row in group
                ),
                "episodes_total": episodes_total,
                "successes_total": successes_total,
                "success_rate_pooled": (
                    successes_total / episodes_total if episodes_total else 0.0
                ),
                "success_rate_mean": success_rate_mean,
                "success_rate_std": success_rate_std,
                "success_ci95_low": success_ci[0],
                "success_ci95_high": success_ci[1],
                "mean_return_mean": mean_return_mean,
                "mean_return_std": mean_return_std,
                "mean_terminal_reward_mean": terminal_mean,
                "mean_terminal_reward_std": terminal_std,
                "mean_shaping_reward_mean": shaping_mean,
                "mean_shaping_reward_std": shaping_std,
                "mean_steps_mean": steps_mean,
                "mean_steps_std": steps_std,
                "best_progress_mean": best_progress_mean,
                "best_progress_std": best_progress_std,
                "best_progress_max": (
                    max(best_progress_values) if best_progress_values else None
                ),
                "mean_progress_mean": mean_progress_mean,
                "mean_progress_std": mean_progress_std,
                "mean_waypoints_mean": waypoints_mean,
                "mean_waypoints_std": waypoints_std,
                "best_waypoints_max": (
                    max(best_waypoints_values) if best_waypoints_values else None
                ),
                "deaths_total": int(
                    sum(_numeric(row, "deaths") or 0 for row in group)
                ),
                "timeouts_total": int(
                    sum(_numeric(row, "timeouts") or 0 for row in group)
                ),
                "total_wall_seconds": sum(
                    _numeric(row, "total_wall_seconds") or 0.0
                    for row in group
                ),
            }
        )
    return aggregated


def collect_run_summaries(
    paths: Sequence[str | Path],
    *,
    include_monitor: bool = True,
) -> list[dict[str, Any]]:
    """Collect summaries from ``episodes.jsonl`` and, optionally, ``monitor.csv``."""
    episode_files = _iter_matching(paths, "episodes.jsonl")
    episode_directories = {path.parent for path in episode_files}
    rows: list[dict[str, Any]] = []

    for path in episode_files:
        summary = summarize_records(read_episodes(path))
        summary.update(
            {
                "source": "episodes.jsonl",
                "run": str(path.parent),
                "path": str(path),
                "stage": infer_stage(path),
            }
        )
        if summary["algorithm"] is None:
            summary["algorithm"] = infer_algorithm(path)
        rows.append(_flatten(summary))

    if include_monitor:
        for path in _iter_monitor_files(paths):
            if path.parent in episode_directories:
                continue
            summary = summarize_records(load_monitor_csv(path))
            summary.update(
                {
                    "source": "monitor.csv",
                    "run": str(path.parent),
                    "path": str(path),
                    "stage": infer_stage(path),
                }
            )
            if summary["algorithm"] is None:
                summary["algorithm"] = infer_algorithm(path)
            rows.append(_flatten(summary))

    rows.sort(
        key=lambda row: (
            str(row.get("algorithm") or ""),
            str(row.get("stage") or ""),
            str(row.get("path") or ""),
        )
    )
    return rows


def _row_for_csv(row: dict[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for column in columns:
        value = row.get(column)
        if isinstance(value, (list, tuple)):
            value = ";".join(str(item) for item in value)
        result[column] = "" if value is None else value
    return result


def write_rows(
    rows: Sequence[dict[str, Any]],
    *,
    output: str | Path | None = None,
    fmt: str = "csv",
    columns: Sequence[str] | None = None,
) -> Path | None:
    columns = list(columns or OUTPUT_COLUMNS)
    if output is None:
        stream = sys.stdout
        if fmt == "json":
            json.dump(list(rows), stream, indent=2)
            stream.write("\n")
            return None
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(_row_for_csv(row, columns) for row in rows)
        return None

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        path.write_text(json.dumps(list(rows), indent=2), encoding="utf-8")
    else:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(_row_for_csv(row, columns) for row in rows)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Resume episodes.jsonl (y monitor.csv como respaldo) en una tabla "
            "común para comparar runs."
        )
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[Path("runs")],
        help="Directorios o archivos a recorrer; por defecto runs/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Archivo de salida; si se omite, escribe en stdout.",
    )
    parser.add_argument(
        "--format",
        choices=("csv", "json"),
        default="csv",
        help="Formato de salida.",
    )
    parser.add_argument(
        "--include-monitor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Incluye monitor.csv de SB3 cuando no hay episodes.jsonl.",
    )
    parser.add_argument(
        "--aggregate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Agrupa por algoritmo, etapa, world seed y fuente; calcula "
            "media ± desviación entre training seeds."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = args.paths or [Path("runs")]
    rows = collect_run_summaries(paths, include_monitor=args.include_monitor)
    if not rows:
        raise SystemExit(f"No se encontraron runs en: {', '.join(map(str, paths))}")
    columns = OUTPUT_COLUMNS
    if args.aggregate:
        rows = aggregate_rows(rows)
        columns = AGGREGATE_COLUMNS
    output = write_rows(
        rows, output=args.output, fmt=args.format, columns=columns
    )
    if output is not None:
        print(f"Tabla escrita en: {output}")
    else:
        print(f"Runs resumidos: {len(rows)}", file=sys.stderr)


if __name__ == "__main__":
    main()
