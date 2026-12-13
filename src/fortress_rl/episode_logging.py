"""Common per-episode logging for the project's RL runners.

All algorithms write the same JSONL schema so training curves and evaluation
tables can be produced from one place. The module is independent of
Stable-Baselines3; the callback factory imports SB3 lazily.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


EPISODE_SCHEMA_VERSION = 1


def distance_to_goal(
    position: Sequence[float],
    goal_min: Sequence[float],
    goal_max: Sequence[float],
) -> float:
    """Euclidean distance from a position to the closest point of an AABB."""
    deltas = [
        max(low - value, 0.0, value - high)
        for value, low, high in zip(position, goal_min, goal_max)
    ]
    return math.sqrt(sum(delta * delta for delta in deltas))


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y")
    return bool(value)


def summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate episode records into the common summary fields."""
    total = len(records)
    successes = sum(1 for record in records if _as_bool(record.get("success")))
    returns = [
        float(record["return"])
        for record in records
        if record.get("return") is not None
    ]
    terminal_rewards = [
        float(record["terminal_reward"])
        for record in records
        if record.get("terminal_reward") is not None
    ]
    shaping_rewards = [
        float(record["shaping_reward"])
        for record in records
        if record.get("shaping_reward") is not None
    ]
    steps = [
        int(record["steps"])
        for record in records
        if record.get("steps") is not None
    ]
    progress = [
        float(record["progress"])
        for record in records
        if record.get("progress") is not None
    ]
    waypoints = [
        int(record["waypoints_reached"])
        for record in records
        if record.get("waypoints_reached") is not None
    ]
    wall_seconds = [
        float(record["wall_seconds"])
        for record in records
        if record.get("wall_seconds") is not None
    ]
    deaths = sum(
        1
        for record in records
        if str(record.get("failure_reason") or "").lower() in ("death", "fall")
    )
    timeouts = sum(
        1
        for record in records
        if not _as_bool(record.get("success")) and not record.get("failure_reason")
    )
    ci_low, ci_high = wilson_interval(successes, total)

    def first(key: str) -> Any:
        for record in records:
            if record.get(key) is not None:
                return record[key]
        return None

    return {
        "episodes": total,
        "successes": successes,
        "success_rate": successes / total if total else 0.0,
        "success_ci95": [ci_low, ci_high],
        "mean_return": _mean(returns),
        "mean_terminal_reward": _mean(terminal_rewards),
        "mean_shaping_reward": _mean(shaping_rewards),
        "mean_steps": _mean(steps),
        "best_progress": max(progress, default=0.0),
        "mean_progress": _mean(progress),
        "best_waypoints": max(waypoints, default=0),
        "mean_waypoints": _mean(waypoints),
        "deaths": deaths,
        "timeouts": timeouts,
        "total_wall_seconds": sum(wall_seconds),
        "algorithm": first("algorithm"),
        "world_seed": first("world_seed"),
        "training_seed": first("training_seed"),
    }


def read_episodes(path: str | Path) -> list[dict[str, Any]]:
    """Read one JSONL file, ignoring empty lines."""
    path = Path(path)
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number} no es JSON válido") from error
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number} no es un objeto JSON")
        records.append(record)
    return records


@dataclass
class EpisodeAccumulator:
    """Track one episode and emit a common record when it ends."""

    algorithm: str
    initial_distance: float
    goal_min: tuple[float, float, float] | None = None
    goal_max: tuple[float, float, float] | None = None
    world_seed: str | None = None
    training_seed: int | None = None

    def __post_init__(self) -> None:
        self.episode_index = 0
        self.start_episode()

    def start_episode(self, spawn_index: int | None = None) -> None:
        self.episode_index += 1
        self.spawn_index = spawn_index
        self.steps = 0
        self.episode_return = 0.0
        self.terminal_reward = 0.0
        self.shaping_reward = 0.0
        self.best_distance = float(self.initial_distance)
        self.best_waypoints = 0
        self.waypoints_total = 0
        self.failure_reason: str | None = None

    def set_spawn_index(self, spawn_index: int | None) -> None:
        self.spawn_index = spawn_index

    def update(
        self,
        reward: float,
        info: Mapping[str, Any],
        *,
        done: bool,
        global_step: int,
        epsilon: float | None = None,
    ) -> dict[str, Any] | None:
        """Accumulate one policy step; return a record only when the episode ends."""
        self.steps += 1
        self.episode_return += float(reward)
        self.terminal_reward += float(info.get("reward_terminal", reward))
        self.shaping_reward += float(info.get("reward_shaping", 0.0))

        position = info.get("position")
        distance = info.get("distance_to_goal")
        if distance is None and position is not None and self.goal_min is not None:
            assert self.goal_max is not None
            distance = distance_to_goal(position, self.goal_min, self.goal_max)
        if distance is not None:
            self.best_distance = min(self.best_distance, float(distance))

        self.best_waypoints = max(
            self.best_waypoints, int(info.get("waypoints_reached", 0))
        )
        self.waypoints_total = max(
            self.waypoints_total, int(info.get("waypoints_total", 0))
        )
        if info.get("failure_reason") is not None:
            self.failure_reason = str(info["failure_reason"])

        if not done:
            return None

        success = _as_bool(info.get("is_success", False)) or (
            float(info.get("reward_terminal", reward)) > 0.0
        )
        progress = (
            1.0
            if self.initial_distance <= 0.0
            else max(0.0, 1.0 - self.best_distance / self.initial_distance)
        )
        return {
            "schema_version": EPISODE_SCHEMA_VERSION,
            "algorithm": self.algorithm,
            "world_seed": self.world_seed,
            "training_seed": self.training_seed,
            "episode": self.episode_index,
            "global_step": int(global_step),
            "spawn_index": self.spawn_index,
            "steps": self.steps,
            "return": self.episode_return,
            "terminal_reward": self.terminal_reward,
            "shaping_reward": self.shaping_reward,
            "success": success,
            "failure_reason": self.failure_reason,
            "progress": progress,
            "waypoints_reached": self.best_waypoints,
            "waypoints_total": self.waypoints_total,
            "epsilon": epsilon,
        }


class EpisodeLogger:
    """Append common episode records and produce a small summary."""

    def __init__(self, path: str | Path, *, append: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if append and self.path.exists():
            self.records = read_episodes(self.path)
        else:
            self.path.write_text("", encoding="utf-8")
            self.records = []

    def log(self, record: Mapping[str, Any]) -> None:
        record = dict(record)
        self.records.append(record)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, sort_keys=True) + "\n")

    def summary(self) -> dict[str, Any]:
        return summarize_records(self.records)

    def write_summary(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.summary(), indent=2), encoding="utf-8"
        )
        return path


def make_episode_logger_callback(
    logger: EpisodeLogger,
    *,
    algorithm: str,
    initial_distance: float,
    goal_min: Sequence[float],
    goal_max: Sequence[float],
    world_seed: str | None = None,
    training_seed: int | None = None,
    summary_path: str | Path | None = None,
    epsilon_getter: Callable[[Any], float | None] | None = None,
):
    """Create an SB3 callback that writes the common episode schema.

    The callback assumes one environment per runner (the project does not use
    vectorized environments). It imports SB3 lazily so the rest of the module
    remains usable without the training dependency.
    """
    from stable_baselines3.common.callbacks import BaseCallback

    accumulator = EpisodeAccumulator(
        algorithm=algorithm,
        initial_distance=float(initial_distance),
        goal_min=tuple(float(value) for value in goal_min),
        goal_max=tuple(float(value) for value in goal_max),
        world_seed=None if world_seed is None else str(world_seed),
        training_seed=None if training_seed is None else int(training_seed),
    )

    class EpisodeLoggerCallback(BaseCallback):
        def _on_step(self) -> bool:
            rewards = self.locals.get("rewards")
            dones = self.locals.get("dones")
            infos = self.locals.get("infos")
            if rewards is None or dones is None or infos is None:
                return True
            epsilon = (
                epsilon_getter(self.model) if epsilon_getter is not None else None
            )
            global_step = int(getattr(self.model, "num_timesteps", 0))
            for reward, done, info in zip(rewards, dones, infos):
                record = accumulator.update(
                    float(reward),
                    info or {},
                    done=bool(done),
                    global_step=global_step,
                    epsilon=epsilon,
                )
                if record is not None:
                    logger.log(record)
                    accumulator.start_episode()
            return True

        def _on_training_end(self) -> None:
            if summary_path is not None:
                logger.write_summary(summary_path)

    return EpisodeLoggerCallback()
