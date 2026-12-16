"""Potential-based reward shaping using hidden goal geometry."""

from __future__ import annotations

import math
from typing import Any, Sequence

import gymnasium as gym

from .env import GoalBounds


class PotentialDistanceReward(gym.Wrapper):
    """Add potential-based progress reward without changing observations.

    The goal region and player position are used only to calculate reward.
    The policy continues to receive exactly the wrapped environment's original
    observation.
    """

    def __init__(
        self,
        env: gym.Env,
        goal_bounds: GoalBounds,
        *,
        gamma: float = 0.99,
        scale: float = 0.05,
    ) -> None:
        super().__init__(env)
        if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be finite and between 0 and 1")
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and greater than 0")
        self.goal_bounds = goal_bounds
        self.gamma = float(gamma)
        self.scale = float(scale)
        self._potential: float | None = None

    def _distance(self, position: tuple[float, float, float]) -> float:
        deltas = tuple(
            max(low - value, 0.0, value - high)
            for value, low, high in zip(
                position,
                self.goal_bounds.minimum,
                self.goal_bounds.maximum,
            )
        )
        return math.sqrt(sum(delta * delta for delta in deltas))

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
        distance = self._distance(tuple(info["position"]))
        self._potential = -distance
        shaped_info = dict(info)
        shaped_info["distance_to_goal"] = distance
        return observation, shaped_info

    def step(self, action: Any):
        if self._potential is None:
            raise RuntimeError("Call reset() before step()")

        observation, terminal_reward, terminated, truncated, info = self.env.step(action)
        distance = self._distance(tuple(info["position"]))
        next_potential = -distance
        if terminated:
            # All terminal states are absorbing for the potential calculation.
            next_potential = 0.0

        failure = str(info.get("failure_reason") or "").lower() in (
            "death",
            "fall",
        )
        if failure:
            # Keep the explicit terminal penalty visible to the policy.
            shaping_reward = 0.0
        else:
            shaping_reward = self.scale * (
                self.gamma * next_potential - self._potential
            )
        self._potential = next_potential
        shaped_info = dict(info)
        shaped_info["distance_to_goal"] = distance
        shaped_info["reward_terminal"] = float(terminal_reward)
        shaped_info["reward_shaping"] = float(shaping_reward)
        return (
            observation,
            float(terminal_reward + shaping_reward),
            terminated,
            truncated,
            shaped_info,
        )


class WaypointPotentialReward(gym.Wrapper):
    """Potential shaping along a manually verified, traversable waypoint route.

    Waypoint positions and the final goal are privileged reward/evaluation
    data only. They are never appended to the agent's observation. Waypoints
    must be checked to lie on walkable fortress corridors; straight-line
    interpolation through unknown geometry is not a valid route.
    """

    def __init__(
        self,
        env: gym.Env,
        goal_bounds: GoalBounds,
        waypoints: Sequence[tuple[float, float, float]],
        *,
        gamma: float = 0.99,
        scale: float = 0.05,
        waypoint_radius: float = 1.5,
        waypoint_radii: Sequence[float] | None = None,
    ) -> None:
        super().__init__(env)
        if not waypoints:
            raise ValueError("waypoints must contain at least one route checkpoint")
        if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be finite and between 0 and 1")
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and greater than 0")
        if not math.isfinite(waypoint_radius) or waypoint_radius <= 0.0:
            raise ValueError("waypoint_radius must be finite and greater than 0")
        if any(
            len(point) != 3 or not all(math.isfinite(float(axis)) for axis in point)
            for point in waypoints
        ):
            raise ValueError("every waypoint must be a finite (x, y, z) position")
        if waypoint_radii is None:
            radii = (float(waypoint_radius),) * len(waypoints)
        else:
            radii = tuple(float(radius) for radius in waypoint_radii)
            if len(radii) != len(waypoints):
                raise ValueError("waypoint_radii must match the waypoint count")
            if any(not math.isfinite(radius) or radius <= 0 for radius in radii):
                raise ValueError("every waypoint radius must be finite and positive")

        self.goal_bounds = goal_bounds
        self.waypoints = tuple(tuple(float(axis) for axis in point) for point in waypoints)
        self.gamma = float(gamma)
        self.scale = float(scale)
        self.waypoint_radius = float(waypoint_radius)
        self.waypoint_radii = radii
        self._next_waypoint = 0
        self._potential: float | None = None

    @staticmethod
    def _point_distance(
        left: tuple[float, float, float],
        right: tuple[float, float, float],
    ) -> float:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))

    def _goal_distance(self, position: tuple[float, float, float]) -> float:
        deltas = tuple(
            max(low - value, 0.0, value - high)
            for value, low, high in zip(
                position, self.goal_bounds.minimum, self.goal_bounds.maximum
            )
        )
        return math.sqrt(sum(delta * delta for delta in deltas))

    def _remaining_route_distance(
        self,
        position: tuple[float, float, float],
        waypoint_index: int,
    ) -> float:
        if waypoint_index >= len(self.waypoints):
            return self._goal_distance(position)

        next_point = self.waypoints[waypoint_index]
        remaining = max(
            0.0,
            self._point_distance(position, next_point)
            - self.waypoint_radii[waypoint_index],
        )
        for index in range(waypoint_index, len(self.waypoints) - 1):
            remaining += self._point_distance(
                self.waypoints[index], self.waypoints[index + 1]
            )
        remaining += self._goal_distance(self.waypoints[-1])
        return remaining

    def _advance_waypoints(self, position: tuple[float, float, float]) -> None:
        while self._next_waypoint < len(self.waypoints):
            if (
                self._point_distance(
                    position, self.waypoints[self._next_waypoint]
                )
                > self.waypoint_radii[self._next_waypoint]
            ):
                break
            self._next_waypoint += 1

    def _info(self, info: dict[str, Any]) -> dict[str, Any]:
        result = dict(info)
        result["waypoints_reached"] = self._next_waypoint
        result["waypoints_total"] = len(self.waypoints)
        result["distance_to_next_waypoint"] = (
            self._point_distance(
                tuple(info["position"]), self.waypoints[self._next_waypoint]
            )
            if self._next_waypoint < len(self.waypoints)
            else self._goal_distance(tuple(info["position"]))
        )
        return result

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        observation, info = self.env.reset(seed=seed, options=options)
        position = tuple(info["position"])
        self._next_waypoint = 0
        self._advance_waypoints(position)
        self._potential = -self._remaining_route_distance(
            position, self._next_waypoint
        )
        return observation, self._info(info)

    def step(self, action: Any):
        if self._potential is None:
            raise RuntimeError("Call reset() before step()")

        observation, terminal_reward, terminated, truncated, info = self.env.step(action)
        position = tuple(info["position"])
        self._advance_waypoints(position)
        next_potential = -self._remaining_route_distance(
            position, self._next_waypoint
        )
        failure = str(info.get("failure_reason") or "").lower() in (
            "death",
            "fall",
        )
        if terminated:
            next_potential = 0.0
        if failure:
            # Do not let the terminal potential jump mask the explicit negative
            # reward that teaches PPO to avoid falls and deaths.
            shaping_reward = 0.0
        else:
            shaping_reward = self.scale * (
                self.gamma * next_potential - self._potential
            )
        self._potential = next_potential
        shaped_info = self._info(info)
        shaped_info["reward_terminal"] = float(terminal_reward)
        shaped_info["reward_shaping"] = float(shaping_reward)
        return (
            observation,
            float(terminal_reward + shaping_reward),
            terminated,
            truncated,
            shaped_info,
        )
