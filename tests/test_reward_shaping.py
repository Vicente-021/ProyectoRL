import unittest

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from fortress_rl.env import GoalBounds
from fortress_rl.reward_shaping import (
    PotentialDistanceReward,
    WaypointPotentialReward,
)


class PositionEnv(gym.Env):
    def __init__(self):
        self.action_space = spaces.Discrete(1)
        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(1,), dtype=np.float32
        )
        self.position = (0.0, 64.0, 0.0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position = (0.0, 64.0, 0.0)
        return np.zeros(1, dtype=np.float32), {"position": self.position}

    def step(self, action):
        self.position = (2.0, 64.0, 0.0)
        return (
            np.zeros(1, dtype=np.float32),
            0.0,
            False,
            False,
            {"position": self.position, "is_success": False},
        )


class TerminalPositionEnv(PositionEnv):
    def step(self, action):
        self.position = (2.0, 64.0, 0.0)
        return (
            np.zeros(1, dtype=np.float32),
            0.0,
            True,
            False,
            {"position": self.position, "is_success": False},
        )


class PotentialDistanceRewardTests(unittest.TestCase):
    def test_progress_reward_uses_distance_but_leaves_observation_unchanged(self):
        env = PotentialDistanceReward(
            PositionEnv(), GoalBounds((10, 64, 0), (10, 64, 0)), gamma=0.9, scale=0.5
        )
        observation, _ = env.reset()
        next_observation, reward, terminated, truncated, info = env.step(0)

        # Distance changes 10 -> 8, so F = scale * (gamma * -8 - (-10)) = 1.4.
        self.assertEqual(observation.shape, next_observation.shape)
        self.assertEqual(reward, 1.4)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["distance_to_goal"], 8.0)
        self.assertEqual(info["reward_terminal"], 0.0)
        self.assertAlmostEqual(info["reward_shaping"], 1.4)

    def test_requires_reset_before_step(self):
        env = PotentialDistanceReward(
            PositionEnv(), GoalBounds((10, 64, 0), (10, 64, 0))
        )
        with self.assertRaisesRegex(RuntimeError, "reset"):
            env.step(0)


class WaypointPotentialRewardTests(unittest.TestCase):
    def test_reaching_checkpoint_advances_route_without_leaking_waypoint(self):
        env = WaypointPotentialReward(
            PositionEnv(),
            GoalBounds((10, 64, 0), (10, 64, 0)),
            [(2, 64, 0)],
            gamma=0.9,
            scale=0.5,
            waypoint_radius=0.5,
        )
        observation, _ = env.reset()
        next_observation, reward, terminated, truncated, info = env.step(0)

        self.assertEqual(observation.shape, next_observation.shape)
        self.assertGreater(reward, 0)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["waypoints_reached"], 1)
        self.assertEqual(info["waypoints_total"], 1)
        self.assertEqual(info["reward_terminal"], 0.0)

    def test_terminal_failure_uses_the_absorbing_zero_potential(self):
        env = WaypointPotentialReward(
            TerminalPositionEnv(),
            GoalBounds((10, 64, 0), (10, 64, 0)),
            [(5, 64, 0)],
            gamma=0.9,
            scale=0.5,
            waypoint_radius=1.0,
        )
        env.reset()
        _, _, terminated, _, info = env.step(0)

        # Start potential: -(4 remaining to waypoint + 5 to goal) = -9.
        # A terminal state has potential 0, so the shaping is 0.5 * 9 = 4.5.
        self.assertTrue(terminated)
        self.assertAlmostEqual(info["reward_shaping"], 4.5)

    def test_rejects_empty_or_non_finite_routes(self):
        for points in ([], [(1.0, float("nan"), 2.0)]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                WaypointPotentialReward(
                    PositionEnv(),
                    GoalBounds((10, 64, 0), (10, 64, 0)),
                    points,
                )

    def test_supports_per_waypoint_radii(self):
        env = WaypointPotentialReward(
            PositionEnv(),
            GoalBounds((10, 64, 0), (10, 64, 0)),
            [(2.9, 64, 0)],
            waypoint_radii=[0.5],
        )
        env.reset()
        _, _, _, _, info = env.step(0)
        self.assertEqual(info["waypoints_reached"], 0)

    def test_rejects_mismatched_or_invalid_waypoint_radii(self):
        for radii in ([0.5, 0.75], [0.0], [float("nan")]):
            with self.subTest(radii=radii), self.assertRaises(ValueError):
                WaypointPotentialReward(
                    PositionEnv(),
                    GoalBounds((10, 64, 0), (10, 64, 0)),
                    [(2, 64, 0)],
                    waypoint_radii=radii,
                )


if __name__ == "__main__":
    unittest.main()
