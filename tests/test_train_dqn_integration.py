import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from fortress_rl import train_dqn
from fortress_rl.env import GoalBounds

try:
    import torch  # noqa: F401

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class _FakeFortressEnv(gym.Env):
    """Minimal Gymnasium environment used to exercise the training loop."""

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)
        self.steps = 0
        self.closed = False
        self.goal_bounds = GoalBounds((5.0, 0.0, 0.0), (5.0, 0.0, 0.0))

    def reset(self, *, seed=None, options=None):
        del seed, options
        self.steps = 0
        return np.zeros(2, dtype=np.float32), {
            "position": (0.0, 0.0, 0.0),
            "spawn_index": 0,
        }

    def step(self, action):
        self.steps += 1
        done = self.steps >= 5
        success = done and int(action) == 1
        reward = 1.0 if success else 0.0
        return (
            np.zeros(2, dtype=np.float32),
            reward,
            done,
            False,
            {
                "position": (float(self.steps), 0.0, 0.0),
                "is_success": success,
                "reward_terminal": reward,
                "reward_shaping": 0.0,
                "waypoints_reached": 0,
                "waypoints_total": 0,
                "failure_reason": None,
            },
        )

    def close(self) -> None:
        self.closed = True


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch no está instalado")
class OwnDQNTrainingLoopTests(unittest.TestCase):
    def test_training_loop_saves_checkpoints_and_metrics(self):
        environment = _FakeFortressEnv()
        with TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            args = train_dqn.build_parser().parse_args(
                [
                    "--run-dir",
                    str(run_dir),
                    "--total-timesteps",
                    "40",
                    "--learning-starts",
                    "8",
                    "--batch-size",
                    "4",
                    "--buffer-size",
                    "100",
                    "--checkpoint-freq",
                    "20",
                    "--hidden-sizes",
                    "16",
                    "--device",
                    "cpu",
                    "--seed",
                    "0",
                    "--no-tensorboard",
                    "--no-preview",
                ]
            )
            train_dqn.validate_args(args, train_dqn.build_parser())

            with patch.object(
                train_dqn, "create_environment", return_value=environment
            ), patch.object(train_dqn, "validate_craftground_toolchain"), patch.object(
                train_dqn, "configure_craftground_window"
            ):
                with redirect_stdout(StringIO()):
                    model_path = train_dqn.train(args)

            summary = json.loads(
                (run_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertTrue(model_path.is_file())
            self.assertTrue((run_dir / "config.json").is_file())
            self.assertTrue((run_dir / "episodes.jsonl").is_file())
            self.assertTrue(
                (run_dir / "checkpoints" / "dqn_own_20_steps.pt").is_file()
            )
            self.assertGreaterEqual(summary["episodes"], 1)
            self.assertEqual(summary["algorithm"], "DQN-own")
            self.assertTrue(environment.closed)

    def test_training_loop_uses_waypoint_potential_shaping(self):
        environment = _FakeFortressEnv()
        with TemporaryDirectory() as directory:
            directory_path = Path(directory)
            waypoints = directory_path / "waypoints.json"
            waypoints.write_text(
                json.dumps({"waypoints": [[2.0, 0.0, 0.0]], "radius": 1.0}),
                encoding="utf-8",
            )
            run_dir = directory_path / "run"
            args = train_dqn.build_parser().parse_args(
                [
                    "--run-dir",
                    str(run_dir),
                    "--waypoints-file",
                    str(waypoints),
                    "--total-timesteps",
                    "20",
                    "--learning-starts",
                    "8",
                    "--batch-size",
                    "4",
                    "--buffer-size",
                    "100",
                    "--checkpoint-freq",
                    "20",
                    "--hidden-sizes",
                    "16",
                    "--device",
                    "cpu",
                    "--seed",
                    "0",
                    "--no-tensorboard",
                    "--no-preview",
                ]
            )
            train_dqn.validate_args(args, train_dqn.build_parser())

            with patch.object(
                train_dqn, "create_environment", return_value=environment
            ), patch.object(train_dqn, "validate_craftground_toolchain"), patch.object(
                train_dqn, "configure_craftground_window"
            ):
                with redirect_stdout(StringIO()):
                    train_dqn.train(args)

            summary = json.loads(
                (run_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["reward_mode"], "waypoint_potential_shaping")
            self.assertEqual(summary["waypoints_total"], 1)
            self.assertTrue(environment.closed)


if __name__ == "__main__":
    unittest.main()
