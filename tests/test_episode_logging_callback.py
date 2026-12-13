import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from fortress_rl.episode_logging import (
    EpisodeLogger,
    make_episode_logger_callback,
    read_episodes,
)


class EpisodeLoggerCallbackTests(unittest.TestCase):
    def _fake_sb3_modules(self):
        sb3 = types.ModuleType("stable_baselines3")
        common = types.ModuleType("stable_baselines3.common")
        callbacks = types.ModuleType("stable_baselines3.common.callbacks")

        class BaseCallback:
            def __init__(self, verbose=0):
                self.verbose = verbose
                self.locals = {}
                self.model = None
                self.num_timesteps = 0

        callbacks.BaseCallback = BaseCallback
        common.callbacks = callbacks
        sb3.common = common
        return {
            "stable_baselines3": sb3,
            "stable_baselines3.common": common,
            "stable_baselines3.common.callbacks": callbacks,
        }

    def test_callback_logs_done_episodes_and_writes_summary(self):
        with TemporaryDirectory() as directory:
            run_dir = Path(directory)
            logger = EpisodeLogger(run_dir / "episodes.jsonl")
            with patch.dict(sys.modules, self._fake_sb3_modules()):
                callback = make_episode_logger_callback(
                    logger,
                    algorithm="DQN-SB3",
                    initial_distance=10.0,
                    goal_min=(10.0, 0.0, 0.0),
                    goal_max=(10.0, 0.0, 0.0),
                    world_seed="54321",
                    training_seed=0,
                    summary_path=run_dir / "summary.json",
                    epsilon_getter=lambda model: model.exploration_rate,
                )

            callback.locals = {
                "rewards": [0.0, 1.0],
                "dones": [False, True],
                "infos": [
                    {"position": (5.0, 0.0, 0.0)},
                    {
                        "position": (10.0, 0.0, 0.0),
                        "is_success": True,
                        "reward_terminal": 1.0,
                    },
                ],
            }
            callback.model = SimpleNamespace(
                num_timesteps=2, exploration_rate=0.05
            )

            callback._on_step()
            callback._on_training_end()

            records = read_episodes(run_dir / "episodes.jsonl")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["episode"], 1)
            self.assertEqual(records[0]["steps"], 2)
            self.assertTrue(records[0]["success"])
            self.assertEqual(records[0]["algorithm"], "DQN-SB3")
            self.assertEqual(records[0]["epsilon"], 0.05)
            self.assertEqual(records[0]["progress"], 1.0)
            self.assertTrue((run_dir / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
