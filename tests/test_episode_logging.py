import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fortress_rl.episode_logging import (
    EpisodeAccumulator,
    EpisodeLogger,
    distance_to_goal,
    read_episodes,
    summarize_records,
    wilson_interval,
)


class EpisodeLoggingTests(unittest.TestCase):
    def test_distance_to_goal_uses_the_closest_aabb_point(self):
        self.assertEqual(
            distance_to_goal((10.0, 0.0, 0.0), (0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
            0.0,
        )
        self.assertEqual(
            distance_to_goal((13.0, 4.0, 0.0), (0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
            5.0,
        )

    def test_accumulator_emits_success_and_death_records(self):
        accumulator = EpisodeAccumulator(
            algorithm="DQN-own",
            initial_distance=10.0,
            goal_min=(10.0, 0.0, 0.0),
            goal_max=(10.0, 0.0, 0.0),
            world_seed="54321",
            training_seed=0,
        )

        self.assertIsNone(
            accumulator.update(
                0.0,
                {"position": (0.0, 0.0, 0.0)},
                done=False,
                global_step=1,
            )
        )
        self.assertIsNone(
            accumulator.update(
                0.0,
                {"position": (5.0, 0.0, 0.0)},
                done=False,
                global_step=2,
            )
        )
        success = accumulator.update(
            1.0,
            {
                "position": (10.0, 0.0, 0.0),
                "is_success": True,
                "reward_terminal": 1.0,
                "waypoints_reached": 2,
                "waypoints_total": 3,
            },
            done=True,
            global_step=3,
            epsilon=0.1,
        )

        self.assertIsNotNone(success)
        assert success is not None
        self.assertEqual(success["episode"], 1)
        self.assertEqual(success["steps"], 3)
        self.assertEqual(success["return"], 1.0)
        self.assertTrue(success["success"])
        self.assertEqual(success["progress"], 1.0)
        self.assertEqual(success["waypoints_reached"], 2)
        self.assertEqual(success["algorithm"], "DQN-own")
        self.assertEqual(success["world_seed"], "54321")
        self.assertEqual(success["training_seed"], 0)

        accumulator.start_episode(spawn_index=1)
        death = accumulator.update(
            0.0,
            {"position": (5.0, 0.0, 0.0), "failure_reason": "death"},
            done=True,
            global_step=4,
        )
        self.assertIsNotNone(death)
        assert death is not None
        self.assertEqual(death["episode"], 2)
        self.assertFalse(death["success"])
        self.assertEqual(death["failure_reason"], "death")

    def test_summary_counts_success_death_and_timeout(self):
        records = [
            {"success": True, "return": 1.0, "steps": 5, "progress": 1.0},
            {
                "success": False,
                "return": 0.0,
                "steps": 20,
                "progress": 0.2,
                "failure_reason": "death",
            },
            {
                "success": False,
                "return": 0.0,
                "steps": 30,
                "progress": 0.1,
                "failure_reason": None,
            },
        ]

        summary = summarize_records(records)

        self.assertEqual(summary["episodes"], 3)
        self.assertEqual(summary["successes"], 1)
        self.assertAlmostEqual(summary["success_rate"], 1 / 3)
        self.assertEqual(summary["deaths"], 1)
        self.assertEqual(summary["timeouts"], 1)
        self.assertAlmostEqual(summary["mean_steps"], 55 / 3)
        self.assertEqual(summary["best_progress"], 1.0)

    def test_wilson_interval_stays_inside_the_unit_interval(self):
        low, high = wilson_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)

        low, high = wilson_interval(10, 10)
        self.assertLess(low, 1.0)
        self.assertEqual(high, 1.0)

        self.assertEqual(wilson_interval(0, 0), (0.0, 0.0))

    def test_logger_writes_and_appends_common_records(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episodes.jsonl"
            logger = EpisodeLogger(path)
            logger.log({"episode": 1, "success": True, "steps": 5})
            logger.log({"episode": 2, "success": False, "steps": 10})

            self.assertEqual(len(read_episodes(path)), 2)
            self.assertEqual(logger.summary()["episodes"], 2)
            self.assertEqual(logger.summary()["successes"], 1)

            summary_path = Path(directory) / "summary.json"
            logger.write_summary(summary_path)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["episodes"], 2)

            resumed = EpisodeLogger(path, append=True)
            resumed.log({"episode": 3, "success": True, "steps": 7})
            self.assertEqual(resumed.summary()["episodes"], 3)
            self.assertEqual(len(read_episodes(path)), 3)


if __name__ == "__main__":
    unittest.main()
