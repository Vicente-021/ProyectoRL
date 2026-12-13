import json
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from fortress_rl import train_dqn
from fortress_rl import train_ppo


class OwnDQNConfigTests(unittest.TestCase):
    def test_defaults_match_the_documented_pilot_fortress(self):
        args = train_dqn.build_parser().parse_args([])

        self.assertEqual(args.world_seed, train_ppo.PILOT_WORLD_SEED)
        self.assertEqual(args.spawn, train_ppo.PILOT_SPAWN)
        self.assertEqual(args.goal_min, train_ppo.PILOT_GOAL_MIN)
        self.assertEqual(args.goal_max, train_ppo.PILOT_GOAL_MAX)
        self.assertEqual(args.total_timesteps, 20_000)
        self.assertEqual(tuple(args.hidden_sizes), (256, 256))
        self.assertEqual(args.device, "auto")
        self.assertTrue(args.tensorboard)
        self.assertFalse(args.reward_shaping)

    def test_rejects_distance_shaping_and_waypoints_together(self):
        with TemporaryDirectory() as directory:
            waypoints = Path(directory) / "waypoints.json"
            waypoints.write_text(
                json.dumps({"waypoints": [[0.0, 0.0, 0.0]]}), encoding="utf-8"
            )
            parser = train_dqn.build_parser()
            args = parser.parse_args(
                ["--reward-shaping", "--waypoints-file", str(waypoints)]
            )

            with self.assertRaises(SystemExit):
                with redirect_stderr(StringIO()):
                    train_dqn.validate_args(args, parser)

    def test_reads_waypoints_and_per_waypoint_radii(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "waypoints.json"
            path.write_text(
                json.dumps(
                    {
                        "waypoints": [[1, 2, 3], [4, 5, 6]],
                        "radius": 1.25,
                        "waypoint_radii": [0.8, 1.1],
                    }
                ),
                encoding="utf-8",
            )

            waypoints, radii, radius = train_dqn._read_waypoints(path, 1.5)

        self.assertEqual(waypoints, ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)))
        self.assertEqual(radii, (0.8, 1.1))
        self.assertEqual(radius, 1.25)

    def test_goal_distance_is_zero_inside_target_bounds(self):
        distance = train_dqn._distance_to_goal(
            (72.0, 60.0, 674.0),
            (66.0, 55.0, 668.0),
            (78.0, 68.0, 680.0),
        )

        self.assertEqual(distance, 0.0)

    def test_own_dqn_is_available_to_the_curriculum(self):
        from fortress_rl.train_curriculum import MODEL_NAMES

        module, model_name = MODEL_NAMES["dqn-own"]
        self.assertEqual(module, "fortress_rl.train_dqn")
        self.assertTrue(model_name.endswith(".pt"))


if __name__ == "__main__":
    unittest.main()
