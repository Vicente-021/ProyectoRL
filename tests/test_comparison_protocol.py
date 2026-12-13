import json
import unittest
from pathlib import Path

from fortress_rl import train_dqn, train_ppo
from fortress_rl.train_curriculum import (
    DEFAULT_CURRICULUM,
    allocate_stage_steps,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = PROJECT_ROOT / "configs" / "comparison_protocol.json"


class ComparisonProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        self.curriculum = json.loads(
            DEFAULT_CURRICULUM.read_text(encoding="utf-8")
        )

    def test_methods_and_primary_comparison_are_consistent(self):
        methods = self.protocol["methods"]
        primary = self.protocol["primary_comparison"]

        self.assertEqual(
            set(methods),
            {"random", "dqn-own", "dqn-sb3", "ppo-sb3"},
        )
        self.assertTrue(set(primary["algorithms"]).issubset(methods))
        self.assertEqual(
            set(self.protocol["pilot"]["algorithms"]), set(primary["algorithms"])
        )

    def test_world_and_curriculum_match_the_verified_54321_config(self):
        world = self.protocol["worlds"]["train"]
        stage = self.curriculum["stages"][-1]

        self.assertEqual(world["seed"], self.curriculum["world_seed"])
        self.assertEqual(
            tuple(world["spawn"]), tuple(stage["spawn"]), "full_route spawn"
        )
        self.assertEqual(world["yaw"], stage["yaw"])
        self.assertEqual(
            tuple(world["goal_min"]), tuple(self.curriculum["goal_min"])
        )
        self.assertEqual(
            tuple(world["goal_max"]), tuple(self.curriculum["goal_max"])
        )
        self.assertTrue((PROJECT_ROOT / world["curriculum"]).is_file())
        self.assertTrue((PROJECT_ROOT / world["route"]).is_file())

    def test_primary_budget_matches_the_curriculum_weights(self):
        primary = self.protocol["primary_comparison"]
        self.assertEqual(
            primary["stage_weights"], self.curriculum["stage_weights"]
        )
        self.assertEqual(
            allocate_stage_steps(
                primary["total_timesteps"], primary["stage_weights"]
            ),
            (25_000, 50_000, 125_000),
        )

    def test_dqn_hyperparameters_match_the_own_runner_defaults(self):
        args = train_dqn.build_parser().parse_args([])
        expected = self.protocol["hyperparameters"]["dqn"]

        self.assertEqual(tuple(args.hidden_sizes), tuple(expected["hidden_sizes"]))
        self.assertEqual(args.learning_rate, expected["learning_rate"])
        self.assertEqual(args.gamma, expected["gamma"])
        self.assertEqual(args.batch_size, expected["batch_size"])
        self.assertEqual(args.buffer_size, expected["buffer_size"])
        self.assertEqual(args.learning_starts, expected["learning_starts"])
        self.assertEqual(args.train_freq, expected["train_freq"])
        self.assertEqual(args.gradient_steps, expected["gradient_steps"])
        self.assertEqual(
            args.target_update_interval, expected["target_update_interval"]
        )
        self.assertEqual(
            args.exploration_fraction, expected["exploration_fraction"]
        )
        self.assertEqual(
            args.exploration_final_eps, expected["exploration_final_eps"]
        )
        self.assertEqual(args.max_grad_norm, expected["max_grad_norm"])

    def test_ppo_hyperparameters_match_the_runner_defaults(self):
        args = train_ppo.build_parser().parse_args([])
        expected = self.protocol["hyperparameters"]["ppo"]

        self.assertEqual(args.learning_rate, expected["learning_rate"])
        self.assertEqual(args.n_steps, expected["n_steps"])
        self.assertEqual(args.batch_size, expected["batch_size"])
        self.assertEqual(args.n_epochs, expected["n_epochs"])
        self.assertEqual(args.gamma, expected["gamma"])
        self.assertEqual(args.gae_lambda, expected["gae_lambda"])
        self.assertEqual(args.ent_coef, expected["ent_coef"])

    def test_evaluation_and_seed_policy_are_explicit(self):
        evaluation = self.protocol["evaluation"]
        worlds = self.protocol["worlds"]

        self.assertTrue(evaluation["deterministic"])
        self.assertTrue(evaluation["use_base_environment"])
        self.assertEqual(
            evaluation["episodes_per_stage"],
            self.protocol["primary_comparison"]["evaluation_episodes_per_stage"],
        )
        self.assertGreater(evaluation["episodes_per_stage"], 0)
        self.assertNotEqual(
            worlds["train"]["seed"], worlds["validation"]["seed"]
        )
        self.assertEqual(
            self.protocol["baseline"]["max_episode_steps"],
            self.protocol["environment"]["max_episode_steps"],
        )
        self.assertEqual(
            self.protocol["baseline"]["tick_rate"],
            self.protocol["environment"]["tick_rate"],
        )
        self.assertEqual(
            self.protocol["baseline"]["action_repeat"],
            self.protocol["environment"]["action_repeat"],
        )

        generalization = self.protocol["generalization"]
        if not generalization["enabled"]:
            self.assertEqual(generalization["world_seeds"], [])
        else:
            self.assertTrue(generalization["world_seeds"])

    def test_reward_ablation_uses_the_same_world_and_route(self):
        ablation = self.protocol["reward_ablation"]

        self.assertEqual(ablation["world"], "train")
        self.assertEqual(
            set(ablation["modes"]),
            {
                "sparse_terminal",
                "potential_distance_shaping",
                "waypoint_potential_shaping",
            },
        )
        self.assertTrue((PROJECT_ROOT / ablation["route"]).is_file())
        self.assertLessEqual(
            ablation["total_timesteps"],
            self.protocol["primary_comparison"]["total_timesteps"],
        )


if __name__ == "__main__":
    unittest.main()
