import json
import unittest
from pathlib import Path

from fortress_rl.train_curriculum import (
    DEFAULT_CURRICULUM,
    _build_stage_command,
    allocate_stage_steps,
    build_parser,
    _validate_curriculum,
)


class CurriculumBudgetTests(unittest.TestCase):
    def test_allocates_two_hundred_thousand_steps_per_algorithm(self):
        self.assertEqual(
            allocate_stage_steps(200_000, (1, 2, 5)),
            (25_000, 50_000, 125_000),
        )

    def test_preserves_total_when_budget_does_not_divide_evenly(self):
        budgets = allocate_stage_steps(101, (1, 2, 5))
        self.assertEqual(sum(budgets), 101)
        self.assertTrue(all(budget > 0 for budget in budgets))

    def test_rejects_non_positive_budgets_and_weights(self):
        for total, weights in ((0, (1,)), (3, (1, 0)), (1, (1, 1))):
            with self.subTest(total=total, weights=weights), self.assertRaises(
                ValueError
            ):
                allocate_stage_steps(total, weights)


class CurriculumConfigTests(unittest.TestCase):
    def test_preview_and_readable_resolution_are_defaults(self):
        args = build_parser().parse_args([])
        self.assertTrue(args.preview)
        self.assertEqual(args.image_size, (640, 360))

    def test_preview_can_be_disabled_for_headless_runs(self):
        args = build_parser().parse_args(
            ["--no-preview", "--image-size", "160", "90"]
        )
        self.assertFalse(args.preview)
        self.assertEqual(tuple(args.image_size), (160, 90))

    def test_seed_route_has_three_ordered_stages_with_matching_radii(self):
        config = json.loads(DEFAULT_CURRICULUM.read_text(encoding="utf-8"))
        validated = _validate_curriculum(config)
        self.assertEqual(
            [stage["name"] for stage in validated["stages"]],
            ["final_approach", "detour_from_checkpoint3", "full_route"],
        )
        self.assertEqual(
            [len(stage["waypoints"]) for stage in validated["stages"]],
            [1, 4, 7],
        )

    def test_curriculum_accepts_the_own_dqn_algorithm(self):
        args = build_parser().parse_args(["--algorithms", "dqn-own"])

        self.assertEqual(args.algorithms, ["dqn-own"])

    def test_builds_a_rerunnable_command_for_the_own_dqn(self):
        curriculum = json.loads(DEFAULT_CURRICULUM.read_text(encoding="utf-8"))
        args = build_parser().parse_args(["--algorithms", "dqn-own"])
        stage = curriculum["stages"][0]

        command = _build_stage_command(
            "dqn-own",
            args,
            curriculum,
            stage,
            25_000,
            Path("waypoints.json"),
            Path("run"),
            None,
        )

        self.assertIn("fortress_rl.train_dqn", command)
        self.assertIn("--waypoints-file", command)
        self.assertIn("--total-timesteps", command)
        self.assertIn("25000", command)
        self.assertIn("--run-dir", command)
        self.assertNotIn("--resume-from", command)
        self.assertNotIn("--reset-num-timesteps", command)

        resumed = _build_stage_command(
            "dqn-own",
            args,
            curriculum,
            stage,
            25_000,
            Path("waypoints.json"),
            Path("run"),
            Path("previous.pt"),
        )
        self.assertIn("--resume-from", resumed)
        self.assertIn("--reset-num-timesteps", resumed)

    def test_rejects_stage_with_mismatched_waypoint_radii(self):
        config = json.loads(DEFAULT_CURRICULUM.read_text(encoding="utf-8"))
        config["stages"][0]["waypoint_radii"] = []
        with self.assertRaisesRegex(ValueError, "match"):
            _validate_curriculum(config)


if __name__ == "__main__":
    unittest.main()
