import unittest

from fortress_rl.evaluate_curriculum import (
    advance_waypoint_count,
    summarize_episodes,
)


class DeterministicEvaluationTests(unittest.TestCase):
    def test_waypoints_advance_in_order(self):
        points = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
        radii = [0.5, 0.5]

        self.assertEqual(
            advance_waypoint_count((2, 0, 0), points, radii, reached=0),
            0,
        )
        self.assertEqual(
            advance_waypoint_count((0, 0, 0), points, radii, reached=0),
            1,
        )
        self.assertEqual(
            advance_waypoint_count((2, 0, 0), points, radii, reached=1),
            2,
        )

    def test_stage_summary_reports_success_death_timeout_and_progress(self):
        episodes = [
            {
                "success": True,
                "steps": 10,
                "best_progress": 1.0,
                "waypoints_reached": 2,
                "failure_reason": None,
                "timeout": False,
            },
            {
                "success": False,
                "steps": 20,
                "best_progress": 0.5,
                "waypoints_reached": 1,
                "failure_reason": "death",
                "timeout": False,
            },
            {
                "success": False,
                "steps": 30,
                "best_progress": 0.25,
                "waypoints_reached": 0,
                "failure_reason": None,
                "timeout": True,
            },
        ]
        summary = summarize_episodes(
            episodes, decisions=60, wall_seconds=12.0
        )

        self.assertEqual(summary["successes"], 1)
        self.assertAlmostEqual(summary["success_rate"], 1 / 3)
        low, high = summary["success_ci95"]
        self.assertLess(low, summary["success_rate"])
        self.assertGreater(high, summary["success_rate"])
        self.assertEqual(summary["mean_steps_success"], 10)
        self.assertEqual(summary["mean_steps_all"], 20)
        self.assertEqual(summary["best_progress"], 1)
        self.assertAlmostEqual(summary["mean_waypoints_reached"], 1)
        self.assertEqual(summary["deaths"], 1)
        self.assertEqual(summary["timeouts"], 1)
        self.assertEqual(summary["decisions_per_second"], 5)


if __name__ == "__main__":
    unittest.main()
