import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fortress_rl.summarize_runs import (
    AGGREGATE_COLUMNS,
    aggregate_rows,
    collect_run_summaries,
    infer_algorithm,
    load_monitor_csv,
    write_rows,
)


class SummarizeRunsTests(unittest.TestCase):
    def _write_episodes(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        records = [
            {
                "algorithm": "DQN-own",
                "world_seed": "54321",
                "training_seed": 0,
                "episode": 1,
                "steps": 10,
                "return": 1.0,
                "terminal_reward": 1.0,
                "shaping_reward": 0.2,
                "success": True,
                "failure_reason": None,
                "progress": 1.0,
                "waypoints_reached": 7,
            },
            {
                "algorithm": "DQN-own",
                "world_seed": "54321",
                "training_seed": 0,
                "episode": 2,
                "steps": 20,
                "return": 0.0,
                "terminal_reward": 0.0,
                "shaping_reward": 0.1,
                "success": False,
                "failure_reason": "death",
                "progress": 0.4,
                "waypoints_reached": 3,
            },
        ]
        path.write_text(
            "\n".join(json.dumps(record) for record in records) + "\n",
            encoding="utf-8",
        )

    def test_collects_episodes_and_monitor_fallbacks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_episodes(root / "dqn_own_run" / "episodes.jsonl")

            monitor = root / "ppo_run" / "monitor"
            monitor.parent.mkdir(parents=True, exist_ok=True)
            monitor.write_text(
                '#{"t_start": 0}\n'
                "r,l,t,is_success\n"
                "1.0,10,2.0,1\n"
                "0.0,20,3.0,0\n",
                encoding="utf-8",
            )

            rows = collect_run_summaries([root])

        self.assertEqual(len(rows), 2)
        by_source = {row["source"]: row for row in rows}

        episodes = by_source["episodes.jsonl"]
        self.assertEqual(episodes["algorithm"], "DQN-own")
        self.assertEqual(episodes["episodes"], 2)
        self.assertEqual(episodes["successes"], 1)
        self.assertEqual(episodes["deaths"], 1)
        self.assertEqual(episodes["best_waypoints"], 7)

        monitor_row = by_source["monitor.csv"]
        self.assertEqual(monitor_row["algorithm"], "PPO-SB3")
        self.assertEqual(monitor_row["episodes"], 2)
        self.assertEqual(monitor_row["successes"], 1)
        self.assertAlmostEqual(monitor_row["total_wall_seconds"], 5.0)

    def test_skips_monitor_when_the_same_run_has_episodes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "dqn_own_run"
            self._write_episodes(run / "episodes.jsonl")
            (run / "monitor.csv").write_text(
                "r,l,t,is_success\n1.0,10,2.0,1\n", encoding="utf-8"
            )

            rows = collect_run_summaries([root])

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "episodes.jsonl")

    def test_monitor_parser_and_algorithm_inference(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "monitor.csv"
            path.write_text(
                '#{"t_start": 0}\n'
                "r,l,t,is_success\n"
                "1.0,10,2.0,True\n",
                encoding="utf-8",
            )
            records = load_monitor_csv(path)

        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["success"])
        self.assertEqual(records[0]["steps"], 10)
        self.assertEqual(infer_algorithm("curriculum/dqn/final_approach"), "DQN-SB3")
        self.assertEqual(infer_algorithm("curriculum/ppo/final_approach"), "PPO-SB3")
        self.assertEqual(infer_algorithm("runs/dqn_own_123"), "DQN-own")

    def test_writes_csv_and_json(self):
        rows = [
            {
                "algorithm": "DQN-own",
                "stage": "full_route",
                "episodes": 2,
                "successes": 1,
                "success_rate": 0.5,
                "success_ci95_low": 0.1,
                "success_ci95_high": 0.9,
            }
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = write_rows(rows, output=root / "summary.csv", fmt="csv")
            json_path = write_rows(rows, output=root / "summary.json", fmt="json")

            with csv_path.open(encoding="utf-8") as file:
                parsed = list(csv.DictReader(file))
            self.assertEqual(parsed[0]["algorithm"], "DQN-own")
            self.assertEqual(parsed[0]["successes"], "1")

            parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed_json[0]["algorithm"], "DQN-own")

    def test_aggregates_training_seeds_with_mean_and_std(self):
        rows = [
            {
                "algorithm": "DQN-own",
                "stage": "full_route",
                "world_seed": "54321",
                "source": "episodes.jsonl",
                "training_seed": 0,
                "episodes": 10,
                "successes": 2,
                "success_rate": 0.2,
                "mean_return": 1.0,
                "mean_terminal_reward": 0.2,
                "mean_shaping_reward": 0.8,
                "mean_steps": 100.0,
                "best_progress": 0.5,
                "mean_progress": 0.4,
                "mean_waypoints": 3.0,
                "best_waypoints": 5,
                "deaths": 1,
                "timeouts": 2,
                "total_wall_seconds": 10.0,
            },
            {
                "algorithm": "DQN-own",
                "stage": "full_route",
                "world_seed": "54321",
                "source": "episodes.jsonl",
                "training_seed": 1,
                "episodes": 20,
                "successes": 8,
                "success_rate": 0.4,
                "mean_return": 3.0,
                "mean_terminal_reward": 0.4,
                "mean_shaping_reward": 1.6,
                "mean_steps": 200.0,
                "best_progress": 0.9,
                "mean_progress": 0.6,
                "mean_waypoints": 5.0,
                "best_waypoints": 7,
                "deaths": 0,
                "timeouts": 1,
                "total_wall_seconds": 20.0,
            },
        ]

        aggregated = aggregate_rows(rows)

        self.assertEqual(len(aggregated), 1)
        row = aggregated[0]
        self.assertEqual(row["n_runs"], 2)
        self.assertEqual(row["training_seeds"], [0, 1])
        self.assertEqual(row["episodes_total"], 30)
        self.assertEqual(row["successes_total"], 10)
        self.assertAlmostEqual(row["success_rate_pooled"], 10 / 30)
        self.assertAlmostEqual(row["success_rate_mean"], 0.3)
        self.assertAlmostEqual(row["success_rate_std"], 0.141421356, places=6)
        self.assertAlmostEqual(row["mean_return_mean"], 2.0)
        self.assertAlmostEqual(row["mean_return_std"], 1.414213562, places=6)
        self.assertAlmostEqual(row["mean_steps_mean"], 150.0)
        self.assertAlmostEqual(row["best_progress_max"], 0.9)
        self.assertEqual(row["deaths_total"], 1)
        self.assertEqual(row["timeouts_total"], 3)

    def test_single_run_aggregation_keeps_std_at_zero(self):
        row = {
            "algorithm": "PPO-SB3",
            "stage": "full_route",
            "world_seed": "54321",
            "source": "episodes.jsonl",
            "training_seed": 0,
            "episodes": 10,
            "successes": 1,
            "success_rate": 0.1,
            "mean_return": 0.5,
        }

        aggregated = aggregate_rows([row])[0]

        self.assertEqual(aggregated["n_runs"], 1)
        self.assertEqual(aggregated["training_seeds"], [0])
        self.assertEqual(aggregated["success_rate_std"], 0.0)
        self.assertEqual(aggregated["mean_return_std"], 0.0)

    def test_writes_aggregate_csv_with_list_fields(self):
        aggregated = aggregate_rows(
            [
                {
                    "algorithm": "DQN-own",
                    "stage": "full_route",
                    "world_seed": "54321",
                    "source": "episodes.jsonl",
                    "training_seed": 0,
                    "episodes": 10,
                    "successes": 1,
                    "success_rate": 0.1,
                    "mean_return": 0.5,
                },
                {
                    "algorithm": "DQN-own",
                    "stage": "full_route",
                    "world_seed": "54321",
                    "source": "episodes.jsonl",
                    "training_seed": 1,
                    "episodes": 10,
                    "successes": 2,
                    "success_rate": 0.2,
                    "mean_return": 0.7,
                },
            ]
        )
        with TemporaryDirectory() as directory:
            path = write_rows(
                aggregated,
                output=Path(directory) / "aggregate.csv",
                fmt="csv",
                columns=AGGREGATE_COLUMNS,
            )
            with path.open(encoding="utf-8") as file:
                parsed = list(csv.DictReader(file))

        self.assertEqual(parsed[0]["n_runs"], "2")
        self.assertEqual(parsed[0]["training_seeds"], "0;1")
        self.assertEqual(parsed[0]["successes_total"], "3")


if __name__ == "__main__":
    unittest.main()
