import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fortress_rl import evaluate_curriculum
from fortress_rl.evaluate_curriculum import (
    MODEL_FILES,
    RUN_DIRECTORY_NAMES,
    advance_waypoint_count,
    build_parser,
    freeze_models,
    resolve_model_paths,
    run_evaluation,
    summarize_episodes,
)


STAGE_NAMES = ("final_approach", "detour_from_checkpoint3", "full_route")
ALGORITHMS = ("dqn-own", "dqn-sb3", "ppo-sb3")


def _make_fake_runs(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "training_commit.txt").write_text("test-commit\n", encoding="utf-8")
    for algorithm in ALGORITHMS:
        model_name, _ = MODEL_FILES[algorithm]
        for stage_name in STAGE_NAMES:
            stage_dir = root / RUN_DIRECTORY_NAMES[algorithm] / stage_name
            stage_dir.mkdir(parents=True, exist_ok=True)
            (stage_dir / model_name).write_bytes(
                f"{algorithm}:{stage_name}".encode("utf-8")
            )
            (stage_dir / "config.json").write_text(
                json.dumps({"stage": stage_name}), encoding="utf-8"
            )
            (stage_dir / "waypoints.json").write_text(
                json.dumps({"waypoints": []}), encoding="utf-8"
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

    def test_resolve_model_paths_uses_each_stage_model_by_default(self):
        stages = [{"name": name} for name in STAGE_NAMES]
        paths = resolve_model_paths(
            Path("runs"),
            ["ppo-sb3"],
            stages,
            model_source="stage",
        )

        self.assertEqual(
            paths[("ppo-sb3", "final_approach")],
            Path("runs/ppo/final_approach/ppo_nether_fortress_final.zip"),
        )
        self.assertEqual(
            paths[("ppo-sb3", "full_route")],
            Path("runs/ppo/full_route/ppo_nether_fortress_final.zip"),
        )

    def test_resolve_model_paths_can_keep_full_route_transfer_mode(self):
        stages = [{"name": name} for name in STAGE_NAMES]
        paths = resolve_model_paths(
            Path("runs"),
            ["ppo-sb3"],
            stages,
            model_source="full_route",
        )

        self.assertTrue(
            all(
                path == Path("runs/ppo/full_route/ppo_nether_fortress_final.zip")
                for path in paths.values()
            )
        )

    def test_freeze_models_copies_each_stage_with_stage_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            _make_fake_runs(runs)
            frozen = root / "frozen"
            manifest = freeze_models(
                runs,
                frozen,
                ALGORITHMS,
                training_commit="test-commit",
                model_source="stage",
                stages=[{"name": name} for name in STAGE_NAMES],
            )

            self.assertTrue(
                (
                    frozen
                    / "ppo-sb3"
                    / "final_approach"
                    / "ppo_nether_fortress_final.zip"
                ).is_file()
            )
            self.assertTrue(
                (
                    frozen
                    / "dqn-own"
                    / "full_route"
                    / "dqn_nether_fortress_final.pt"
                ).is_file()
            )
            self.assertEqual(manifest["model_source"], "stage")
            self.assertEqual(manifest["stages"], list(STAGE_NAMES))
            self.assertIn(
                "ppo-sb3/final_approach/ppo_nether_fortress_final.zip",
                manifest["artifacts"],
            )
            self.assertEqual(
                (frozen / "ppo-sb3" / "final_approach" / "config.json").read_text(
                    encoding="utf-8"
                ),
                json.dumps({"stage": "final_approach"}),
            )

    def test_freeze_models_keeps_full_route_layout_for_transfer_mode(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            _make_fake_runs(runs)
            frozen = root / "frozen"
            manifest = freeze_models(
                runs,
                frozen,
                ALGORITHMS,
                training_commit="test-commit",
                model_source="full_route",
                stages=[{"name": name} for name in STAGE_NAMES],
            )

            self.assertTrue(
                (frozen / "ppo-sb3" / "ppo_nether_fortress_final.zip").is_file()
            )
            self.assertFalse((frozen / "ppo-sb3" / "final_approach").exists())
            self.assertEqual(manifest["stages"], ["full_route"])

    def test_freeze_models_rejects_a_missing_stage_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            _make_fake_runs(runs)
            missing = (
                runs
                / "ppo"
                / "final_approach"
                / "ppo_nether_fortress_final.zip"
            )
            missing.unlink()

            with self.assertRaises(FileNotFoundError):
                freeze_models(
                    runs,
                    root / "frozen",
                    ["ppo-sb3"],
                    training_commit="test-commit",
                    model_source="stage",
                    stages=[{"name": name} for name in STAGE_NAMES],
                )

    def test_run_evaluation_uses_stage_models_and_writes_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            _make_fake_runs(runs)
            frozen = root / "frozen"
            output = root / "evaluation.json"
            args = build_parser().parse_args(
                [
                    "--runs-root",
                    str(runs),
                    "--frozen-dir",
                    str(frozen),
                    "--output",
                    str(output),
                    "--episodes-per-stage",
                    "1",
                    "--seed-base",
                    "10000",
                    "--quiet-gradle",
                ]
            )
            calls = []

            def fake_evaluate(
                algorithm, model_path, protocol, stage, **kwargs
            ):
                del protocol, kwargs
                calls.append((algorithm, str(model_path), stage["name"]))
                return {
                    "algorithm": algorithm,
                    "stage": stage["name"],
                    "model_path": str(model_path),
                    "deterministic": True,
                    "base_environment": True,
                    "episodes_detail": [],
                }

            with patch.object(
                evaluate_curriculum, "evaluate_stage", side_effect=fake_evaluate
            ), redirect_stdout(StringIO()):
                run_evaluation(args)

            by_key = {(algorithm, stage): path for algorithm, path, stage in calls}
            self.assertEqual(
                by_key[("ppo-sb3", "final_approach")],
                str(runs / "ppo" / "final_approach" / "ppo_nether_fortress_final.zip"),
            )
            self.assertEqual(
                by_key[("ppo-sb3", "full_route")],
                str(runs / "ppo" / "full_route" / "ppo_nether_fortress_final.zip"),
            )
            self.assertEqual(
                by_key[("dqn-own", "final_approach")],
                str(
                    runs
                    / "dqn-own"
                    / "final_approach"
                    / "dqn_nether_fortress_final.pt"
                ),
            )
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["model_source"], "stage")
            self.assertEqual(
                result["evaluation"]["model_source"], "stage"
            )
            self.assertTrue(
                (
                    frozen
                    / "ppo-sb3"
                    / "final_approach"
                    / "ppo_nether_fortress_final.zip"
                ).is_file()
            )

    def test_run_evaluation_supports_full_route_transfer_mode(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            _make_fake_runs(runs)
            args = build_parser().parse_args(
                [
                    "--runs-root",
                    str(runs),
                    "--frozen-dir",
                    str(root / "frozen"),
                    "--output",
                    str(root / "evaluation.json"),
                    "--episodes-per-stage",
                    "1",
                    "--model-source",
                    "full_route",
                    "--quiet-gradle",
                ]
            )
            calls = []

            def fake_evaluate(algorithm, model_path, protocol, stage, **kwargs):
                del protocol, kwargs
                calls.append((algorithm, str(model_path), stage["name"]))
                return {
                    "algorithm": algorithm,
                    "stage": stage["name"],
                    "model_path": str(model_path),
                    "deterministic": True,
                    "base_environment": True,
                    "episodes_detail": [],
                }

            with patch.object(
                evaluate_curriculum, "evaluate_stage", side_effect=fake_evaluate
            ), redirect_stdout(StringIO()):
                run_evaluation(args)

            ppo_paths = {
                stage: path for algorithm, path, stage in calls if algorithm == "ppo-sb3"
            }
            self.assertEqual(
                set(ppo_paths.values()),
                {str(runs / "ppo" / "full_route" / "ppo_nether_fortress_final.zip")},
            )


if __name__ == "__main__":
    unittest.main()
