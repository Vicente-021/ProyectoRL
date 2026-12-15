import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from fortress_rl.plan_experiments import (
    DEFAULT_PROTOCOL,
    PROJECT_ROOT,
    build_plan,
    load_protocol,
    main,
    render_json,
    render_shell,
    validate_protocol,
)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_protocol(DEFAULT_PROTOCOL)
        self.plan = build_plan(self.protocol)

    def test_plan_contains_expected_phases_and_counts(self):
        phases = self.plan["phases"]

        self.assertEqual(len(phases["pilot"]), 3)
        self.assertEqual(len(phases["primary"]), 1)
        self.assertEqual(len(phases["variance"]), 2)
        self.assertEqual(len(phases["ablation"]), 3)
        self.assertEqual(len(phases["baseline"]), 1)
        self.assertEqual(len(phases["evaluation"]), 1)
        self.assertEqual(self.plan["protocol_version"], "1.0")

    def test_primary_command_uses_curriculum_and_mapped_algorithms(self):
        command = self.plan["phases"]["primary"][0]["command"]
        index = command.index("--algorithms")

        self.assertIn("fortress_rl.train_curriculum", command)
        self.assertEqual(
            command[index + 1 : index + 4], ["dqn-own", "dqn", "ppo"]
        )
        self.assertIn("200000", command)
        self.assertIn("--no-preview", command)
        self.assertIn("runs/primary/w54321_t0", command)

    def test_pilot_commands_use_the_route_file(self):
        commands = self.plan["phases"]["pilot"]

        for planned in commands:
            command = planned["command"]
            self.assertIn("--waypoints-file", command)
            self.assertIn("configs/seed54321_route.json", command)
            self.assertIn("20000", command)
            self.assertTrue(
                any(runner in command for runner in (
                    "fortress_rl.train_dqn",
                    "fortress_rl.train_dqn_sb3",
                    "fortress_rl.train_ppo",
                ))
            )

    def test_ablation_commands_use_distinct_reward_flags(self):
        by_name = {
            planned["name"]: planned["command"]
            for planned in self.plan["phases"]["ablation"]
        }

        sparse = next(
            command for name, command in by_name.items() if "sparse_terminal" in name
        )
        distance = next(
            command
            for name, command in by_name.items()
            if "potential_distance_shaping" in name
        )
        route = next(
            command
            for name, command in by_name.items()
            if "waypoint_potential_shaping" in name
        )

        self.assertNotIn("--reward-shaping", sparse)
        self.assertNotIn("--waypoints-file", sparse)
        self.assertIn("--reward-shaping", distance)
        self.assertIn("--waypoints-file", route)

    def test_baseline_command_uses_the_evaluation_horizon(self):
        command = self.plan["phases"]["baseline"][0]["command"]

        self.assertIn("fortress_rl.baseline", command)
        self.assertIn("--episodes", command)
        self.assertIn("30", command)
        self.assertIn("--max-episode-steps", command)
        self.assertIn("500", command)
        self.assertIn("--image-size", command)
        self.assertIn("160", command)
        self.assertIn("results/random_w54321.json", command)

    def test_evaluation_command_uses_frozen_primary_models_and_protocol_seeds(self):
        command = self.plan["phases"]["evaluation"][0]["command"]

        self.assertIn("fortress_rl.evaluate_curriculum", command)
        protocol_path = command[command.index("--protocol") + 1]
        self.assertEqual(protocol_path, "configs/comparison_protocol.json")
        self.assertIn("runs/primary/w54321_t0", command)
        self.assertIn("--model-source", command)
        self.assertIn("stage", command)
        self.assertIn("artifacts/frozen/primary_stage_w54321_t0", command)
        self.assertIn("results/primary_stage_evaluation_w54321_t0.json", command)
        self.assertIn("30", command)
        self.assertIn("10000", command)

    def test_shell_output_is_a_script_with_all_phases(self):
        script = render_shell(self.plan)

        self.assertTrue(script.startswith("#!/usr/bin/env bash"))
        self.assertIn("set -euo pipefail", script)
        self.assertIn("# === primary ===", script)
        self.assertIn("fortress_rl.train_curriculum", script)
        self.assertIn("fortress_rl.evaluate_curriculum", script)
        self.assertIn("fortress_rl.baseline", script)
        self.assertIn("# SKIP generalization", script)

    def test_json_output_round_trips(self):
        payload = json.loads(render_json(self.plan))

        self.assertEqual(payload["protocol_version"], "1.0")
        self.assertEqual(payload["phases"]["primary"][0]["phase"], "primary")

    def test_phase_filter_only_builds_the_requested_phase(self):
        plan = build_plan(self.protocol, phases=["pilot"])

        self.assertEqual(set(plan["phases"]), {"pilot"})

    def test_validation_rejects_a_missing_curriculum(self):
        protocol = json.loads(json.dumps(self.protocol))
        protocol["primary_comparison"]["curriculum"] = "missing.json"

        with self.assertRaisesRegex(ValueError, "curriculum"):
            validate_protocol(protocol, PROJECT_ROOT)

    def test_validation_rejects_a_missing_route(self):
        protocol = json.loads(json.dumps(self.protocol))
        protocol["reward_ablation"]["route"] = "missing-route.json"

        with self.assertRaisesRegex(ValueError, "ruta"):
            validate_protocol(protocol, PROJECT_ROOT)

    def test_check_mode_validates_without_building_commands(self):
        output = StringIO()
        with redirect_stdout(output):
            main(["--check"])

        self.assertIn("Protocolo válido", output.getvalue())

    def test_shell_file_is_written_with_lf_for_bash(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "experimentos.sh"
            main(["--output", str(output_path), "--format", "shell"])
            payload = output_path.read_bytes()

        self.assertNotIn(b"\r\n", payload)
        self.assertIn(b"fortress_rl.evaluate_curriculum", payload)


if __name__ == "__main__":
    unittest.main()
