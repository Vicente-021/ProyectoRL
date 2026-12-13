import unittest

import numpy as np

try:
    import torch

    from fortress_rl.dqn import DQNAgent, ReplayBuffer

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    DQNAgent = None
    ReplayBuffer = None
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch no está instalado")
class DQNAgentTests(unittest.TestCase):
    def _agent(self, **overrides) -> "DQNAgent":
        parameters = {
            "observation_size": 1,
            "action_size": 2,
            "hidden_sizes": (32,),
            "learning_rate": 1e-3,
            "gamma": 0.9,
            "batch_size": 16,
            "buffer_size": 2_000,
            "learning_starts": 32,
            "train_freq": 1,
            "gradient_steps": 1,
            "target_update_interval": 32,
            "exploration_fraction": 0.3,
            "exploration_final_eps": 0.01,
            "device": "cpu",
            "seed": 0,
        }
        parameters.update(overrides)
        return DQNAgent(**parameters)

    def test_epsilon_follows_the_configured_linear_schedule(self):
        agent = self._agent(exploration_fraction=0.25)
        agent.set_schedule(1_000, reset_timesteps=True)

        agent.env_steps = 0
        self.assertAlmostEqual(agent.epsilon, 1.0)
        agent.env_steps = 125
        self.assertAlmostEqual(agent.epsilon, 0.505)
        agent.env_steps = 250
        self.assertAlmostEqual(agent.epsilon, 0.01)
        agent.env_steps = 900
        self.assertAlmostEqual(agent.epsilon, 0.01)

    def test_deterministic_action_matches_the_greedy_q_value(self):
        agent = self._agent()
        observation = np.array([0.0], dtype=np.float32)

        expected = int(np.argmax(agent.q_values(observation)))

        self.assertEqual(agent.act(observation, deterministic=True), expected)

    def test_rejects_observations_with_the_wrong_size(self):
        agent = self._agent()

        with self.assertRaisesRegex(ValueError, "features"):
            agent.act(np.zeros(2, dtype=np.float32))

    def test_replay_buffer_wraps_and_samples_the_expected_shapes(self):
        buffer = ReplayBuffer(4, observation_size=2, action_size=3, device="cpu")
        for index in range(6):
            buffer.add(
                np.array([index, index + 1], dtype=np.float32),
                action=index % 3,
                reward=float(index),
                next_observation=np.array([index + 1, index + 2], dtype=np.float32),
                done=index % 2 == 0,
            )

        self.assertEqual(len(buffer), 4)
        observations, actions, rewards, next_observations, dones = buffer.sample(3)

        self.assertEqual(tuple(observations.shape), (3, 2))
        self.assertEqual(tuple(next_observations.shape), (3, 2))
        self.assertEqual(tuple(actions.shape), (3,))
        self.assertEqual(tuple(rewards.shape), (3,))
        self.assertEqual(tuple(dones.shape), (3,))
        self.assertTrue(bool(((actions >= 0) & (actions < 3)).all()))

    def test_agent_learns_a_tiny_bandit(self):
        agent = self._agent(learning_rate=3e-3)
        observation = np.array([0.0], dtype=np.float32)

        for _ in range(1_500):
            action = agent.act(observation)
            reward = 1.0 if action == 1 else 0.0
            agent.observe(
                observation,
                action,
                reward,
                observation,
                terminated=True,
                truncated=False,
            )

        q_values = agent.q_values(observation)
        self.assertGreater(q_values[1], q_values[0])
        self.assertEqual(agent.act(observation, deterministic=True), 1)

    def test_save_and_load_restore_the_same_policy(self):
        agent = self._agent()
        observation = np.array([0.0], dtype=np.float32)
        for _ in range(40):
            action = agent.act(observation)
            reward = 1.0 if action == 1 else 0.0
            agent.observe(
                observation,
                action,
                reward,
                observation,
                terminated=True,
                truncated=False,
            )

        expected_q_values = agent.q_values(observation)
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            agent.save(path)
            loaded = DQNAgent.load(path, device="cpu")

        np.testing.assert_allclose(
            loaded.q_values(observation), expected_q_values, rtol=1e-6, atol=1e-6
        )
        self.assertEqual(loaded.env_steps, agent.env_steps)
        self.assertEqual(loaded.gradient_updates, agent.gradient_updates)


if __name__ == "__main__":
    unittest.main()
