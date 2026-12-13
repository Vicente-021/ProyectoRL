"""Compact PyTorch DQN agent for the Nether Fortress task.

The implementation is deliberately small and self-contained so it can be
compared against Stable-Baselines3 with the same observations, actions and
reward wrappers. It provides the parts needed for the course comparison:
replay buffer, target network, epsilon-greedy exploration, Huber loss,
gradient clipping, checkpoints and resumable training.

The agent does not know anything about Minecraft. Callers pass the observation
and action sizes exposed by the Gymnasium environment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CHECKPOINT_FORMAT = "fortress_rl.dqn.v1"


def resolve_device(device: str) -> str:
    """Return a concrete torch device string for the requested option."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA no está disponible en este equipo")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Dispositivo no soportado: {device}")
    return device


class QNetwork(nn.Module):
    """Multi-layer perceptron that maps observations to action values."""

    def __init__(
        self,
        observation_size: int,
        action_size: int,
        hidden_sizes: Sequence[int] = (256, 256),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous_size = observation_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(previous_size, int(hidden_size)))
            layers.append(nn.ReLU())
            previous_size = int(hidden_size)
        layers.append(nn.Linear(previous_size, action_size))
        self.layers = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.layers(observations)


class ReplayBuffer:
    """Fixed-capacity replay buffer storing float32 observations."""

    def __init__(
        self,
        capacity: int,
        observation_size: int,
        action_size: int,
        *,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if observation_size < 1 or action_size < 1:
            raise ValueError("observation and action sizes must be positive")
        self.capacity = int(capacity)
        self.observation_size = int(observation_size)
        self.action_size = int(action_size)
        self.device = torch.device(device)
        self.observations = np.empty(
            (self.capacity, self.observation_size), dtype=np.float32
        )
        self.next_observations = np.empty(
            (self.capacity, self.observation_size), dtype=np.float32
        )
        self.actions = np.empty((self.capacity,), dtype=np.int64)
        self.rewards = np.empty((self.capacity,), dtype=np.float32)
        self.dones = np.empty((self.capacity,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.position = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        observation = np.asarray(observation, dtype=np.float32).reshape(-1)
        next_observation = np.asarray(
            next_observation, dtype=np.float32
        ).reshape(-1)
        if observation.shape != (self.observation_size,):
            raise ValueError(
                f"observation must have {self.observation_size} features; "
                f"got {observation.shape[0]}"
            )
        if next_observation.shape != (self.observation_size,):
            raise ValueError(
                f"next observation must have {self.observation_size} features; "
                f"got {next_observation.shape[0]}"
            )
        if not 0 <= int(action) < self.action_size:
            raise ValueError(f"action {action} is outside the action space")

        index = self.position
        self.observations[index] = observation
        self.next_observations[index] = next_observation
        self.actions[index] = int(action)
        self.rewards[index] = float(reward)
        self.dones[index] = float(bool(done))
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        indices = self.rng.integers(0, self.size, size=batch_size)
        observations = torch.as_tensor(
            self.observations[indices], dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            self.actions[indices], dtype=torch.long, device=self.device
        )
        rewards = torch.as_tensor(
            self.rewards[indices], dtype=torch.float32, device=self.device
        )
        next_observations = torch.as_tensor(
            self.next_observations[indices],
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.as_tensor(
            self.dones[indices], dtype=torch.float32, device=self.device
        )
        return observations, actions, rewards, next_observations, dones


class DQNAgent:
    """Minimal off-policy DQN with a hard-updated target network."""

    def __init__(
        self,
        observation_size: int,
        action_size: int,
        *,
        hidden_sizes: Sequence[int] = (256, 256),
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        batch_size: int = 64,
        buffer_size: int = 50_000,
        learning_starts: int = 1_000,
        train_freq: int = 4,
        gradient_steps: int = 1,
        target_update_interval: int = 1_000,
        exploration_fraction: float = 0.5,
        exploration_final_eps: float = 0.05,
        max_grad_norm: float = 10.0,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        if observation_size < 1 or action_size < 1:
            raise ValueError("observation and action sizes must be positive")
        if not hidden_sizes or any(int(size) < 1 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integers")
        if learning_rate <= 0 or not np.isfinite(learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
        if batch_size < 1 or buffer_size < batch_size:
            raise ValueError("buffer_size must be >= batch_size >= 1")
        if learning_starts < 0:
            raise ValueError("learning_starts cannot be negative")
        if train_freq < 1 or gradient_steps < 1:
            raise ValueError("train_freq and gradient_steps must be positive")
        if target_update_interval < 1:
            raise ValueError("target_update_interval must be positive")
        if not 0.0 < exploration_fraction <= 1.0:
            raise ValueError("exploration_fraction must be in (0, 1]")
        if not 0.0 <= exploration_final_eps <= 1.0:
            raise ValueError("exploration_final_eps must be in [0, 1]")
        if max_grad_norm < 0 or not np.isfinite(max_grad_norm):
            raise ValueError("max_grad_norm must be finite and non-negative")

        self.observation_size = int(observation_size)
        self.action_size = int(action_size)
        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.buffer_size = int(buffer_size)
        self.learning_starts = int(learning_starts)
        self.train_freq = int(train_freq)
        self.gradient_steps = int(gradient_steps)
        self.target_update_interval = int(target_update_interval)
        self.exploration_fraction = float(exploration_fraction)
        self.exploration_final_eps = float(exploration_final_eps)
        self.max_grad_norm = float(max_grad_norm)
        self.device = torch.device(device)
        self.seed = int(seed)

        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.buffer = ReplayBuffer(
            self.buffer_size,
            self.observation_size,
            self.action_size,
            device=self.device,
            seed=self.seed + 1,
        )
        self.model = QNetwork(
            self.observation_size, self.action_size, self.hidden_sizes
        ).to(self.device)
        self.target_model = QNetwork(
            self.observation_size, self.action_size, self.hidden_sizes
        ).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate
        )

        # Progress is kept separately from the replay buffer so a curriculum
        # stage can restart the epsilon schedule without discarding the network.
        self.env_steps = 0
        self.gradient_updates = 0
        self.schedule_total = 0
        self.last_loss: float | None = None

    def config(self) -> dict[str, Any]:
        """Hyperparameters needed to reconstruct this agent."""
        return {
            "observation_size": self.observation_size,
            "action_size": self.action_size,
            "hidden_sizes": self.hidden_sizes,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "batch_size": self.batch_size,
            "buffer_size": self.buffer_size,
            "learning_starts": self.learning_starts,
            "train_freq": self.train_freq,
            "gradient_steps": self.gradient_steps,
            "target_update_interval": self.target_update_interval,
            "exploration_fraction": self.exploration_fraction,
            "exploration_final_eps": self.exploration_final_eps,
            "max_grad_norm": self.max_grad_norm,
            "device": str(self.device),
            "seed": self.seed,
        }

    @property
    def epsilon(self) -> float:
        """Current epsilon following a linear schedule over the configured run."""
        if self.schedule_total <= 0:
            return self.exploration_final_eps
        denominator = self.exploration_fraction * self.schedule_total
        if denominator <= 0:
            return self.exploration_final_eps
        progress = min(1.0, self.env_steps / denominator)
        return 1.0 + progress * (self.exploration_final_eps - 1.0)

    def set_schedule(self, total_timesteps: int, *, reset_timesteps: bool = False):
        """Configure the epsilon schedule for this run or curriculum stage."""
        if total_timesteps < 1:
            raise ValueError("total_timesteps must be positive")
        self.schedule_total = int(total_timesteps)
        if reset_timesteps:
            self.env_steps = 0

    def _observation_tensor(self, observation: np.ndarray) -> torch.Tensor:
        array = np.asarray(observation, dtype=np.float32).reshape(-1)
        if array.shape != (self.observation_size,):
            raise ValueError(
                f"observation must have {self.observation_size} features; "
                f"got {array.shape[0]}"
            )
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def q_values(self, observation: np.ndarray) -> np.ndarray:
        """Return Q-values for a single observation as a NumPy array."""
        with torch.no_grad():
            values = self.model(
                self._observation_tensor(observation).unsqueeze(0)
            )
        return values.squeeze(0).cpu().numpy()

    def act(self, observation: np.ndarray, *, deterministic: bool = False) -> int:
        """Select an action with epsilon-greedy or greedy behaviour."""
        observation_tensor = self._observation_tensor(observation)
        if not deterministic:
            if self.env_steps < self.learning_starts:
                return int(self.rng.integers(self.action_size))
            if self.rng.random() < self.epsilon:
                return int(self.rng.integers(self.action_size))
        with torch.no_grad():
            values = self.model(observation_tensor.unsqueeze(0))
        return int(values.argmax(dim=1).item())

    def observe(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        *,
        terminated: bool,
        truncated: bool,
    ) -> None:
        """Store one transition and run the configured optimization steps.

        ``terminated`` masks the target Q-value. ``truncated`` ends the episode
        for the caller but keeps bootstrapping, which is the usual treatment for
        time limits.
        """
        del truncated  # The caller resets the environment; only terminal masks.
        self.buffer.add(
            observation,
            action,
            reward,
            next_observation,
            done=bool(terminated),
        )
        self.env_steps += 1
        if self.env_steps < self.learning_starts:
            return
        if self.env_steps % self.train_freq != 0:
            return
        for _ in range(self.gradient_steps):
            self.optimize()

    def optimize(self) -> float | None:
        """Run one gradient update; return the loss value when it happened."""
        if len(self.buffer) < self.batch_size:
            return None
        (
            observations,
            actions,
            rewards,
            next_observations,
            dones,
        ) = self.buffer.sample(self.batch_size)

        q_values = self.model(observations).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)
        with torch.no_grad():
            next_q_values = self.target_model(next_observations).max(dim=1).values
            targets = rewards + self.gamma * (1.0 - dones) * next_q_values

        loss = F.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm
            )
        self.optimizer.step()

        self.gradient_updates += 1
        if self.gradient_updates % self.target_update_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        self.last_loss = float(loss.detach().cpu())
        return self.last_loss

    def save(self, path: str | Path) -> Path:
        """Save model, optimizer and exploration state to a .pt checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": CHECKPOINT_FORMAT,
                "config": self.config(),
                "model": self.model.state_dict(),
                "target_model": self.target_model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "env_steps": self.env_steps,
                "gradient_updates": self.gradient_updates,
                "schedule_total": self.schedule_total,
                "rng_state": self.rng.bit_generator.state,
                "buffer_rng_state": self.buffer.rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
            },
            path,
        )
        return path

    @classmethod
    def load(
        cls, path: str | Path, *, device: str | None = None
    ) -> "DQNAgent":
        """Load a checkpoint created by :meth:`save`."""
        path = Path(path)
        try:
            checkpoint = torch.load(
                path, map_location="cpu", weights_only=False
            )
        except TypeError:  # Older PyTorch without the weights_only argument.
            checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(
                f"{path} no es un checkpoint del DQN propio "
                f"(se esperaba {CHECKPOINT_FORMAT}). Los .zip de SB3 no sirven aquí."
            )

        config = dict(checkpoint["config"])
        saved_device = config.pop("device", "cpu")
        agent = cls(device=device or saved_device, **config)
        agent.model.load_state_dict(checkpoint["model"])
        agent.target_model.load_state_dict(checkpoint["target_model"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.env_steps = int(checkpoint.get("env_steps", 0))
        agent.gradient_updates = int(checkpoint.get("gradient_updates", 0))
        agent.schedule_total = int(checkpoint.get("schedule_total", 0))
        if "rng_state" in checkpoint:
            agent.rng.bit_generator.state = checkpoint["rng_state"]
        if "buffer_rng_state" in checkpoint:
            agent.buffer.rng.bit_generator.state = checkpoint["buffer_rng_state"]
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        return agent
