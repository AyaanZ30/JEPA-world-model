"""Latent-space random-shooting MPC and planner evaluation."""

import numpy as np
import torch

from .environment import env_reset, env_step
from .representation import encode_batch
from .training import rollout_latent_dynamics


def init_linear_probe(latent_dim: int = 32, state_dim: int = 2, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    return {"w": torch.randn(state_dim, latent_dim) * 0.01, "b": torch.zeros(state_dim)}


def train_linear_probe(embeddings: torch.Tensor, states: torch.Tensor, probe_params: dict, num_steps: int = 100, lr: float = 1e-2) -> dict:
    weights = probe_params["w"].clone().detach().requires_grad_(True)
    bias = probe_params["b"].clone().detach().requires_grad_(True)
    for _ in range(num_steps):
        loss = ((embeddings @ weights + bias - states) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            weights -= lr * weights.grad
            bias -= lr * bias.grad
            weights.grad = None
            bias.grad = None
    return {"w": weights.detach(), "b": bias.detach()}


def probe_state_recovery(dataset: dict, encoder_params: dict, probe_params: dict | None = None, num_probe_steps: int = 100) -> dict:
    embeddings = encode_batch(dataset["observations"], encoder_params).detach()
    probe = probe_params or init_linear_probe(embeddings.shape[-1], dataset["states"].shape[-1])
    trained = train_linear_probe(embeddings, dataset["states"], {"w": probe["w"].T, "b": probe["b"]}, num_probe_steps)
    final = {"w": trained["w"].T, "b": trained["b"]}
    with torch.no_grad():
        predictions = embeddings @ final["w"].T + final["b"]
        error = predictions - dataset["states"]
    return {"mse": error.square().mean().item(), "mean_abs_error": error.abs().mean().item(), "probe_params": final}


def encode_goal(goal_state: torch.Tensor, encoder_params: dict, room_size: int = 8) -> torch.Tensor:
    observation = torch.zeros(1, 1, room_size, room_size)
    observation[0, 0, int(goal_state[1]), int(goal_state[0])] = 1.0
    return encode_batch(observation, encoder_params).squeeze(0)


def latent_cost(latents: torch.Tensor, goal_embedding: torch.Tensor) -> torch.Tensor:
    return (latents - goal_embedding).square().sum(dim=-1)


def sample_action_sequences(n_sequences: int, horizon: int, n_actions: int) -> torch.Tensor:
    return torch.randint(n_actions, (n_sequences, horizon))


def score_action_sequences(start_embedding: torch.Tensor, action_sequences: torch.Tensor, goal_embedding: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    starts = start_embedding.unsqueeze(0).expand(action_sequences.shape[0], -1)
    trajectory = rollout_latent_dynamics(starts, action_sequences, predictor_params)
    return latent_cost(trajectory[1:], goal_embedding).sum(dim=0)


def select_best_plan(action_sequences: torch.Tensor, costs: torch.Tensor) -> torch.Tensor:
    return action_sequences[torch.argmin(costs)]


def mpc_step(start_embedding: torch.Tensor, goal_embedding: torch.Tensor, predictor_params: dict, n_sequences: int, horizon: int, n_actions: int) -> int:
    sequences = sample_action_sequences(n_sequences, horizon, n_actions)
    return int(select_best_plan(sequences, score_action_sequences(start_embedding, sequences, goal_embedding, predictor_params))[0])


def run_mpc_episode(encoder_params: dict, predictor_params: dict, goal_pos, room_size: int, agent_size: int, max_steps: int, n_sequences: int, horizon: int, n_actions: int) -> dict:
    state, observation = env_reset(room_size)
    goal = torch.as_tensor(goal_pos, dtype=torch.float32)
    goal_embedding = encode_goal(goal, encoder_params, room_size)
    trajectory = [(float(state[0]), float(state[1]))]
    for _ in range(max_steps):
        embedding = encode_batch(observation.unsqueeze(0), encoder_params).squeeze(0)
        action = mpc_step(embedding, goal_embedding, predictor_params, n_sequences, horizon, n_actions)
        state, observation = env_step(state, action, room_size)
        trajectory.append((float(state[0]), float(state[1])))
        if torch.equal(state, goal):
            break
    final_state = torch.tensor(trajectory[-1])
    return {"success": bool(torch.equal(final_state, goal)), "steps": len(trajectory) - 1, "trajectory": trajectory, "final_distance": torch.linalg.vector_norm(final_state - goal).item()}


def evaluate_planner(encoder_params, predictor_params, room_size, agent_size, n_episodes, max_steps, n_sequences, horizon, n_actions):
    results = [run_mpc_episode(encoder_params, predictor_params, torch.randint(0, room_size, (2,)).float(), room_size, agent_size, max_steps, n_sequences, horizon, n_actions) for _ in range(n_episodes)]
    return {"success_rate": float(np.mean([result["success"] for result in results])), "mean_steps": int(np.mean([result["steps"] for result in results])), "mean_final_distance": float(np.mean([result["final_distance"] for result in results]))}
