"""Grid-world state, observations, and transition dataset generation."""

import numpy as np
import torch


def init_env_state(room_size: int = 8, seed: int | None = None) -> torch.Tensor:
    if seed is not None:
        torch.manual_seed(seed)
    return torch.randint(0, room_size, (2,), dtype=torch.float32)


def apply_action(state: torch.Tensor, action: int, room_size: int = 8) -> torch.Tensor:
    assert len(state) == 2, "Invalid state input"
    assert action in range(4), "Invalid action"
    moves = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
    next_state = state + torch.tensor(moves[action], dtype=state.dtype)
    return torch.clamp(next_state, min=0, max=room_size - 1)


def render_observation(state: torch.Tensor, room_size: int = 8) -> torch.Tensor:
    x, y = int(state[0].item()), int(state[1].item())
    observation = torch.zeros(1, room_size, room_size, dtype=torch.float32)
    observation[0, y, x] = 1.0
    return observation


def env_reset(room_size: int = 8, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    state = init_env_state(room_size, seed)
    return state, render_observation(state, room_size)


def env_step(state: torch.Tensor, action: int, room_size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    next_state = apply_action(state, action, room_size)
    return next_state, render_observation(next_state, room_size)


def collect_random_transitions(num_transitions: int, room_size: int = 8, seed: int = 0) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    state, observation = env_reset(room_size, seed)
    observations, states, actions, next_states, next_observations = [], [], [], [], []

    for _ in range(num_transitions):
        action = int(np.random.randint(0, 4))
        next_state, next_observation = env_step(state, action, room_size)
        observations.append(observation)
        states.append(state)
        actions.append(action)
        next_states.append(next_state)
        next_observations.append(next_observation)
        state, observation = next_state, next_observation

    empty_observations = (0, 1, room_size, room_size)
    return {
        "actions": torch.tensor(actions, dtype=torch.long),
        "observations": torch.stack(observations).float() if observations else torch.empty(empty_observations),
        "next_observations": torch.stack(next_observations).float() if next_observations else torch.empty(empty_observations),
        "states": torch.stack(states).float() if states else torch.empty((0, 2)),
        "next_states": torch.stack(next_states).float() if next_states else torch.empty((0, 2)),
    }


def build_transition_dataset(num_transitions: int = 512, room_size: int = 8, seed: int = 0) -> dict:
    return collect_random_transitions(num_transitions, room_size, seed)
