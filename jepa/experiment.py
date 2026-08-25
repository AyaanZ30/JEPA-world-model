"""End-to-end experiment orchestration."""

import torch

from .environment import build_transition_dataset
from .planning import evaluate_planner, probe_state_recovery
from .representation import init_encoder_params, init_predictor_params, init_target_encoder
from .training import train_jepa


def jepa_world_model_experiment(room_size, agent_size, embed_dim, n_train_transitions, n_epochs, batch_size, n_probe_samples, n_eval_episodes, max_steps, n_sequences, horizon):
    dataset = build_transition_dataset(n_train_transitions, room_size)
    encoder = init_encoder_params(room_size=room_size, latent_dim=embed_dim, seed=0)
    target = init_target_encoder(encoder)
    predictor = init_predictor_params(latent_dim=embed_dim, action_dim=4, hidden_dim=64, seed=0)
    encoder, target, predictor, history = train_jepa(dataset, encoder, target, predictor, n_epochs, batch_size, 1e-3, 0.99, 0)
    probe_dataset = {key: value[:n_probe_samples] for key, value in dataset.items()}
    probe = probe_state_recovery(probe_dataset, encoder, num_probe_steps=100)
    state_variance = torch.var(probe_dataset["states"].float(), dim=0, unbiased=False).mean().item()
    planning = evaluate_planner(encoder, predictor, room_size, agent_size, n_eval_episodes, max_steps, n_sequences, horizon, 4)
    return {
        "train_losses": [step["loss"] for step in history],
        "collapse_metrics": [step["collapse"] for step in history],
        "probe_r2": float(1.0 - probe["mse"] / (state_variance + 1e-8)),
        "success_rate": planning["success_rate"],
        "mean_steps": float(planning["mean_steps"]),
    }
