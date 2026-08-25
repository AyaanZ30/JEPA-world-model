"""Online/target encoders and action-conditioned latent predictor."""

import torch
import torch.nn.functional as F


def init_encoder_params(obs_channels: int = 1, room_size: int = 8, latent_dim: int = 32, seed: int = 0) -> dict:
    torch.manual_seed(seed)

    def weights(shape):
        return (torch.randn(shape) * 0.1).requires_grad_()

    flattened_dim = 32 * (room_size // 2) * (room_size // 2)
    return {
        "conv1_w": weights((16, obs_channels, 3, 3)),
        "conv1_b": torch.zeros(16).requires_grad_(),
        "conv2_w": weights((32, 16, 3, 3)),
        "conv2_b": torch.zeros(32).requires_grad_(),
        "fc_w": weights((latent_dim, flattened_dim)),
        "fc_b": torch.zeros(latent_dim).requires_grad_(),
    }


def encoder_forward(observations: torch.Tensor, encoder_params: dict) -> torch.Tensor:
    x = F.relu(F.conv2d(observations, encoder_params["conv1_w"], encoder_params["conv1_b"], padding=1))
    x = F.relu(F.conv2d(x, encoder_params["conv2_w"], encoder_params["conv2_b"], stride=2, padding=1))
    return F.linear(torch.flatten(x, start_dim=1), encoder_params["fc_w"], encoder_params["fc_b"])


def encode_batch(observations: torch.Tensor, encoder_params: dict) -> torch.Tensor:
    return encoder_forward(observations, encoder_params)


def init_target_encoder(encoder_params: dict) -> dict:
    return {key: value.detach().clone() for key, value in encoder_params.items()}


def ema_update(target_params: dict, encoder_params: dict, tau: float = 0.99) -> dict:
    if set(target_params) != set(encoder_params):
        return {}
    return {key: tau * target_params[key] + (1 - tau) * encoder_params[key] for key in target_params}


def init_predictor_params(latent_dim: int = 32, action_dim: int = 4, hidden_dim: int = 64, seed: int = 0) -> dict:
    torch.manual_seed(seed)

    def weights(shape):
        return (torch.randn(shape) * 2e-2).requires_grad_()

    return {
        "action_embed_w": weights((action_dim, latent_dim)),
        "fc1_w": weights((hidden_dim, 2 * latent_dim)),
        "fc1_b": torch.zeros(hidden_dim).requires_grad_(),
        "fc2_w": weights((latent_dim, hidden_dim)),
        "fc2_b": torch.zeros(latent_dim).requires_grad_(),
    }


def embed_action(actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    return predictor_params["action_embed_w"][actions]


def predictor_forward(embeddings: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    inputs = torch.cat([embeddings, embed_action(actions, predictor_params)], dim=1)
    hidden = F.relu(F.linear(inputs, predictor_params["fc1_w"], predictor_params["fc1_b"]))
    return F.linear(hidden, predictor_params["fc2_w"], predictor_params["fc2_b"])


def predict_next_embedding(embeddings: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    return predictor_forward(embeddings, actions, predictor_params)
