"""JEPA objective, regularization, optimization, and latent prediction."""

import torch
import torch.nn.functional as F

from .representation import encode_batch, ema_update, predict_next_embedding


def prediction_loss(predicted, target):
    return ((predicted - target) ** 2).mean()


def variance_loss(embeddings, gamma=1.0, eps=1e-4):
    return F.relu(gamma - torch.sqrt(embeddings.var(dim=0) + eps)).mean()


def covariance_loss(embeddings):
    batch_size, dimensions = embeddings.shape
    centered = embeddings - embeddings.mean(dim=0)
    covariance = centered.T @ centered / (batch_size - 1)
    return (covariance.square().sum() - covariance.diagonal().square().sum()) / dimensions


def vicreg_regularizer(embeddings, var_weight=1.0, cov_weight=0.04, gamma=1.0):
    return var_weight * variance_loss(embeddings, gamma) + cov_weight * covariance_loss(embeddings)


def jepa_loss(predicted, target, online_embeddings, pred_weight=1.0, var_weight=1.0, cov_weight=0.04):
    return pred_weight * prediction_loss(predicted, target) + vicreg_regularizer(online_embeddings, var_weight, cov_weight)


def collapse_metric(embeddings):
    return embeddings.std(dim=0).mean()


def jepa_training_step(batch, encoder_params, target_params, predictor_params, lr=1e-3, tau=0.99):
    online = encode_batch(batch["observations"], encoder_params)
    with torch.no_grad():
        target = encode_batch(batch["next_observations"], target_params)
    predicted = predict_next_embedding(online, batch["actions"], predictor_params)
    loss = jepa_loss(predicted, target, online)
    gradients = torch.autograd.grad(loss, list(encoder_params.values()) + list(predictor_params.values()))
    count = len(encoder_params)
    encoder = {key: (value - lr * gradient).detach().requires_grad_() for (key, value), gradient in zip(encoder_params.items(), gradients[:count])}
    predictor = {key: (value - lr * gradient).detach().requires_grad_() for (key, value), gradient in zip(predictor_params.items(), gradients[count:])}
    target_params = ema_update(target_params, encoder_params, tau) if tau > 1e-5 else encoder
    return encoder, target_params, predictor, loss.item(), collapse_metric(online).item()


def train_jepa(dataset, encoder_params, target_params, predictor_params, num_steps=50, batch_size=32, lr=1e-3, tau=0.99, seed=0):
    torch.manual_seed(seed)
    observations, actions = dataset["observations"], dataset["actions"]
    next_observations = dataset.get("next_observations", observations[1:])
    history = []
    for _ in range(num_steps):
        indices = torch.randint(0, len(observations), (batch_size,))
        batch = {"observations": observations[indices], "actions": actions[indices], "next_observations": next_observations[indices]}
        encoder_params, target_params, predictor_params, loss, collapse = jepa_training_step(batch, encoder_params, target_params, predictor_params, lr, tau)
        history.append({"loss": loss, "collapse": collapse})
    return encoder_params, target_params, predictor_params, history


def rollout_latent_dynamics(initial_embedding, actions, predictor_params):
    batched = initial_embedding.dim() == 2
    latent = initial_embedding if batched else initial_embedding.unsqueeze(0)
    action_batch = actions if actions.dim() == 2 else actions.unsqueeze(0).expand(latent.shape[0], -1)
    trajectory = [latent]
    for step in range(action_batch.shape[1]):
        latent = predict_next_embedding(latent, action_batch[:, step], predictor_params)
        trajectory.append(latent)
    result = torch.stack(trajectory)
    return result if batched else result.squeeze(1)


def multi_step_prediction_error(dataset, encoder_params, target_params, predictor_params, horizon=5, num_samples=32):
    with torch.no_grad():
        observations, actions, next_observations = dataset["observations"], dataset["actions"], dataset["next_observations"]
        count = min(num_samples, len(observations) - horizon + 1)
        initial = encode_batch(observations[:count], encoder_params)
        sequences = torch.stack([actions[index:index + horizon] for index in range(count)])
        predicted = rollout_latent_dynamics(initial, sequences, predictor_params)[1:]
        future = torch.stack([next_observations[index:index + horizon] for index in range(count)]).flatten(0, 1)
        target = encode_batch(future, target_params).view(count, horizon, -1).transpose(0, 1)
        return (predicted - target).square().mean().item()
