"""
JEPA World Model from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - init_env_state
import torch 

def init_env_state(room_size: int = 8, seed: int | None = None) -> torch.Tensor:
	if seed is not None:
		torch.manual_seed(seed)
	return torch.tensor(torch.randint(0, room_size, (2,)), dtype = torch.float32)

# Step 2 - apply_action
def apply_action(state: torch.Tensor, action: int, room_size: int = 8) -> torch.Tensor:
    # TODO: Apply a discrete action to the agent state with wall clamping.
    assert len(state) == 2, "Invalid state input"
    assert action in range(4), "Invalid action"
    next_state = state.clone()
    moves = {0: torch.tensor([0, -1]), 1: torch.tensor([0, 1]), 2: torch.tensor([-1, 0]), 3: torch.tensor([1, 0])}
    next_state += moves[action]
    next_state = torch.clamp(next_state, min=0, max=room_size-1)
    return next_state

# Step 3 - render_observation
def render_observation(state: torch.Tensor, room_size: int = 8) -> torch.Tensor:
    # TODO: Render a (1, room_size, room_size) float32 obs with agent pixel 1.0...
	x,y = int(state[0].item()), int(state[1].item()) 
	observation = torch.zeros(1, room_size, room_size, dtype=torch.float32)	
	observation[0, y, x] = 1.0
	return observation

# Step 4 - env_reset
def env_reset(room_size: int = 8, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: Reset the environment by sampling a new state and its observation.
	if seed is not None:
		torch.manual_seed(seed)
	state = torch.randint(0, room_size, (2,), dtype=torch.float32)
	obs = torch.zeros(1, room_size, room_size, dtype=torch.float32)
	y, x = int(state[1].item()), int(state[0].item())
	obs[0, y, x] = 1.0
	return (state, obs)

# Step 5 - env_step
def env_step(state: torch.Tensor, action: int, room_size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: Advance the env by one action; return (next_state, next_observation).
	next_state = state.clone()
	moves = {0:torch.tensor([0,-1]), 1:torch.tensor([0, 1]), 2:torch.tensor([-1, 0]), 3:torch.tensor([1, 0])}
	next_state += moves[action]
	next_state = torch.clamp(next_state, min=0, max=room_size-1)
	obs = torch.zeros(1, room_size, room_size, dtype=torch.float32)
	y, x = int(next_state[1].item()), int(next_state[0].item())
	obs[0, y, x] = 1.0
	return (next_state, obs)

# Step 6 - collect_random_transitions
import numpy as np 
import torch 

def collect_random_transitions(num_transitions: int, room_size: int = 8, seed: int = 0) -> dict:
    # obs : (N, 1, H, W) => render room before taking action [o_t]
    # actions : (N,) => (long) action value chosen at randon {0,1,2,3} [a_t]
    # states : (N, 2) => position (x, y) before taking action [s_t]
    # next_states : (N, 2) => position (x, y) after taking action [s_(t+1)]
    # next_obs : (N, 1, H, W) => render room after taking action [o_(t+1)]
    np.random.seed(seed)
    torch.manual_seed(seed)
    obs_list, state_list, action_list, next_state_list, next_obs_list = [], [], [], [], []
    N = num_transitions

    state, obs = env_reset(room_size, seed)
    for _ in range(N):
        action = np.random.randint(0, 4)    # select an action from {0,1,2,3}
        next_state, next_obs = env_step(state, action, room_size)

        obs_list.append(obs); state_list.append(state); action_list.append(action);
        next_state_list.append(next_state); next_obs_list.append(next_obs);

        state = next_state 
        obs = next_obs
    
    return {
        'actions': torch.tensor(action_list, dtype=torch.long),
        'next_observations': torch.stack(next_obs_list).to(torch.float32) if N > 0 else torch.empty((0, 1, room_size, room_size), dtype=torch.float32),
        'next_states': torch.stack(next_state_list).to(torch.float32) if N > 0 else torch.empty((0, 2), dtype=torch.float32), 
        'observations': torch.stack(obs_list).to(torch.float32) if N > 0 else torch.empty((0, 1, room_size, room_size), dtype=torch.float32), 
        'states': torch.stack(state_list).to(torch.float32) if N > 0 else torch.empty((0, 2), dtype=torch.float32)
    }

# Step 7 - build_transition_dataset
def build_transition_dataset(num_transitions: int = 512, room_size: int = 8, seed: int = 0) -> dict:
    # TODO: Build a JEPA training-ready transition dataset by collecting random transitions...
    transitions = collect_random_transitions(num_transitions, room_size, seed)
    return {
        'actions' : transitions['actions'], 
        'observations' : transitions['observations'], 
        'states' : transitions['states'], 
        'next_states' : transitions['next_states'], 
        'next_observations' : transitions['next_observations']
    }

# Step 8 - init_encoder_params
def init_encoder_params(obs_channels: int = 1, room_size: int = 8, latent_dim: int = 32, seed: int = 0) -> dict:
    # TODO: Initialize parameters of a small CNN encoder that maps pixel observations to latent embeddings.
    torch.manual_seed(seed)
    
    def normal_weights(shape):
        return torch.randn(shape) * 0.1
    
    h_out, w_out = room_size // 2, room_size // 2
    flattened_dim = 32 * h_out * w_out 

    params = {
        'conv1_w' : normal_weights((16, obs_channels, 3, 3)).requires_grad_(),
        'conv1_b' : torch.zeros(16).requires_grad_(),
        'conv2_w' : normal_weights((32, 16, 3, 3)).requires_grad_(),
        'conv2_b' : torch.zeros(32).requires_grad_(),
        'fc_w' : normal_weights((latent_dim, (32 * h_out * w_out))).requires_grad_(),
        'fc_b' : torch.zeros((latent_dim)).requires_grad_()
    }
    
    return params

# Step 9 - encoder_forward
import torch.nn as nn 
import torch.nn.functional as F

def encoder_forward(obs: torch.Tensor, encoder_params: dict) -> torch.Tensor:        
    conv1_w = encoder_params['conv1_w']; conv1_b = encoder_params['conv1_b'] 
    conv2_w = encoder_params['conv2_w']; conv2_b = encoder_params['conv2_b']
    fc_w = encoder_params['fc_w']; fc_b = encoder_params['fc_b'] 

    # (B,C,H,W) => flatten(dim=1) => (B, C*H*W) => (B, features)
    x = F.conv2d(obs, weight=conv1_w, bias=conv1_b, stride=1, padding=1)
    x = F.relu(x)
    x = F.conv2d(x, weight=conv2_w, bias=conv2_b, stride=2, padding=1)
    x = F.relu(x)

    x = torch.flatten(x, start_dim = 1) # (B, features)
    return F.linear(x, weight=fc_w, bias=fc_b)

# Step 10 - init_target_encoder
import numpy as np 

def init_target_encoder(encoder_params: dict) -> dict:
    # TODO: Create the EMA target encoder by deep-copying the online encoder params.
    if not encoder_params:
        return {}
    return {
        'conv1_w' : (encoder_params['conv1_w']).clone().detach(),
        'conv1_b' : (encoder_params['conv1_b']).clone().detach(),
        'conv2_w' : (encoder_params['conv2_w']).clone().detach(),
        'conv2_b' : (encoder_params['conv2_b']).clone().detach() ,
        'fc_w' : (encoder_params['fc_w']).clone().detach() ,
        'fc_b' : (encoder_params['fc_b']).clone().detach() ,
    }

# Step 11 - ema_update
def ema_update(target_params: dict, encoder_params: dict, tau: float = 0.99) -> dict:
    # TODO: Refresh target encoder params via EMA of the online encoder.
    result = {}
    for key in target_params.keys():
        if key not in encoder_params.keys():
            return {}
        
        result[key] = (tau * target_params[key]) + ((1-tau) * encoder_params[key])
    
    return result

# Step 12 - encode_batch
def encode_batch(obs: torch.Tensor, encoder_params: dict) -> torch.Tensor:
    # obs shape => (B, C, H, W) & result should be => (B, latent_dim)
    return encoder_forward(obs, encoder_params)

# Step 13 - init_predictor_params
def init_predictor_params(latent_dim: int = 32, action_dim: int = 4, hidden_dim: int = 64, seed: int = 0) -> dict:
    # TODO: Initialize and return a dict of MLP predictor parameters.
    torch.manual_seed(seed)
    def sample_weights(input):
        return torch.randn(input) * 2e-2
    return {
        'action_embed_w' : sample_weights((action_dim, latent_dim)).requires_grad_() ,
        'fc1_w' : sample_weights((hidden_dim, 2*latent_dim)).requires_grad_(),
        'fc1_b' : torch.zeros((hidden_dim)).requires_grad_(),
        'fc2_w' : sample_weights((latent_dim, hidden_dim)).requires_grad_(),
        'fc2_b' : torch.zeros(latent_dim).requires_grad_()
    }

# Step 14 - embed_action
def embed_action(actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # actions : (B, ) => [0, 2, 3, 1, 0, 0...]
    # action_embed_w  => (action_dim, emb_dim)
    action_embedding_table = predictor_params['action_embed_w']
    return action_embedding_table[actions]

# Step 15 - predictor_forward
import torch.nn.functional as F 

def predictor_forward(embeddings: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # embeddings => (B, latent_dim), actions => (B,)
    fc1_w = predictor_params['fc1_w']
    fc1_b = predictor_params['fc1_b']
    fc2_w = predictor_params['fc2_w']
    fc2_b = predictor_params['fc2_b']

    # action_embedding => (B, emb_dim)
    action_embeddings = embed_action(actions, predictor_params)

    # conc_input => (B, emb_dim + latent_dim)
    conc_input = torch.concat([embeddings, action_embeddings], axis = 1)

    x = F.linear(conc_input, weight=fc1_w, bias=fc1_b)
    x = F.relu(x)
    x = F.linear(x, weight=fc2_w, bias=fc2_b)
    return x

# Step 16 - predict_next_embedding
def predict_next_embedding(embeddings: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # TODO: Predict the next latent embedding given current embeddings and actions...
    return predictor_forward(embeddings, actions, predictor_params)

# Step 17 - prediction_loss
def prediction_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # TODO: Compute the JEPA prediction loss as mean squared error...
    return torch.mean(torch.square(predicted - target))

# Step 18 - variance_loss
import torch.nn.functional as F 

def variance_loss(embeddings: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    # embeddings : (B, D)

    # (dim=0)-> batch axis (vertical): Looking down a single column measures how much Feature 1 changes from image to image. If the variance along dim=0 is 0, Feature 1 has collapsed.
    # (dim=1)-> feature axis (horizontal) : hpw much the features inside a single image differ from each other 
    # we need to calculate variance across all samples in a batch, hence dim 0
    var = embeddings.var(dim=0)
    std = torch.sqrt(var + eps)
    return torch.mean(F.relu(gamma - std))

# Step 19 - covariance_loss
def covariance_loss(embeddings: torch.Tensor) -> torch.Tensor:
    # TODO: Implement `covariance_loss` to compute the VICReg covariance regularization from embeddings.
    B, D = embeddings.shape 
    per_dim_mean = torch.mean(embeddings, dim=0)

    # center column of that feature by subracting mean from every col value
    features_centered = embeddings - per_dim_mean    
    cov_matrix = C = (features_centered.T @ features_centered) / (B-1)

    cov_loss = 0.0
    total_squared_sum = torch.square(C).sum()
    diag_sqaured_sum = torch.square(C.diagonal()).sum()

    cov_loss = (total_squared_sum - diag_sqaured_sum) / D 
    return cov_loss

# Step 20 - vicreg_regularizer
def vicreg_regularizer(embeddings: torch.Tensor, var_weight: float = 1.0, cov_weight: float = 0.04, gamma: float = 1.0) -> torch.Tensor:
    # TODO: Combine variance and covariance terms into the VICReg regularizer...
    return (var_weight * variance_loss(embeddings, gamma)) + (cov_weight * covariance_loss(embeddings))

# Step 21 - jepa_loss
def jepa_loss(predicted: torch.Tensor, target: torch.Tensor, online_embeddings: torch.Tensor, pred_weight: float = 1.0, var_weight: float = 1.0, cov_weight: float = 0.04) -> torch.Tensor:
    # TODO: Compose the full JEPA objective from prediction and VICReg terms...
    return (pred_weight * prediction_loss(predicted, target)) + vicreg_regularizer(online_embeddings, var_weight, cov_weight)

# Step 22 - collapse_metric
def collapse_metric(embeddings: torch.Tensor) -> torch.Tensor:
    # TODO: Measure collapse as the mean of per-dimension batch stds
    return torch.mean(torch.std(embeddings, dim=0))

# Step 23 - jepa_training_step
def jepa_training_step(batch: dict, encoder_params: dict, target_params: dict, predictor_params: dict, lr: float = 1e-3, tau: float = 0.99) -> tuple[dict, dict, dict, float, float]:
    # batch -> {obs:(B, C, H, W), actions:(B,), next_obs:(B, C, H, W)}
    obs, actions, next_obs = batch['observations'], batch['actions'], batch['next_observations']

    obs_latent = encode_batch(obs, encoder_params)    # z_t <- s_t

    with torch.no_grad():
        target_latent = encode_batch(next_obs, target_params).requires_grad_(False)   # z_(t+1) <- s_(t+1) 
    
    predicted_latent = predict_next_embedding(obs_latent, actions, predictor_params)   # z_bar_(t+1)
    
    loss = jepa_loss(predicted_latent, target_latent, obs_latent)
    collapse = collapse_metric(obs_latent)

    # compute dynamic comp graph wrt encoder & predictor parameters 
    # in order to compute gradients => seperate gradients after total computation done
    trainable_params = list((encoder_params.values())) + list((predictor_params.values()))
    gradients = torch.autograd.grad(loss, trainable_params)

    encoder_grads = gradients[:len(encoder_params)]
    predictor_grads = gradients[len(encoder_params):]

    # update encoder_params & predictor_params using SGD (new = old - lr * delta)
    # update target_params using ema of encoder_params
    updated_encoder_params = encoder_params.copy()
    for (key, value), grad in zip(encoder_params.items(), encoder_grads):
        updated_encoder_params[key] = (value - lr * grad).detach().requires_grad_()
    
    updated_predictor_params = predictor_params.copy()
    for (key, value), grad in zip(predictor_params.items(), predictor_grads):
        updated_predictor_params[key] = (value - lr * grad).detach().requires_grad_()
    
    updated_target_params = ema_update(target_params, encoder_params, tau) if tau > 1e-5 else updated_encoder_params

    return (
        updated_encoder_params,
        updated_target_params,
        updated_predictor_params,
        loss.item(),
        collapse.item()
    )

# Step 24 - train_jepa
def train_jepa(dataset: dict, encoder_params: dict, target_params: dict, predictor_params: dict, num_steps: int = 50, batch_size: int = 32, lr: float = 1e-3, tau: float = 0.99, seed: int = 0) -> tuple[dict, dict, dict, list]:
    # TODO: Train JEPA for num_steps with collapse monitoring, return params + history
    # obs : (N, C, H, W), actions : (N,)
    torch.manual_seed(seed)
    obs, actions = dataset['observations'], dataset['actions']
    next_obs = dataset['next_observations'] if 'next_observations' in dataset else obs[1:]
    
    N,C,H,W = obs.shape 
    history = []
    for _ in range(num_steps):
        # batch -> {obs:(B, C, H, W), actions:(B,)}
        indices = torch.randint(0, N, (batch_size,))
        batch = {
            'observations' : obs[indices],
            'actions' : actions[indices],
            'next_observations' : next_obs[indices]
        } 

        encoder_params, target_params, predictor_params, loss, collapse = jepa_training_step(
            batch, encoder_params, target_params, predictor_params, lr, tau
        )

        history.append({'collapse' : collapse, 'loss' : loss})
    
    return (encoder_params, target_params, predictor_params, history)

# Step 25 - rollout_latent_dynamics
def rollout_latent_dynamics(initial_embedding: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # TODO: Roll out multi-step latent dynamics via the action-conditioned predictor...
    is_batched = (initial_embedding.dim() == 2)

    # force inputs always to be : (B, D) and (B, T)
    # if batch B not present => (1, D) and (1, T)
    z_t = initial_embedding if is_batched else initial_embedding.unsqueeze(0)
    B, D = z_t.shape 

    # (T,) => (B, T) (broadcast correct batch size to match z_t shape)
    # by using expand(B, -1) => unbatched actions are duplicated to match B
    # hence : (T,).unsqueeze(0) => (1, T).expand(B, -1) => (B, T)
    acts = actions.unsqueeze(0).expand(B, -1) if actions.dim() == 1 else actions 
    T = acts.shape[1]  #  T is always last dim (batched OR unbatched) [(B, T) OR (1, T) {T always at 1}]
    
    trajectory = [z_t]
    # initial_emb => (B, D) if is_batched OR initial_emb => (D,)
    # actions => (B, T) if is_batched OR (T,) 

    for t in range(T):
        # even if initial_embedding is 2D (B, D) -> does not mean actions is also 2D (B, T)
        action_t = acts[:, t] 

        # Predict z_{t+1} from z_t and a_t
        z_t_next = predict_next_embedding(z_t, action_t, predictor_params)
        if z_t_next.dim() == 1:
            z_t_next = z_t_next.unsqueeze(0)

        z_t = z_t_next
        trajectory.append(z_t)  

    stacked = torch.stack(trajectory, dim=0)    # ideally (T+1, B, D)
    if not is_batched:
        stacked = stacked.squeeze(1)            # then (T+1, D) remove batch B
    return stacked

# Step 26 - multi_step_prediction_error
@torch.no_grad()
def multi_step_prediction_error(
    dataset: dict,
    encoder_params: dict, 
    target_params: dict, 
    predictor_params: dict, 
    horizon: int = 5, 
    num_samples: int = 32
) -> float:
    # TODO: Evaluate multi-step latent prediction accuracy via mean MSE over samples
    obs, actions, next_obs = dataset['observations'], dataset['actions'], dataset['next_observations']
    # horizon : how many time steps T in the future to be predicted 
    B = num_samples
    H = horizon

    # batch_size(B) : 32 [how many different starting points to consider to lay the next 'H' obs steps]
    # [obs0, obs1, ..obs32] -> one batch 
    # you rollout 'H' steps using actions : a0, a1,..,aH (actions)
    # say choose 1 sample : (t=0) obs0 : [o1_pred,..,o5_pred] <-> [o1,..,o5] (compare)
    # compare 'H' next predicted embeddings to true ones (next_obs)
    initial_obs = obs[:B]

    # overlapping action steps windows per sample (i) in batch -> shape : (B, H) or (B, 5)
    # hence each obs from i=0 -> i=B(32) will predict next H(5) steps from its index : 160 steps(32 x 5)
    action_seqs = torch.stack([actions[i:i+H] for i in range(B)], dim=0)

    # online encoder encodes initial obs -> latent embeddings -> (B, D_latent)
    init_embeddings = encode_batch(initial_obs, encoder_params)

    # predict the trajectories of each obs in batch(32) => so 32 different trajectories each proceeding by 5 steps
    # pred_traj -> shape (H+1, B, D_latent) -> (5, 32, D_latent)
    pred_traj = rollout_latent_dynamics(init_embeddings, action_seqs, predictor_params)
    
    # shape -> (H, B, D_latent)
    pred_future_embs = pred_traj[1:]    # first pos (index 0) is initial state(z_0)

    # 'H' future steps for one sample obs => (H, 1(C), 64(height), 64(widht))
    # hence (B, H, C, height, width) across all B(32) sample observations
    true_future_obs = torch.stack([next_obs[i:i+H] for i in range(B)], dim=0)
    # flatten true/target future obs (B, H) to (B*H) just like we used obs[:B] to generate obs embeddings
    # idea : (B, H) or (32, 5) => (160, 5) or (B*H, H) total steps for computing mse
    # but CNN expects : batched (B, C, H, W) or unbatched (C, H, W) images..
    # hence (32, 5, 1, 64, 64) => (160, 1, 64, 64) (B, C, height, width)
    flat_true_obs = true_future_obs.view(-1, *true_future_obs.shape[2:])
    flat_true_embs = encode_batch(flat_true_obs, target_params)    # (B, D_latent)

    D_latent = flat_true_embs.shape[-1]
    true_future_embs = flat_true_embs.view(B, H, D_latent).transpose(0,1)

    mse = torch.mean(torch.square(true_future_embs - pred_future_embs))
    return mse.item()

# Step 27 - init_linear_probe
def init_linear_probe(latent_dim: int = 32, state_dim: int = 2, seed: int = 0) -> dict:
    # TODO: Initialize a linear probe that maps latent embeddings to true agent state (x, y).
    # map raw_embeddings(predictions) -> agent state [pos (x, y)]
    torch.manual_seed(seed)
    b = torch.zeros((state_dim))
    w = torch.randn((state_dim, latent_dim)) * 0.01
    return {'w' : w, 'b' : b}

# Step 28 - train_linear_probe
def train_linear_probe(embeddings: torch.Tensor, states: torch.Tensor, probe_params: dict, num_steps: int = 100, lr: float = 1e-2) -> dict:
    # TODO: Train the linear probe via MSE regression from frozen embeddings to true agent states.
    w = probe_params['w'].clone().detach().requires_grad_(True)   # (state_dim, latent_dim)
    b = probe_params['b'].clone().detach().requires_grad_(True)   # (state_dim,)

    for _ in range(num_steps):  
        pred_states = embeddings @ w + b
        loss = torch.mean(torch.square(pred_states - states))
        loss.backward()

        # inplace grad update (no comp graph tracking histroy)
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad 

            w.grad = None; b.grad = None;
    
    return {'w': w.detach(), 'b': b.detach()}

# Step 29 - probe_state_recovery
def probe_state_recovery(dataset: dict, encoder_params: dict, probe_params: dict | None = None, num_probe_steps: int = 100) -> dict:
    # TODO: Encode observations, train linear probe, report state recovery metrics
    obs, states = dataset['observations'], dataset['states'] 
    
    obs_embeddings = encode_batch(obs, encoder_params)
    obs_embeddings = obs_embeddings.detach()

    latent_dim = obs_embeddings.shape[-1]  # 32
    state_dim = states.shape[-1]           # 2

    if probe_params is None:
        probe_params = init_linear_probe(latent_dim, state_dim)
    
    train_params = {'w' : probe_params['w'].T, 'b' : probe_params['b']}
    trained_probe_params = train_linear_probe(obs_embeddings, states, train_params, num_probe_steps)
    final_probe_params = {'w' : trained_probe_params['w'].T, 'b' : trained_probe_params['b']}

    with torch.no_grad():
        w = final_probe_params['w']   # (2, 32)
        b = final_probe_params['b']   # (2,)

        # w.T transposes (2, 32) -> (32, 2)
        # (16, 32) @ (32, 2) -> (16, 2)
        pred_states = obs_embeddings @ w.T + b
        # pred_states = obs_embeddings @ w + b
        mse = torch.mean((pred_states - states) ** 2).item()
        mae = torch.mean(torch.abs(pred_states - states)).item()

    return {
        'mse' : float(mse), 
        'mean_abs_error' : float(mae), 
        'probe_params' : final_probe_params
    }

# Step 30 - encode_goal
def encode_goal(goal_state: torch.Tensor, encoder_params: dict, room_size: int = 8) -> torch.Tensor:
    # TODO: Convert a desired agent position into a latent goal embedding.
    # goal_state : (2,)
    # return 1D-tensor (latent_dim,)
    x, y = int(goal_state[0].item()), int(goal_state[1].item()) 

    # encode_batch(obs, encoder_params) : obs => (B, C, H, W) & result => (B, latent_dim)
    obs_grid = torch.zeros((1, 1, room_size, room_size), dtype=torch.float32)
    obs_grid[0, 0, y, x] = 1.0
    goal_latent_emb = encode_batch(obs_grid, encoder_params) 
    return goal_latent_emb.squeeze(0)    # (B, latent_dim),squeeze(0) -> (latent_dim,)

# Step 31 - latent_cost
def latent_cost(latents, goal_embedding):
    # TODO: Compute squared L2 distance from each latent embedding to a goal embedding...
    # latents : [..., D] (D => latent_dim), goal_embedding : [D] (32)
    return torch.sum(torch.square(latents - goal_embedding), dim=-1)

# Step 32 - sample_action_sequences
def sample_action_sequences(n_sequences : int, horizon : int, n_actions : int):
    # TODO: Sample random discrete action sequences for random-shooting MPC...
    action_sequences = torch.randint(n_actions, (n_sequences * horizon,))
    return action_sequences.view(n_sequences, horizon)

# Step 33 - score_action_sequences
def score_action_sequences(start_embedding, action_sequences, goal_embedding, predictor_params):
    # TODO: Score each action sequence by cumulative latent distance to the goal...
    # start_embedding : [D], goal_embedding : [D]
    # action_sequences : [N, H] (H : horizon window)
    N, H = action_sequences.shape 
    initial_embedding = start_embedding.unsqueeze(0).expand(N, -1)

    # shape : (T+1, B, D)
    pred_traj_latent = rollout_latent_dynamics(initial_embedding, action_sequences, predictor_params)
    
    # shape : (H, N)
    scores = latent_cost(pred_traj_latent[1:], goal_embedding)   

    # return 1D tensor of shape [N] (N : batch_size)
    # add costs along time dim (H : dim=0)
    return torch.sum(scores, dim=0)

# Step 34 - select_best_plan
def select_best_plan(action_sequences, costs):
    # TODO: Return the action sequence with the lowest cost from the candidates.
    return action_sequences[torch.argmin(costs)]

# Step 35 - mpc_step
def mpc_step(start_embedding, goal_embedding, predictor_params, n_sequences, horizon, n_actions):
    # TODO: Perform one random-shooting MPC step; return first action of best plan
    # sample random discrete sequences of size : (n_sequences, horizon)
    action_sequences = sample_action_sequences(n_sequences, horizon, n_actions)

    # 1D torch tensor of scores per sequence (size : n_sequences)
    sequences_scores = score_action_sequences(start_embedding, action_sequences, goal_embedding, predictor_params)

    # select the best plan -> winning seq of shape (horizon,)
    best_plan = select_best_plan(action_sequences, sequences_scores)
    return int(best_plan[0])

# Step 36 - run_mpc_episode
def run_mpc_episode(encoder_params, predictor_params, goal_pos, room_size, agent_size, max_steps, n_sequences, horizon, n_actions):
    # TODO: Run a closed-loop random-shooting MPC episode toward a goal position.
    state, obs = env_reset(room_size)

    if not isinstance(goal_pos, torch.Tensor):
        goal = torch.tensor(goal_pos, dtype=torch.float32)   # (2,)
    else:
        goal = goal_pos.float()

    goal_embeddings = encode_goal(goal, encoder_params, room_size)

    trajectory = [(float(state[0]), float(state[1]))]

    for _ in range(max_steps):
        obs_batch = obs.unsqueeze(0) if obs.dim() == 3 else obs # ensure shape (1, C, H, W)    
        obs_embeddings = encode_batch(obs_batch, encoder_params).squeeze(0)

        best_action = mpc_step(obs_embeddings, goal_embeddings, predictor_params, n_sequences, horizon, n_actions)

        state, obs = env_step(state, best_action, room_size)

        cur_pos = (float(state[0].item()), float(state[1].item()))
        trajectory.append(cur_pos)

        if(int(state[0]) == int(goal[0]) and int(state[1]) == int(goal[1])):
            break 
    
    final_state = torch.tensor(trajectory[-1], dtype=torch.float32)
    final_distance = torch.norm(final_state - goal).item()
    
    success = (int(final_state[0]) == int(goal[0])) and (int(final_state[1]) == int(goal[1]))
    
    return {
        'success' : success,
        'steps' : len(trajectory)-1,
        'trajectory' : trajectory,
        'final_distance' : float(final_distance),
    }

# Step 37 - evaluate_planner
def evaluate_planner(encoder_params, predictor_params, room_size, agent_size, n_episodes, max_steps, n_sequences, horizon, n_actions):
    # TODO: Evaluate the random-shooting MPC planner over multiple random start-goal episodes
    status, steps, final_distances = [], [], []
    for episode in range(n_episodes):
        goal_sample = torch.randint(0, room_size, (2,)).float()
        
        episode_res = run_mpc_episode(encoder_params, predictor_params, goal_sample, room_size, agent_size, max_steps, n_sequences, horizon, n_actions)
        
        status.append(episode_res['success'])
        steps.append(episode_res['steps'])
        final_distances.append(episode_res['final_distance'])
    
    return {
        'success_rate' : float(np.mean(status)),
        'mean_steps' : int(np.mean(steps)),
        'mean_final_distance' : float(np.mean(final_distances)) 
    }

# Step 38 - jepa_world_model_experiment
def jepa_world_model_experiment(room_size, agent_size, embed_dim, n_train_transitions, n_epochs, batch_size, n_probe_samples, n_eval_episodes, max_steps, n_sequences, horizon):
    dataset = build_transition_dataset(n_train_transitions, room_size)

    # encoder params : [conv1_w ,conv1_b, conv2_w, conv2_b, fc_w, fc_b] (used in FP to encode observations)
    encoder_params = init_encoder_params(room_size = room_size, latent_dim = embed_dim, seed = 0)
    target_params = init_target_encoder(encoder_params)
    # predictor : [action_embed_w, fc1_w, fc1_b, fc2_w, fc2_b'] (used in forward pass in predict_next_embedding)
    predictor_params = init_predictor_params(latent_dim = embed_dim, action_dim = 4, hidden_dim = 64, seed = 0)

    # num_steps(50), batch_size(32), lr(1e-3), tau(0.99), seed(0)) [already initialized in train_jepa]
    e_params, t_params, p_params, hist = train_jepa(
        dataset = dataset, encoder_params = encoder_params, 
        target_params = target_params, predictor_params = predictor_params,
        num_steps = n_epochs, batch_size = batch_size,
        lr = 1e-3, tau = 0.99, seed = 0
    )

    train_losses = [step['loss'] for step in hist]         # JEPA model training 
    collapse_metrics = [step['collapse'] for step in hist]   # reprsentative collapse quantification

    probe_dataset = {key: val[:n_probe_samples] for key, val in dataset.items()}

    # for all input obs in batch -> pred states <-> true states -> errors computed
    probe_metrics = probe_state_recovery(probe_dataset, e_params, num_probe_steps = 100)
    mse = probe_metrics['mse']

    states = probe_dataset['states']
    per_dim_var = torch.mean(torch.var(states.float(), dim = 0, unbiased = False)).item()
    probe_r2 = float(1.0 - (mse / (per_dim_var + 1e-8)))

    # planning opt by selecting best action based on cost/scoring
    plan_evals = evaluate_planner(e_params, p_params, room_size, agent_size, n_eval_episodes, max_steps, n_sequences, horizon, n_actions = 4)

    return {
        'train_losses' : train_losses,
        'collapse_metrics' : collapse_metrics,
        'probe_r2' : probe_r2,
        'success_rate' : plan_evals['success_rate'],
        'mean_steps' : float(plan_evals['mean_steps'])
    }

