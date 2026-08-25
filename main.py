"""Run the end-to-end JEPA world-model experiment.

JEPA learns an action-conditioned world model without reconstructing pixels. The online encoder maps the current observation to a latent representation, while an EMA target encoder produces
the target representation for the next observation. The predictor learns to forecast that next representation from the current representation and action.

The untrained encoder can have a collapse problem: if every observation maps to almost the same latent vector, prediction becomes trivially easy but the
representation contains no useful information about the agent's position.

The JEPA objective combines prediction loss with VICReg variance and covariance regularization so latent dimensions stay informative and diverse.

The planner uses random-shooting model-predictive control (MPC). It samples candidate action sequences, rolls each sequence forward through the learned latent dynamics, scores the predicted latents 
by their distance to the goal latent, and executes the first action from the best sequence. The next planning step observes the new state and repeats this closed-loop process.
"""

from jepa.experiment import jepa_world_model_experiment
from jepa.config_reader import load_config


# Reference baseline kept here for comparison with learned MPC. It is
# intentionally disabled because the experiment currently reports the MPC
# metrics only. Uncomment this block and import `numpy`, `torch`, `env_reset`,
# and `env_step` if you want to run the baseline independently.
#
# def random_policy_baseline(room_size, n_episodes, max_steps, seed=123):
#     """Measure the success rate of uniformly random actions."""
#     rng = np.random.default_rng(seed)
#     successes = 0
#     for episode in range(n_episodes):
#         goal = rng.integers(0, room_size, size=2)
#         state, observation = env_reset(room_size=room_size, seed=1000 + episode)
#         for _ in range(max_steps):
#             at_goal = (int(state[0].item()) == int(goal[0]) and
#                        int(state[1].item()) == int(goal[1]))
#             if at_goal:
#                 break
#             action = int(rng.integers(0, 4))
#             state, observation = env_step(state, action, room_size=room_size)
#         at_goal = (int(state[0].item()) == int(goal[0]) and
#                    int(state[1].item()) == int(goal[1]))
#         successes += int(at_goal)
#     return successes / n_episodes


def main() -> None:
    config = load_config()
    results = jepa_world_model_experiment(**config)
    
    print(f"JEPA loss: {results['train_losses'][0]:.3f} -> {results['train_losses'][-1]:.3f}")
    print(f"collapse metric: {results['collapse_metrics'][-1]:.3f}")
    print(f"linear probe R2: {results['probe_r2']:.3f}")
    print(f"MPC success rate: {results['success_rate']:.0%}")
    print(f"MPC mean steps: {results['mean_steps']:.1f}")


if __name__ == "__main__":
    main()
