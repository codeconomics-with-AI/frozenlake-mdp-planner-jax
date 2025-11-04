import jax.numpy as jnp
from env import make_env, extract_tran_prob_and_rewards
from planning import value_iteration, policy_iteration
from eval import success_rate
from model_learning import estimate_model_from_interactions
from viz import plot_convergence, plot_success_bars


def run_planning(algorithm = "value-iteration", map_name = "4x4", slippery = True, gamma = 0.9, tol = 1e-3, runs = 3, episodes = 200,
                 seed = 0, learn_model = False, learn_episodes = 5000, show_convergence = True, show_success_bars = True):
    """
    Run a full planning and evaluation procedure for FrozenLake by executing
    either value iteration or policy iteration algorithms, optionally learning
    a model from simulated environment interactions, evaluating the resulting
    policy and displaying plots.

     Args:
        algorithm: name of the planning algorithm to execute ("value-iteration" or "policy-iteration")
        map_name: size of environment grid
        slippery: determines whether the environment has stochastic transitions. If True, environment is stochastic, otherwise deterministic
        gamma: discount factor that determines how future rewards are weighted compared to immediate rewards
        tol: tolerance threshold for convergence to stop iteration when the maximum value change across states is below this value
        runs: number of independent runs to execute for evaluation and averaging
        episodes: number of independent simulation runs used to estimate the success rate
        seed: random seed for reproducibility of results across runs
        learn_model: if True, the environment’s transition and reward model is estimated from interactions instead of using the known model
        learn_episodes: number of interaction episodes to collect when estimating the model from the environment
        show_convergence: if True, plots the convergence curve of the value function across iterations
        show_success_bars: if True, plots a bar chart comparing success rates across runs

    Returns:
        A dictionary containing:
            - algorithm: name of the planning algorithm used
            - map_name: size of environment grid
            - slippery: whether the environment was stochastic
            - learn_model: whether the model was learned from environment interactions
            - gamma, tol, runs, episodes, seed: experiment parameters
            - success_rates: list of success rates for each run
            - mean_success_rate: average success rate across all runs
            - last_V: final state-value function computed by the algorithm
            - last_policy: final policy mapping states to actions
            - deltas_per_run: list of convergence curves
    """

    # Ensure that algorithm name is valid
    assert algorithm in {"value-iteration", "policy-iteration"}, "Algorithm must be 'value-iteration' or 'policy-iteration'"

    # Define a local function to create new environments with the given parameters
    def env_maker():
        return make_env(map_name=map_name, is_slippery=slippery, seed=seed)

    # Initialize an empty list to store the success rate achieved in each run
    success_rates = []
    # Initialize an empty list to collect convergence curves for each run
    deltas_per_run = []
    # Variable to store the final state-value function from the last executed run
    last_V = None
    # Variable to store the final policy (mapping from states to actions) from the last executed run
    last_policy = None

    # Repeat the planning and evaluation process for the specified number of independent runs
    for r in range(runs):
        # Create a new environment instance
        env = env_maker()

        # Obtain the transition and reward model, either by estimation or direct extraction
        if learn_model:
            tran_prob, rewards = estimate_model_from_interactions(env_maker, episodes=learn_episodes, seed=seed + 1000 * r)
        else:
            tran_prob, rewards = extract_tran_prob_and_rewards(env)

        # Run the chosen planning algorithm
        if algorithm == "value-iteration":
            # Compute the optimal value function, optimal policy and maximum value changes from each iteration using value iteration
            V, policy, deltas = value_iteration(tran_prob, rewards, gamma=gamma, tol=tol)
            # Save the final value function and policy from this run
            last_V, last_policy = V, policy
            # Save the list of maximum value changes from each iteration for convergence visualization
            deltas_per_run.append(deltas)
            # Optionally display the convergence curve for this run
            if show_convergence:
                plot_convergence(deltas, title=f"Value iteration convergence — {map_name}")
        else:
            # Compute the optimal value function, optimal policy and convergence data from each policy evaluation phase using policy iteration
            V, policy, improvements, deltas_per_eval = policy_iteration(tran_prob, rewards, gamma=gamma, tol=tol)
            # Save the final value function and policy from this run
            last_V, last_policy = V, policy
            # Optionally display the convergence curve for this run
            if show_convergence:
                # Combine all policy evaluation delta sequences into a single array
                concatenated = jnp.concatenate(deltas_per_eval)
                # Plot the convergence curve of value updates across all evaluation phases
                plot_convergence(concatenated, title=f"Policy iteration convergence — {map_name}")

        # Evaluate the policy by running multiple simulation episodes
        sr = success_rate(env_maker, policy, episodes=episodes, seed=seed + 10_000 * r)
        # Store the success rate from this run for later averaging and visualization
        success_rates.append(sr)
        # Print the success rate for the current run
        print(f"[Run {r}] success rate = {sr:.3f}")
        # Close the environment instance
        env.close()

    # Compute the mean success rate across all independent runs
    mean_success_rate = sum(success_rates) / len(success_rates)
    # Print a summary of the run configuration and whether a learned model was used
    print(f"\nSummary: algorithm={algorithm}, map={map_name}, slippery={slippery}, learn_model={learn_model}")
    # Print all success rates and their mean value
    print(f"Success rates: {['{:.3f}'.format(x) for x in success_rates]} | mean={mean_success_rate:.3f}")

    # Optionally plot a bar chart showing success rates for each run
    if show_success_bars:
        plot_success_bars([f"Run{r}" for r in range(runs)], success_rates, title=f"{algorithm} on {map_name} ({'slippery' if slippery else 'deterministic'})")

    return {"algorithm": algorithm, "map_name": map_name, "slippery": slippery, "learn_model": learn_model, "gamma": gamma,
            "tol": tol, "runs": runs, "episodes": episodes, "seed": seed, "success_rates": success_rates, "mean_success_rate": mean_success_rate,
            "last_V": last_V, "last_policy": last_policy, "deltas_per_run": deltas_per_run}