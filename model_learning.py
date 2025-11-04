import numpy as np
import jax.numpy as jnp

def estimate_model_from_interactions(env_maker, episodes = 5000, seed = 0):
    """
    Estimate the transition and reward model of an environment through interaction sampling.
    The agent collects transition counts and rewards by performing random actions
    in the environment and aggregates the results into probability and reward tensors.

    Args:
        env_maker: function that creates a new environment instance each time it is called
        episodes: number of interaction episodes to collect when estimating the model from the environment
        seed: random seed for reproducibility of action choices and environment initialization

    Returns:
        tran_prob: estimated transition tensor with the corresponding probabilities of reaching next state 
        from current state given an action (shape (num_states, num_actions, num_states))
        rewards: reward tensor with the corresponding reward for reaching next state from current state 
        given an action (shape (num_states, num_actions, num_states))
    """
    # Create one temporary environment to determine the number of states and actions
    temp_env = env_maker()
    # Get the total number of states in the environment
    num_states = temp_env.observation_space.n
    # Get the total number of available actions in the environment
    num_actions = temp_env.action_space.n
    # Close the temporary environment
    temp_env.close()

    # Initialize a array to count how many times each transition occurs
    counts = np.zeros((num_states, num_actions, num_states), dtype=np.float64)
    # Initialize a array to accumulate the total rewards received for each transition
    rew_sum = np.zeros((num_states, num_actions, num_states), dtype=np.float64)

    # Initialize a random number generator with the provided seed for reproducibility
    rand_gen = np.random.RandomState(seed)

    # Loop over all episodes to collect environment interaction data
    for episode in range(episodes):
        # Create a new environment instance for current episode
        env = env_maker()
        # Reset the environment with a fixed seed and get the starting state
        # state: initial state of the environment.
        # info_1: dictionary with additional metadata
        state, info_1 = env.reset(seed=seed + episode)
        # Define indicator whether the episode ended
        done = False
        # Continue interacting with the environment until the episode terminates
        while not done:
            # Select a random action from all possible actions
            action = rand_gen.randint(num_actions)
            # Perform the selected action in the environment and receive the outcome
            # next_state: next state after the action
            # reward: reward for this action (1 if goal reached, else 0)
            # terminated: True if the episode ended by reaching goal or falling into a hole, otherwise False
            # truncated: True if the episode ended due to the environment’s internal step limit being reached, otherwise False
            # info_2: optional debug information
            next_state, reward, terminated, truncated, info_2 = env.step(action)
            # Increment the transition count for the observed (state, action, next_state)
            counts[state, action, next_state] += 1.0
            # Accumulate the total reward received for this transition
            rew_sum[state, action, next_state] += float(reward)
             # Update the current state to the reached state
            state = next_state
            # Mark episode as finished if the environment signals termination or truncation
            done = terminated or truncated
        # Close the environment instance after finishing the episode
        env.close()

    # Normalize transition counts to get probabilities for each state-action pair
    tran_prob = counts / counts.sum(axis=2, keepdims=True)
    # Replace NaN values, when an action was never taken in a given state,
    # with equal probabilities to keep the distribution valid and normalized
    tran_prob = np.nan_to_num(tran_prob, nan=1.0 / counts.shape[2])
    # Initialize an empty reward tensor to store estimated mean rewards
    rewards = np.zeros_like(rew_sum)
    # Identify all transitions that were observed at least once
    nonzero = counts > 0
    # Compute the average reward for each observed transition
    rewards[nonzero] = rew_sum[nonzero] / counts[nonzero]

    return jnp.array(tran_prob), jnp.array(rewards)