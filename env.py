import gymnasium as gym
import jax.numpy as jnp

def make_env(map_name = "4x4", is_slippery = True, seed = 0):
    """
    Create and initialize environment

    Args:
        map_name: size of environment grid
        is_slippery: determines whether the environment has stochastic transitions. If True, environment is stochastic, otherwise deterministic
        seed: random seed for reproducibility of environment behavior

    Returns:
        env: gymnasium environment instance of FrozenLake with the specified configuration
    """
    # Create a FrozenLake-v1 environment from gymnasium with the given map and transition setting
    #FrozenLake-v1: environment id used by gymnasium
    env = gym.make("FrozenLake-v1", map_name=map_name, is_slippery=is_slippery)
    # Reset the environment with a fixed seed to ensure reproducible initial states
    env.reset(seed=seed)
    return env

def extract_tran_prob_and_rewards(env):
    """
    Extract the full transition probability matrix and reward matrix from environment
    by reading the environment's internal transition structure, which stores probability distribution 
    over states and corresponding rewards for each (state, action) pair, and convert them into dense JAX tensors
    for use in value iteration and policy iteration algorithms.

    Args:
        env: initialized environment

    Returns:
        tran_prob: transition tensor with the corresponding probabilities of reaching next state 
        from current state given an action (shape (num_states, num_actions, num_states))
        rewards: reward tensor with the corresponding reward for reaching next state from current state 
        given an action (shape (num_states, num_actions, num_states))
    """
    # Extract transition dictionary directly from the environment, if available
    tran_dict = getattr(env, "P", None)

    # If the transition dictionary was not found, check whether it is hidden by gymnasium wrappers 
    # by trying to access it from the unwrapped base environment.
    if tran_dict is None:
        tran_dict = getattr(getattr(env, "unwrapped", env), "P", None)

    # Raise an error if the environment does not expose transition data at all
    if tran_dict is None:
        raise AttributeError("FrozenLake transition table was not found.")

    # Define number of possible states
    num_states = env.observation_space.n
    # Define number of possible actions
    num_actions = env.action_space.n

    # Initialize JAX tensors of shape (num_states, num_actions, num_states) filled with zeros for transitions and rewards
    tran_prob = jnp.zeros((num_states, num_actions, num_states))
    rewards = jnp.zeros((num_states, num_actions, num_states))

    # Temporary Python lists to collect transition and reward data before converting to JAX tensors
    state_idx, action_idx, next_state_idx, prob_val, reward_val = [], [], [], [], []
    # Iterate over all states
    for s in range(num_states):
        # Iterate over all actions available in this environment
        for a in range(num_actions):
            # Each tuple (prob, next_state, reward, done) defines one possible outcome of (state, action)
            for (prob, next_state, reward, done) in tran_dict[s][a]:
                # Record indices and values for later conversion to tensors
                state_idx.append(s)
                action_idx.append(a)
                next_state_idx.append(next_state)
                prob_val.append(prob)
                reward_val.append(reward)

    # Fill the transition tensor with the corresponding probabilities of reaching next state from current state given an action
    tran_prob = tran_prob.at[(jnp.array(state_idx), jnp.array(action_idx), jnp.array(next_state_idx))].set(jnp.array(prob_val))
    # Fill the reward tensor with the corresponding reward for reaching next state from current state given an action
    rewards = rewards.at[(jnp.array(state_idx), jnp.array(action_idx), jnp.array(next_state_idx))].set(jnp.array(reward_val))
    return tran_prob, rewards