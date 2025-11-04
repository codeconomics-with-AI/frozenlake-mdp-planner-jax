def run_policy_simulation(env, policy, max_steps = 200, seed = 0):
    """
    Execute a single simulation in the environment following a fixed policy.
    The agent receives reward 1 only upon reaching the goal, otherwise 0.

    Args:
        env: gymnasium environment instance where the agent interacts
        policy: array mapping each state to a specific action
        max_steps: maximum number of steps to run before the simulation ends, if agent does not reach the goal, fall into a hole or
        hit environment’s internal step limit
        seed: random seed for reproducibility of environment behavior

    Returns:
        reward: reward obtained during the simulation (1 if the agent reached the goal, else 0)
        success: boolean flag indicating whether the agent successfully reached the goal (True if the goal was reached, else False)
        steps: number of steps taken before the simulation ended
    """
    # Reset the environment with a fixed seed and get the starting state
    # state: initial state of the environment.
    # info_1: dictionary with additional metadata
    state, info_1 = env.reset(seed=seed)

    # Loop until reaching goal, falling into a hole, environment truncation or max_steps
    for step in range(max_steps):
        # Select an action based on the policy for the current state
        action = int(policy[state])

        # Perform the selected action in the environment and receive the outcome
        # next_state: next state after the action
        # reward: reward for this action (1 if goal reached, else 0)
        # terminated: True if the episode ended by reaching goal or falling into a hole, otherwise False
        # truncated: True if the episode ended due to the environment’s internal step limit being reached, otherwise False
        # info_2: optional debug information
        next_state, reward, terminated, truncated, info_2 = env.step(action)

        # Stop and return output info, if the agent reached the goal, fell into a hole or the environment’s internal step limit reached
        if terminated or truncated:
            return int(reward), bool(reward > 0), step + 1
        
        # Move to the next state
        state = next_state

    # If the max steps limit, defined as parameter of this function, was reached without reaching the goal
    return 0, False, max_steps

def success_rate(env_maker, policy, episodes = 200, seed = 0):
    """
    Evaluate the average success rate of a given policy by running multiple simulations.
    Each episode uses a slightly different random seed to account for stochastic behavior 
    while keeping results reproducible.

    Args:
        env_maker: function that creates a new Gymnasium environment instance each time it is called,
        ensuring that each episode runs in a fresh environment with independent randomness
        policy: array mapping each state to a specific action
        episodes: number of independent simulation runs used to estimate the success rate.
        seed: random seed for reproducibility across episodes

    Returns:
        fraction of episodes in which the agent successfully reached the goal
    """
    # Initialize a counter to track how many episodes ended with reaching the goal
    successes = 0
    for episode in range(episodes):
        # Create a fresh environment instance for current episode
        env = env_maker()
        # Execute one full simulation using the given policy
        reward, success, steps = run_policy_simulation(env, policy, seed=seed + episode)
        # Convert boolean success flag to integer and accumulate
        successes += int(success)
        # Close the environment after the episode ends
        env.close()
    # Compute and return the average success rate across all episodes
    return successes / episodes