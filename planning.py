import jax.numpy as jnp

def value_iteration(tran_prob, rewards, gamma = 0.9, tol = 1e-3, max_iter = 10000):
    """
    Perform value iteration to compute the optimal state-value function and policy.
    Value iteration iteratively updates the value of each state until convergence,
    using the Bellman optimality equation to derive the optimal policy from the final state values.

    Args:
        tran_prob: transition tensor with the corresponding probabilities of reaching next state 
        from current state given an action (shape (num_states, num_actions, num_states))
        rewards: reward tensor with the corresponding reward for reaching next state from current state 
        given an action (shape (num_states, num_actions, num_states))
        gamma: discount factor that determines how future rewards are weighted compared to immediate rewards
        tol: tolerance threshold for convergence to stop iteration when the maximum value change across states is below this value
        max_iter: maximum number of iterations allowed before stopping

    Returns:
        V: optimal state-value vector representing the best possible expected return from each state (shape (num_states,))
        policy: optimal policy array, where each entry is the best action index for that state (shape (num_states,))
        deltas: array of maximum changes in value for each iteration
    """
    # Extract number of states and actions from the transition tensor dimensions
    num_states, num_actions, _ = tran_prob.shape

    # Initialize the state-value function with zeros for all states
    V = jnp.zeros((num_states,))

    # Keep track of the max update per iteration to visualize convergence later
    deltas = []

    # Iterate Bellman optimality updates until convergence or reaching maximum number of iterations
    for i in range(max_iter):
        # Compute the expected total discounted return for each state–action pair
        # by taking an action in a state and then following the current value estimates
        Q = jnp.sum(tran_prob * (rewards + gamma * V[jnp.newaxis, jnp.newaxis, :]), axis=2)
        
        # For each state, select the maximum Q value across all actions, which represents the best achievable value from that state
        V_new = jnp.max(Q, axis=1)

        # Compute the maximum absolute change in values to check convergence
        delta = jnp.max(jnp.abs(V_new - V))

        # Store delta value to visualize convergence later
        deltas.append(delta)

        # Update state values for the next iteration
        V = V_new
        
        # Stop the iteration if the maximum change between old and new values is smaller than the tolerance, 
        # which means that the algorithm has converged
        if float(delta) < tol:
            break

    # After convergence, recompute Q values with the final stable V to extract the optimal policy
    Q = jnp.sum(tran_prob * (rewards + gamma * V[jnp.newaxis, jnp.newaxis, :]), axis=2)

    # Derive the final optimal policy for each state by choosing the action that yields the highest expected return.
    policy = jnp.argmax(Q, axis=1)
    return V, policy, jnp.array(deltas)

def policy_evaluation(tran_prob, rewards, policy, gamma = 0.9, tol = 1e-3,  max_iter = 10000):
    """
    Evaluate a given policy by computing its state-value function with iterative
    Bellman expectation updates.
    
    Args:
        tran_prob: transition tensor with the corresponding probabilities of reaching next state 
        from current state given an action (shape (num_states, num_actions, num_states))
        rewards: reward tensor with the corresponding reward for reaching next state from current state 
        given an action (shape (num_states, num_actions, num_states))
        policy: array mapping each state to a specific action (shape (num_states,))
        gamma: discount factor that determines how future rewards are weighted compared to immediate rewards
        tol: tolerance threshold for convergence to stop iteration when the maximum value change across states is below this value
        max_iter: maximum number of iterations allowed before stopping

    Returns:
        V: state-value vector under the given policy (shape (num_states,))
        deltas: array of maximum changes in value for each iteration
    """
    # Extract number of states and actions from the transition tensor dimensions
    num_states, num_actions, _ = tran_prob.shape

    # Initialize the state-value function with zeros for all states
    V = jnp.zeros((num_states,))

    # Keep track of the max update per iteration to visualize convergence later
    deltas = []

    # Iteratively update the state-value function using the Bellman expectation equation
    for iter in range(max_iter):
        # Select the transition probabilities and rewards for the action specified by policy in each state
        tran_prob_policy = tran_prob[jnp.arange(num_states), policy, :]
        rewards_policy = rewards[jnp.arange(num_states), policy, :]

        # Compute the expected total discounted return for each state under the current policy
        # by taking the action defined by the policy and using the current value estimates
        V_new = jnp.sum(tran_prob_policy * (rewards_policy + gamma * V[jnp.newaxis, :]), axis=1)

        # Compute the maximum absolute change in values to check convergence
        delta = jnp.max(jnp.abs(V_new - V))

        # Store delta value to visualize convergence later
        deltas.append(delta)

        # Update state values for the next iteration
        V = V_new
        
        # Stop the iteration if the maximum change between old and new values is smaller than the tolerance, 
        # which means that the algorithm has converged
        if float(delta) < tol:
            break
    return V, jnp.array(deltas)

def policy_iteration(tran_prob, rewards, gamma = 0.9, tol = 1e-3, max_iter = 10000):
    """
    Perform policy iteration to compute the optimal policy and its corresponding state-value function.
    Policy iteration repeatedly evaluates the current policy and updates it until it no longer changes.
    
    Args:
        tran_prob: transition tensor with the corresponding probabilities of reaching next state 
        from current state given an action (shape (num_states, num_actions, num_states))
        rewards: reward tensor with the corresponding reward for reaching next state from current state 
        given an action (shape (num_states, num_actions, num_states))
        gamma: discount factor that determines how future rewards are weighted compared to immediate rewards
        tol: tolerance threshold for convergence to stop iteration when the maximum value change across states is below this value
        max_iter: maximum number of iterations allowed before stopping
    
    Returns:
        V: optimal state-value vector representing the best possible expected return from each state (shape (num_states,))
        policy: optimal policy array, where each entry is the best action index for that state (shape (num_states,))
        improvements: number of policy improvement steps performed until convergence
        deltas_per_eval: list of arrays containing maximum value changes from each policy evaluation phase
    """
    # Extract number of states and actions from the transition tensor dimensions
    num_states, num_actions, _ = tran_prob.shape
    # Initialize the policy with action 0 for all states
    policy = jnp.zeros((num_states,), dtype=int)
    # Track how many times the policy is improved before reaching stability
    improvements = 0
    # Collect the deltas from each policy evaluation phase
    deltas_per_eval = []
    while True:
        # Evaluate the current policy to obtain its state-value function
        V, deltas = policy_evaluation(tran_prob, rewards, policy, gamma=gamma, tol=tol, max_iter=max_iter)
        # Store convergence information from current policy evaluation phase
        deltas_per_eval.append(deltas)

        # Compute the expected total discounted return for each state–action pair
        # by taking an action in a state and then following the current value estimates
        Q = jnp.sum(tran_prob * (rewards + gamma * V[jnp.newaxis, jnp.newaxis, :]), axis=2)

        # Derive an improved policy by choosing the action that yields the highest expected return
        policy_new = jnp.argmax(Q, axis=1)

        # Count this policy improvement step
        improvements += 1

        # If the policy did not change, it has converged to the optimal policy
        if jnp.array_equal(policy_new, policy):
            return V, policy, improvements, deltas_per_eval
        
        # Otherwise, update the policy for next iteration
        policy = policy_new