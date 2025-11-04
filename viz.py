import matplotlib.pyplot as plt

arrows = {0: "←", 1: "↓", 2: "→", 3: "↑"}

def plot_convergence(deltas, title):
    """
    Plot the convergence curve of the state-value function over iteration
    
    Args:
        deltas: array of maximum changes in the state-value function for each iteration
        title: title to display at the top of the plot
    """
    # Create a new figure for the convergence plot
    plt.figure()

    # Plot delta per iteration;
    plt.plot([float(delta) for delta in deltas])

    # Label axes and set the title
    plt.xlabel("Iteration")
    plt.ylabel("Max change in the state-value function")
    plt.title(title)

    # Add a light grid
    plt.grid(True, alpha=0.3)
    # Display the plot
    plt.show()
    # Close the figure
    plt.close()

def format_policy_grid(policy, map_name: str):
    """
    Convert a flat policy array into a grid of arrow symbols

    Args:
        policy: array mapping each state to a specific action (shape (num_states,))
        map_name: size of environment grid

    """
    # Split the map name string into its height and width components
    height, width = map_name.lower().split("x")

    # Convert both parts to integers to get the number of rows and columns
    rows, cols = int(height), int(width)
    
    # Validate that the map size matches the policy length
    if rows * cols != len(policy):
        raise ValueError("Map size does not match the policy length")
    
    # Initialize an empty list that will store all rows of the grid as strings
    grid = []
    # Iterate through each row of the grid
    for r in range(rows):
        # Create a list to hold the arrow symbols for the current row
        row = []
        # Iterate through each column in the current row
        for c in range(cols):
            # Compute the index in the policy array that corresponds to this (row, col) cell
            action = int(policy[r * cols + c])
            # Convert the numeric action index into an arrow symbol
            # If the action is unknown, use "?"
            row.append(arrows.get(action, "?"))
        # Join all arrow symbols in the current row with spaces and add to the grid list
        grid.append(" ".join(row))
    # Join all rows of the grid with newline characters to form a multi-line string
    return "\n".join(grid)

def plot_success_bars(labels, values, title):
    """
    Plot a bar chart showing success rates for different categories or experiments,
    for example different algorithms, environments or setups.

    Args:
        labels: sequence of category labels for the x-axis
        values: sequence of success rates corresponding to each label
        title: title to display at the top of the chart

    """
    # Create a new figure for the bar chart
    plt.figure()
    # Plot bars for each label with corresponding success rate values
    plt.bar(labels, values)
    # Label the y-axis to indicate that the bars represent success rates
    plt.ylabel("Success rate")
    # Set the title for the plot
    plt.title(title)
    # Restrict the y-axis range to valid probability values
    plt.ylim(0, 1)
     # Add a light horizontal grid
    plt.grid(axis="y", alpha=0.3)
    # Display the bar chart 
    plt.show()
     # Close the figure
    plt.close()