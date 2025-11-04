import click
from .runner import run_planning

# Define a click command-line interface entry point
@click.command()
# Select which planning algorithm to run
@click.option("--algorithm", type=click.Choice(["value-iteration", "policy-iteration"]), default="value-iteration", show_default=True)
# Choose environment grid size 
@click.option("--map-name", type=click.Choice(["4x4", "8x8"]), default="4x4", show_default=True)
# Choose whether the environment is stochastic or deterministic
@click.option("--slippery", default=True, show_default=True)
# Set the discount factor controlling how future rewards are weighted
@click.option("--gamma", type=float, default=0.9, show_default=True)
# Set the convergence tolerance for iterative algorithms
@click.option("--tol", type=float, default=1e-3, show_default=True)
# Number of independent runs to execute for averaging success rates
@click.option("--runs", type=int, default=3, show_default=True)
# Number of simulation episodes per run to estimate success rate
@click.option("--episodes", type=int, default=200, show_default=True)
# Random seed for reproducibility
@click.option("--seed", type=int, default=0, show_default=True)
# If enabled, learn the environment’s model from interaction instead of using known transitions
@click.option("--learn-model", is_flag=True, default=False, show_default=True)
# Number of interaction episodes to collect when learning the model
@click.option("--learn-episodes", type=int, default=5000, show_default=True)
# Option to control whether to display the convergence plot
@click.option("--show-convergence", default=True, show_default=True)
# Option to control whether to display the success rate bar chart
@click.option("--show-bars", default=True, show_default=True)
def main(algorithm, map_name, slippery, gamma, tol, runs, episodes, seed, learn_model, learn_episodes, show_convergence, show_bars):
    """
    Command-line entry function that runs the full planning and evaluation process
    using the provided command-line arguments.
    """
    # Execute the main planning and evaluation procedure with parameters from the CLI
    run_planning(algorithm=algorithm, map_name=map_name, slippery=slippery, gamma=gamma, tol=tol, runs=runs, episodes=episodes, seed=seed,
                 learn_model=learn_model, learn_episodes=learn_episodes, show_convergence=show_convergence, show_success_bars=show_bars)

if __name__ == "__main__":
    main()