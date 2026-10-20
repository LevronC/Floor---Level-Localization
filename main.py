import argparse

from experimental_sweep import run_experimental_sweep
from hand_worked_example import run_hand_worked_example
from sim_config import DEFAULT_RANDOM_SEED, DEFAULT_TRIALS_PER_CELL


def main():
    parser = argparse.ArgumentParser(description="Floor-level localization sweep")
    parser.add_argument(
        "trials",
        nargs="?",
        type=int,
        default=DEFAULT_TRIALS_PER_CELL,
        help=f"Monte Carlo trials per grid cell (default {DEFAULT_TRIALS_PER_CELL})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Master RNG seed (default {DEFAULT_RANDOM_SEED})",
    )
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="Use non-deterministic randomness",
    )
    args = parser.parse_args()

    run_hand_worked_example()
    run_experimental_sweep(
        num_simulations=args.trials,
        random_seed=None if args.no_seed else args.seed,
    )


if __name__ == "__main__":
    main()
