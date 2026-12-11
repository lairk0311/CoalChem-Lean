"""Run the finished-product economic experiments or regenerate their figures."""

from argparse import ArgumentParser
from pathlib import Path


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "results/v38/economy"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tables-only", action="store_true")
    group.add_argument("--figures-only", action="store_true")
    opts = parser.parse_args(argv)
    if not opts.figures_only:
        from src.simulation.v38_product_policies import run_experiments

        run_experiments(opts.output_dir)
    if not opts.tables_only:
        import matplotlib

        matplotlib.use("Agg")
        from src.visualization.v38_product_economy import plot_economy

        plot_economy(opts.output_dir)


if __name__ == "__main__":
    main()
