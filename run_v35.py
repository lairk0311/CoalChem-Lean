"""Reproduce the seven-project V3.5 experiments and Chinese paper figures."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from src.simulation.load_experiments import run_load_experiments
from src.simulation.load_flows import run_load_flows
from src.simulation.load_long_horizon import run_long_horizon
from src.simulation.load_phase import run_phase
from src.simulation.load_stationary import run_stationary
from src.visualization.load_context_figures import plot_context
from src.visualization.load_flow_figures import plot_load_flows
from src.visualization.load_long_figures import plot_long_horizon
from src.visualization.load_phase_figures import plot_phase
from src.visualization.load_policy_figures import plot_policy
from src.visualization.load_robustness_figures import plot_robustness
from src.visualization.load_style import style


def run_v35(output_dir=None, figures_only=False):
    root = Path(__file__).resolve().parent
    output = Path(output_dir) if output_dir is not None else root / "results" / "v35"
    tables, figures = output / "tables", output / "figures"
    if not figures_only:
        run_load_experiments(tables)
        run_phase(tables)
        run_stationary(tables)
        run_long_horizon(tables)
        run_load_flows(tables)
    style()
    plot_context(root, tables, figures)
    plot_policy(tables, figures)
    plot_robustness(root, tables, figures)
    plot_phase(tables, figures)
    plot_long_horizon(tables, figures)
    plot_load_flows(tables, figures)
    print(f"V3.5 tables and paper figures: {output}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Output directory for this release")
    parser.add_argument("--figures-only", action="store_true", help="Draw the archived tables")
    args = parser.parse_args()
    run_v35(args.output_dir, args.figures_only)


if __name__ == "__main__":
    main()
