"""Reproduce the two V3.4 diesel capacity experiments."""
import argparse
from pathlib import Path

from src.simulation.capacity_experiments import run_capacity_experiments
from src.visualization.capacity_figures import plot_capacity_figures


def run_v34(output_dir=None):
    root = Path(__file__).resolve().parent
    destination = Path(output_dir) if output_dir is not None else root / "results" / "v34"
    run_capacity_experiments(destination / "tables")
    plot_capacity_figures(destination / "tables", destination / "figures")
    print(f"V3.4 tables and figures: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Directory for result tables and figures")
    run_v34(parser.parse_args().output_dir)
