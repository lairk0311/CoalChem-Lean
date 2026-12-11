"""Reproduce the V3.7 government renewal experiments and figures."""
from argparse import ArgumentParser
from pathlib import Path

from src.simulation.industry_experiments import TRAINING_PATHS, VALIDATION_PATHS


def run_v37(output_dir=None, *, figures_only=False, tables_only=False, training_paths=TRAINING_PATHS,
            calibration_paths=TRAINING_PATHS, validation_paths=VALIDATION_PATHS):
    dest = Path(output_dir) if output_dir else Path(__file__).resolve().parent / "results" / "v37"
    if not figures_only:
        from src.simulation.v37_experiments import run_experiments
        run_experiments(dest / "tables", training_paths=training_paths, calibration_paths=calibration_paths,
                        validation_paths=validation_paths)
    if not tables_only:
        import matplotlib
        matplotlib.use("Agg")
        from src.visualization.v37_figures import plot_v37
        plot_v37(dest / "tables", dest / "figures")
    print(f"V3.7 output: {dest}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--figures-only", action="store_true")
    mode.add_argument("--tables-only", action="store_true")
    parser.add_argument("--training-paths", type=int, default=TRAINING_PATHS)
    parser.add_argument("--calibration-paths", type=int, default=TRAINING_PATHS)
    parser.add_argument("--validation-paths", type=int, default=VALIDATION_PATHS)
    run_v37(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
