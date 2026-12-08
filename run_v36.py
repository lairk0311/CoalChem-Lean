"""Reproduce V3.6 stock-entry-exit policy experiments and paper figures."""
from argparse import ArgumentParser
from pathlib import Path

from src.simulation.industry_experiments import TRAINING_PATHS, VALIDATION_PATHS, run_experiments


def run_v36(output_dir=None, *, figures_only=False, tables_only=False, training_paths=TRAINING_PATHS,
            validation_paths=VALIDATION_PATHS):
    dest = Path(output_dir) if output_dir else Path(__file__).resolve().parent / "results" / "v36"
    if not figures_only:
        from src.simulation.v36_evolution_comparison import write_evolution_comparison
        from src.simulation.v36_parameter_audit import run_parameter_audit
        run_experiments(dest / "tables", training_paths=training_paths, validation_paths=validation_paths)
        run_parameter_audit(dest / "tables", training_paths=training_paths, validation_paths=validation_paths)
        write_evolution_comparison(dest / "tables", validation_paths=validation_paths)
    if not tables_only:
        import matplotlib
        matplotlib.use("Agg")
        from src.visualization.industry_figures import plot_industry
        plot_industry(dest / "tables", dest / "figures")
    print(f"V3.6 output: {dest}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--figures-only", action="store_true")
    mode.add_argument("--tables-only", action="store_true")
    parser.add_argument("--training-paths", type=int, default=TRAINING_PATHS)
    parser.add_argument("--validation-paths", type=int, default=VALIDATION_PATHS)
    run_v36(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
