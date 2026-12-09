"""Run V3.8 finished-product policy experiments or replay the earlier diesel contract study."""
from argparse import ArgumentParser
from pathlib import Path
import sys

from src.simulation.industry_experiments import TRAINING_PATHS, VALIDATION_PATHS


def run_v38(output_dir=None, *, figures_only=False, tables_only=False, training_paths=TRAINING_PATHS,
            calibration_paths=TRAINING_PATHS, validation_paths=VALIDATION_PATHS):
    dest = Path(output_dir) if output_dir else Path(__file__).resolve().parent / "results" / "v38"
    if not figures_only:
        from src.simulation.v38_experiments import run_experiments
        run_experiments(dest / "tables", training_paths=training_paths, calibration_paths=calibration_paths,
                        validation_paths=validation_paths)
    if not tables_only:
        import matplotlib
        matplotlib.use("Agg")
        from src.visualization.v38_figures import plot_v38
        plot_v38(dest / "tables", dest / "figures")
    print(f"V3.8 output: {dest}")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--legacy-diesel" not in args:
        from run_v38_economy import main as economy_main
        return economy_main(args)

    parser = ArgumentParser(description="Reproduce the earlier incremental-diesel contract experiment.")
    parser.add_argument("--legacy-diesel", action="store_true", help="Use the original diesel experiment.")
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--figures-only", action="store_true")
    mode.add_argument("--tables-only", action="store_true")
    parser.add_argument("--training-paths", type=int, default=TRAINING_PATHS)
    parser.add_argument("--calibration-paths", type=int, default=TRAINING_PATHS)
    parser.add_argument("--validation-paths", type=int, default=VALIDATION_PATHS)
    options = vars(parser.parse_args(args))
    options.pop("legacy_diesel")
    run_v38(**options)


if __name__ == "__main__":
    main()
