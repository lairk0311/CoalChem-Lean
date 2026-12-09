"""Calculate V3.8 finished-product supply from the project commissioning calendar."""
from argparse import ArgumentParser
from pathlib import Path

from src.simulation.v38_product_calendar import generate_product_tables


def run_v38_products(output_dir=None, *, tables_only=False, figures_only=False):
    if tables_only and figures_only:
        raise ValueError("Select only one output mode.")
    dest = Path(output_dir) if output_dir else Path(__file__).resolve().parent / "results/v38/products"
    if not figures_only:
        generate_product_tables(dest)
    if not tables_only:
        import matplotlib
        matplotlib.use("Agg")
        from src.visualization.v38_product_calendar import plot_product_calendar
        plot_product_calendar(dest)
    print(f"V3.8 product calendar: {dest}")
    return dest


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--tables-only", action="store_true")
    modes.add_argument("--figures-only", action="store_true")
    run_v38_products(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
