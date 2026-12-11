"""Reproduce the V3.3 project entry, contract switching and exit experiments."""
import argparse
from pathlib import Path

from src.simulation.stock_experiments import run_historical_replay, run_stock_experiments
from src.simulation.stock_flow_benchmark import run_flow_benchmark
from src.simulation.stock_hjb_check import run_hjb_checks
from src.simulation.stock_prices import load_historical_prices


def run_v33(output_dir=None):
    destination = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent / "results" / "v33"
    run_stock_experiments(destination)
    run_flow_benchmark(destination / "tables")
    run_hjb_checks(destination / "tables")
    print(f"V3.3 tables and figures: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-prices", type=Path, help="Directory of the two source workbooks for historical replay")
    parser.add_argument("--output-dir", type=Path, help="Destination for this run's results")
    args = parser.parse_args()
    if args.local_prices is None:
        run_v33(args.output_dir)
    else:
        prices = load_historical_prices(args.local_prices)
        destination = args.output_dir or Path(__file__).resolve().parent / "results" / "v33_local"
        run_historical_replay(prices, destination)
        print(f"Price replay: {prices.calendar_year.min()}–{prices.calendar_year.max()} in {destination}")
