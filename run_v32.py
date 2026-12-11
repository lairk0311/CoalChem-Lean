"""Run the V3.2 two-type experiments and render the paper figures."""

from pathlib import Path

from src.model.parameters import ModelParams
from src.simulation.heterogeneity_experiments import dispatch_design, run_experiments
from src.simulation.integer_incentives import export_integer_incentives
from src.simulation.heterogeneity_validation import write_validation
from src.visualization.heterogeneity import plot_heterogeneity_figures


def run_v32(params=None, results_dir=None):
    if params is None:
        params = ModelParams()
    if results_dir is None:
        results_dir = Path(__file__).resolve().parent / "results" / "v32"
    tables = Path(results_dir) / "tables"
    figures = Path(results_dir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    run_experiments(params, tables)
    export_integer_incentives(params, dispatch_design(params), tables)
    write_validation(params, dispatch_design(params), tables)
    plot_heterogeneity_figures(tables, figures)
    print(f"V3.2 tables: {tables}")
    print(f"V3.2 figures: {figures}")


if __name__ == "__main__":
    run_v32()
