import numpy as np

from src.model.government_v37 import WelfareConfig
from src.model.industry_v36 import IndustryConfig, load_projects
from src.simulation.industry_experiments import POLICIES, draw_panel, run_panel
from src.simulation.v37_reporting import report_experiments


def test_report_path_pairing_and_initial_choice_are_auditable(tmp_path):
    projects = load_projects()
    industry = IndustryConfig(call_probability=1.)
    parameters = WelfareConfig()
    panel = draw_panel(np.arange(2027, 2031), 8, 55, len(projects), industry.call_probability)
    rates = np.asarray([[0., 0.], [4793., 0.], [0., 40520.], [2290., 19357.]])
    designs = {
        name: (run_panel(panel, projects, rates[k], industry), np.full(panel.called.shape, k))
        for k, name in enumerate(POLICIES)
    }
    # A declared adaptive strategy identical to S1 must reproduce every policy metric.
    designs["adaptive"] = designs["S1"]
    result = report_experiments(tmp_path, panel, projects, designs, rates, industry, parameters)
    np.testing.assert_allclose(result["comparison"].query(
        "design == 'adaptive' and reference == 'S1'").mean(numeric_only=True)[["mean", "lo", "hi"]], 0.)
    choices = result["choices"]
    assert choices.query("policy == 'S1'").share.eq(1.).all()
    assert choices.switched_share.eq(0.).all()
    switches = result["switches"]
    assert switches.query("from_policy == 'S1' and to_policy == 'S1'").paths.eq(8).all()
    annual = result["annual"]
    np.testing.assert_allclose(annual.market_t + annual.contract_t, annual.total_t)
    np.testing.assert_allclose(annual.capacity_payment_yuan + annual.output_payment_yuan, annual.spend_yuan)
    np.testing.assert_allclose(annual.expected_delivery_t, annual.total_t)
