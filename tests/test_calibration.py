import numpy as np

from scripts.calibrate_budgets import budget_table, mean_ci


def test_budget_table_fractions():
    fuels = np.array([200.0, 300.0])  # mean 250
    table = budget_table(fuels, {"tight": 100, "medium": 250, "loose": 400})
    assert np.isclose(table["tight"]["fraction_of_mean_fuel"], 0.4)
    assert table["tight"]["episodes_over_budget"] == 1.0
    assert table["medium"]["episodes_over_budget"] == 0.5
    assert table["loose"]["episodes_over_budget"] == 0.0
    assert table["tight"]["suggested_budget"] == 100  # 40% of 250
    assert table["medium"]["suggested_budget"] == 175  # 70% of 250


def test_mean_ci():
    mean, half = mean_ci([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert np.isclose(half, 4.303 * 1.0 / np.sqrt(3))
    _, half_single = mean_ci([5.0])
    assert np.isnan(half_single)
