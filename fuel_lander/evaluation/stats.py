"""Statistics across seeds: confidence intervals and sample efficiency."""

import csv
import math

import numpy as np

# two-sided 95% t critical values by degrees of freedom (n - 1)
T_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042,
}  # fmt: skip


def t_critical(df):
    """95% t critical value, using the next smaller tabulated df (slightly conservative)."""
    if df >= 120:
        return 1.96
    return T_95[max(k for k in T_95 if k <= df)]


def mean_ci(values):
    """Mean and half-width of the 95% confidence interval (t distribution).

    The half-width is nan with fewer than two values. nan values are ignored.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    if n < 2:
        return float(values[0]), float("nan")
    half = t_critical(n - 1) * values.std(ddof=1) / math.sqrt(n)
    return float(values.mean()), float(half)


def read_evaluations(path):
    """Rows of an evaluations.csv (written by EvalLogger) as a dict of float arrays."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def steps_to_success(steps, success_rate, threshold=0.7):
    """Environment steps at the first evaluation with success_rate >= threshold.

    This is the sample-efficiency metric of the proposal. Returns nan if the threshold
    is never reached, so runs that never get there show up as missing, not as zero.
    """
    steps = np.asarray(steps)
    reached = np.flatnonzero(np.asarray(success_rate) >= threshold)
    return float(steps[reached[0]]) if len(reached) else float("nan")
