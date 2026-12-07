import csv

import numpy as np
import pytest

from fuel_lander.evaluation.callbacks import EVAL_COLUMNS
from scripts import make_figures


def write_run(run_dir, n_rows=4, success=0.5, finished=True):
    """A run directory with the two logs, n_rows rows each."""
    run_dir.mkdir(parents=True)
    with open(run_dir / "evaluations.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(EVAL_COLUMNS)
        for i in range(n_rows):
            writer.writerow([1000 * (i + 1), success, 100.0, 80.0 + i, 0.1, 0.0, 0.5])
    with open(run_dir / "progress.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["steps", "mean_return", "mean_cost", "lambda", "time"])
        for i in range(n_rows):
            writer.writerow([500 * (i + 1), 100.0, 90.0 - i, 0.1 * i, 1.0])
    if finished:
        (run_dir / "eval.json").write_text("{}")


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_figures.plt.switch_backend("Agg")
    return tmp_path


def test_find_runs_prefers_models_and_skips_unfinished_runs(workdir):
    write_run(workdir / "runs" / "agent_seed0")
    write_run(workdir / "runs" / "agent_seed1")
    write_run(workdir / "runs" / "agent_seed2", finished=False)  # still training
    found = make_figures.find_runs("agent")
    assert [p.replace("\\", "/") for p in found] == ["runs/agent_seed0", "runs/agent_seed1"]

    write_run(workdir / "models" / "agent_seed0")
    found = make_figures.find_runs("agent")
    assert [p.replace("\\", "/") for p in found] == ["models/agent_seed0"]
    assert make_figures.find_runs("other") == []
    # "agent" must not pick up the runs of "agent_shield"
    write_run(workdir / "models" / "agent_shield_seed0")
    assert len(make_figures.find_runs("agent")) == 1


def test_curves_have_one_row_per_seed(workdir):
    write_run(workdir / "models" / "agent_seed0", n_rows=4, success=0.2)
    write_run(workdir / "models" / "agent_seed1", n_rows=3, success=0.6)  # a shorter log
    run_dirs = make_figures.find_runs("agent")

    steps, success = make_figures.eval_curves(run_dirs, "success_rate")
    assert steps.tolist() == [1000, 2000, 3000]
    np.testing.assert_allclose(success, [[0.2] * 3, [0.6] * 3])

    steps, lam = make_figures.progress_curves(run_dirs, "lambda")
    assert steps.tolist() == [500, 1000, 1500]
    np.testing.assert_allclose(lam, [[0.0, 0.1, 0.2]] * 2)


def test_comparison_writes_a_figure(workdir, monkeypatch):
    monkeypatch.setattr(make_figures, "OUT_DIR", workdir / "figures")
    for seed in range(3):
        write_run(workdir / "models" / f"plain_seed{seed}", success=0.2 * seed)
        write_run(workdir / "models" / f"lag_seed{seed}", success=0.3 * seed)
    agents = [
        ("plain", "PPO", make_figures.BLUE, "-", True),
        ("lag", "PPO-Lagrangian", make_figures.ORANGE, "--", False),
    ]
    make_figures.comparison(agents, "test.png")
    assert (workdir / "figures" / "test.png").stat().st_size > 0

    # one agent without runs: no figure, and no error
    make_figures.comparison(agents + [("missing", "x", "black", "-", True)], "skipped.png")
    assert not (workdir / "figures" / "skipped.png").exists()


def test_main_skips_what_is_not_there(workdir, monkeypatch, capsys):
    monkeypatch.setattr(make_figures, "OUT_DIR", workdir / "figures")
    for name in ("ppo_lag_tank100_d70_cutoff_wind5", "sac_lag_tank100_d70_cutoff_wind5"):
        for seed in range(2):
            write_run(workdir / "models" / f"{name}_seed{seed}")
    make_figures.main()
    # only the lambda figure has all of its runs
    assert [p.name for p in (workdir / "figures").iterdir()] == ["lambda.png"]
    assert capsys.readouterr().out.count("skipped") == 4
