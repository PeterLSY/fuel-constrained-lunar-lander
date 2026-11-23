import json

from fuel_lander.evaluation.stats import read_evaluations
from scripts import sb3_dqn_baseline, summarize_runs


def test_dqn_baseline_keeps_best_checkpoint(tmp_path):
    out = tmp_path / "sb3_dqn_seed0"
    sb3_dqn_baseline.main(
        ["--total-steps", "1024", "--eval-every", "512", "--eval-episodes", "2",
         "--out-dir", str(out)]
    )  # fmt: skip
    for name in ["progress.csv", "evaluations.csv", "model.zip", "best_model.zip", "eval.json"]:
        assert (out / name).exists(), name
    assert read_evaluations(out / "evaluations.csv")["steps"].tolist() == [512, 1024]

    with open(out / "eval.json") as f:
        results = json.load(f)
    for section in (results, results["best"]):
        assert section["greedy"]["n_episodes"] == 2
        assert set(section) >= {"sampled", "greedy"}

    # no tank on the original env, so the violation rate is not defined
    for model in ("final", "best"):
        group = summarize_runs.summarize_group([out], "greedy", model=model)
        assert group["summary"]["success_rate"]["n"] == 1
