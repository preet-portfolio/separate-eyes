import json

import pytest

from mini.model import DESIGNS
from mini.run import Job, plan, run_jobs, summarise
from mini.train import Settings

TINY = Settings(image_rows=2, text_rows=2, warmup=2, device="cpu", compile=False, eval_rows=10)


def job(design, seed=0, lr=3e-3):
    return Job(design=design, seed=seed, lr=lr, budgets=(3e9, 6e9))


def test_an_interrupted_experiment_resumes_without_repeating_finished_jobs(tmp_path):
    out = tmp_path / "runs.jsonl"
    run_jobs([job("encoder")], out, TINY)
    first = out.read_text()
    assert len(first.splitlines()) == 2
    run_jobs([job("encoder"), job("in_fusion")], out, TINY)
    assert out.read_text().startswith(first)
    designs = [json.loads(l)["design"] for l in out.read_text().splitlines()]
    assert designs == ["encoder", "encoder", "in_fusion", "in_fusion"]


def test_the_same_design_at_another_learning_rate_is_a_new_job(tmp_path):
    out = tmp_path / "runs.jsonl"
    run_jobs([job("encoder"), job("encoder", lr=1e-3)], out, TINY)
    assert [json.loads(l)["lr"] for l in out.read_text().splitlines()] == [3e-3, 3e-3, 1e-3, 1e-3]


def test_summary_averages_over_seeds_and_reports_the_spread():
    rows = [dict(design="encoder", budget=1.0, lr=3e-3, seed=s, avg_vqa=v, vqa={"digits": d})
            for s, v, d in [(0, 50.0, 10.0), (1, 60.0, 30.0), (2, 70.0, 20.0)]]
    s = summarise(rows, lambda r: r["avg_vqa"])
    assert s[("encoder", 1.0)] == pytest.approx((60.0, 50.0, 70.0))
    d = summarise(rows, lambda r: r["vqa"]["digits"])
    assert d[("encoder", 1.0)] == pytest.approx((20.0, 10.0, 30.0))


def test_adding_a_budget_later_runs_only_that_budget_and_after_untouched_jobs(tmp_path):
    out = tmp_path / "runs.jsonl"
    run_jobs([job("encoder")], out, TINY)
    wider = [job(d)._replace(budgets=(3e9, 4.5e9, 6e9)) for d in ("encoder", "in_fusion")]
    run_jobs(wider, out, TINY)
    got = [(r["design"], r["budget"]) for r in map(json.loads, out.read_text().splitlines())]
    assert got == [("encoder", 3e9), ("encoder", 6e9),
                   ("in_fusion", 3e9), ("in_fusion", 4.5e9), ("in_fusion", 6e9),
                   ("encoder", 4.5e9)]


def test_learning_rate_check_tries_the_scratch_encoder_at_a_still_lower_rate():
    """It scored best at the lowest shared rate, so that rate might not have been its best."""
    tried = {d: sorted(j.lr / 3e-3 for j in plan("lr") if j.design == d) for d in DESIGNS}
    assert tried["encoder"] == pytest.approx([0.25, 0.5, 2])
    assert tried["encoder_free"] == tried["in_fusion"] == pytest.approx([0.5, 2])
