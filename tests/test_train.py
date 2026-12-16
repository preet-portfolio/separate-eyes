import numpy as np
import pytest
import torch

from mini import data as D
from mini.model import Config, train_flops
from mini.train import Evaluator, Settings, batch, lr_scale, train_ladder

TINY = Settings(image_rows=4, text_rows=4, warmup=2, device="cpu", compile=False, eval_rows=20)
TINY_CFG = dict(d=64, layers=4, head=16)


def test_learning_rate_warms_up_holds_then_decays_to_five_percent():
    lr = [lr_scale(s, warmup=10, total=100) for s in range(100)]
    assert lr[0] == pytest.approx(0.1) and lr[9] == 1
    assert set(lr[10:90]) == {1}
    assert all(a > b for a, b in zip(lr[90:], lr[91:]))
    assert lr[-1] == pytest.approx(0.05)


def test_every_step_has_its_own_data_and_seeds_differ():
    (a, ta), (b, tb), (c, tc) = batch(0, 5, TINY), batch(0, 5, TINY), batch(0, 6, TINY)
    assert (a.images == b.images).all() and (ta == tb).all()
    assert (a.images != c.images).any() and (ta != tc).any()
    assert (batch(1, 5, TINY)[0].images != a.images).any()


def one_hot(targets):
    return 50.0 * torch.nn.functional.one_hot(targets, len(D.VOCAB)).float()


class Oracle(torch.nn.Module):
    """Predicts the true next token, optionally getting the last digit of every number wrong."""

    def __init__(self, evaluator, miss_last_digit=False):
        super().__init__()
        self.ev, self.miss = evaluator, miss_last_digit
        self.rows = {}
        for s in (evaluator.vqa, evaluator.text_qa, evaluator.captions):
            for r in s.tokens:
                self.rows[tuple(r[:-1])] = r
        for r in evaluator.text:
            self.rows[tuple(r[:-1])] = r

    def forward(self, tokens, images=None):
        full = torch.tensor(np.array([self.rows[tuple(t)] for t in tokens.tolist()]))
        out = one_hot(full[:, 1:])
        if self.miss:
            for i, row in enumerate(full.tolist()):
                w = D.decode(row)
                for j in range(3, len(w) - 1):
                    if w[j - 3] == "?" and w[j].isdigit() and w[j - 1].isdigit():
                        out[i, j - 1] = one_hot(torch.tensor((row[j] - 10 + 1) % 10 + 10))
        return out


def test_perfect_model_scores_100_and_zero_loss():
    ev = Evaluator(TINY)
    r = ev(Oracle(ev))
    assert r["vqa"] == {q: 100.0 for q in D.QTYPES}
    assert r["avg_vqa"] == 100 and r["text_qa"] == 100
    assert r["caption_loss"] < 1e-3 and r["text_loss"] < 1e-3


def test_one_wrong_digit_makes_the_whole_number_wrong():
    ev = Evaluator(TINY)
    r = ev(Oracle(ev, miss_last_digit=True))
    assert r["vqa"]["digits"] == 0
    assert r["vqa"]["color"] == 100
    assert r["avg_vqa"] == pytest.approx(80)


@pytest.mark.parametrize("design", ["encoder", "encoder_free", "in_fusion"])
def test_each_budget_is_spent_to_within_one_step(design):
    cfg = Config(design=design, **TINY_CFG)
    step = train_flops(cfg, TINY.image_rows, TINY.text_rows)
    budgets = [10.4 * step, 21.7 * step]
    recs = train_ladder(cfg, seed=0, budgets=budgets, settings=TINY)
    assert [r["budget"] for r in recs] == budgets
    for r in recs:
        assert 0 <= r["budget"] - r["flops"] < step
        assert r["flops"] == r["steps"] * step


def test_decaying_a_checkpoint_does_not_disturb_the_run_it_came_from():
    cfg = Config(design="in_fusion", **TINY_CFG)
    step = train_flops(cfg, TINY.image_rows, TINY.text_rows)
    alone = train_ladder(cfg, seed=0, budgets=[20 * step], settings=TINY)
    both = train_ladder(cfg, seed=0, budgets=[10 * step, 20 * step], settings=TINY)
    assert both[-1]["caption_loss"] == pytest.approx(alone[-1]["caption_loss"], rel=1e-5)
    assert both[0]["caption_loss"] != both[1]["caption_loss"]


def test_training_lowers_the_loss():
    cfg = Config(design="encoder_free", **TINY_CFG)
    step = train_flops(cfg, TINY.image_rows, TINY.text_rows)
    short, longer = train_ladder(cfg, seed=0, budgets=[2 * step, 60 * step], settings=TINY)
    assert longer["text_loss"] < short["text_loss"] - 0.5
