import hashlib

import numpy as np
import pytest
import torch

from mini import data as D
from mini.model import Config, Model, train_flops
from mini.run import OUTPUTS, config_for, plan, settings_for
from mini.train import Evaluator, Settings, batch, train_ladder

ORIGINAL = "1f8686e0aa9587b7e98c511018108c223dafff588af564b6818fcfbb8c7fbd5e"


def rng(s=0):
    return np.random.default_rng(s)


def test_the_original_test_is_unchanged_to_the_last_byte():
    r, h = rng([7, 3]), hashlib.sha256()
    b, c = D.image_batch(r, 40), D.image_batch(r, 10, kind="caption")
    t, e, f = D.text_batch(r, 10), D.vqa_eval(r, 25), D.text_eval(r, 10)
    for a in (*b, *c, t, e.images, *e[1:], *f[1:]):
        h.update(np.ascontiguousarray(a).tobytes())
    assert h.hexdigest() == ORIGINAL


def test_hard_scenes_have_more_objects_longer_numbers_and_no_overlaps():
    counts = set()
    for s in D.sample_scenes(rng(), 400, D.HARD):
        counts.add(len(s.objects))
        assert len({o.shape for o in s.objects}) == len(s.objects)
        assert len(s.digits) == 5
        assert s.digit_cell % 4 < 3      # the number needs the cell to its right as well
        used = [o.cell for o in s.objects] + [s.digit_cell, s.digit_cell + 1]
        assert len(set(used)) == len(used) and max(used) < 16
    assert counts == {5, 6, 7, 8}


def test_hard_pictures_paint_each_object_inside_its_own_cell():
    for s in D.sample_scenes(rng(1), 100, D.HARD):
        s = s._replace(contrast=1.0)
        img = D.render([s], noise=0, level=D.HARD)[0].astype(int)
        for o in s.objects:
            r, c = divmod(o.cell, 4)
            cell = img[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]
            everywhere = (img == np.array(D.HARD.rgb[o.color])).all(-1).sum()
            inside = (cell == np.array(D.HARD.rgb[o.color])).all(-1).sum()
            same_colour = sum(p.color == o.color for p in s.objects)
            assert inside >= 40
            assert same_colour > 1 or inside == everywhere


def test_hard_shapes_look_different_from_each_other():
    masks = D.HARD.masks
    assert len(masks) == len(D.HARD.shapes) == 8
    for i in range(8):
        for j in range(i):
            assert (masks[i] != masks[j]).sum() >= 12


def test_hard_number_changes_only_its_two_cells():
    s = D.sample_scenes(rng(2), 1, D.HARD)[0]
    t = s._replace(digits=tuple((d + 1) % 10 for d in s.digits))
    diff = (D.render([s], noise=0, level=D.HARD)[0] != D.render([t], noise=0, level=D.HARD)[0]).any(-1)
    r, c = divmod(s.digit_cell, 4)
    assert diff[:, (c + 1) * 16:].any()
    diff[r * 16:(r + 1) * 16, c * 16:(c + 2) * 16] = False
    assert not diff.any()


def test_hard_rows_fit_without_cutting_anything_off():
    b = D.image_batch(rng(4), 400, level=D.HARD)
    assert b.tokens.shape == (400, D.HARD.text_len + 1)
    for toks in b.tokens:
        words = [w for w in D.decode(toks, D.HARD) if w != "<pad>"]
        assert words[-1] == "."
        if words[1] == "q":
            assert words.count("q") == 5
        else:
            assert words.count("digits") == 1
    t = D.text_batch(rng(5), 8, D.HARD)
    assert t.shape == (8, D.HARD.textonly_len + 1) and (t != D.PAD).all()


def test_hard_questions_point_at_their_answers():
    e = D.vqa_eval(rng(6), 50, D.HARD)
    for toks, start, n, qt in zip(e.tokens, e.ans_start, e.ans_len, e.qtype):
        words = D.decode(toks, D.HARD)
        assert words[start - 1] == "?" and words[start + n] == "."
        assert n == (5 if D.QTYPES[qt] == "digits" else 1)


@pytest.mark.parametrize("design", ["encoder", "encoder_free", "in_fusion"])
def test_models_for_the_hard_level_accept_its_rows(design):
    cfg = config_for(design, "hard")
    b = D.image_batch(rng(), 2, level=D.HARD)
    m = Model(cfg)
    out = m(torch.from_numpy(b.tokens[:, :-1]), torch.from_numpy(b.images))
    assert out.shape == (2, D.HARD.text_len, len(D.HARD.vocab))
    assert m(torch.from_numpy(D.text_batch(rng(), 2, D.HARD)[:, :-1])).shape[1] == D.HARD.textonly_len
    assert train_flops(cfg, 1, 1) > train_flops(Config(design=design), 1, 1)


def test_training_and_scoring_use_the_chosen_level():
    s = Settings(image_rows=4, text_rows=4, warmup=2, device="cpu", compile=False, eval_rows=20, level="hard")
    assert batch(0, 0, s)[0].tokens.shape[1] == D.HARD.text_len + 1
    assert Evaluator(s).vqa.ans_len.max() == 5
    cfg = config_for("in_fusion", "hard")
    rec = train_ladder(cfg, 0, [3.5 * train_flops(cfg, 4, 4)], s)[0]
    assert rec["steps"] == 3 and set(rec["vqa"]) == set(D.QTYPES)


def test_hard_runs_never_mix_with_the_original_results():
    assert len({OUTPUTS["main"], OUTPUTS["hard"], OUTPUTS["hard-pilot"]}) == 3
    assert OUTPUTS["main"] == OUTPUTS["lr"]
    assert settings_for("main").level == settings_for("lr").level == "easy"
    assert settings_for("hard").level == settings_for("hard-pilot").level == "hard"


def test_pilot_uses_only_the_scratch_encoder_and_a_seed_the_comparison_never_uses():
    pilot, hard = plan("hard-pilot"), plan("hard")
    assert {j.design for j in pilot} == {"encoder"}
    assert not {j.seed for j in pilot} & {j.seed for j in hard}
    assert {(j.design, j.seed) for j in hard} == {(d, s) for d in ("encoder", "encoder_free", "in_fusion")
                                                 for s in range(3)}
    assert len({j.budgets for j in hard}) == 1


def test_hard_pictures_range_from_clear_to_faint():
    contrast = [s.contrast for s in D.sample_scenes(rng(8), 500, D.HARD)]
    low, high = D.HARD.contrast
    assert 0 < low < 0.2 and high == 1
    assert low <= min(contrast) < low + 0.05 and high - 0.05 < max(contrast) <= high
    assert {s.contrast for s in D.sample_scenes(rng(8), 50)} == {1.0}     # the original level stays clear


def test_lower_contrast_moves_everything_towards_the_background():
    s = D.sample_scenes(rng(9), 1, D.HARD)[0]
    def gap(c):
        img = D.render([s._replace(contrast=c)], noise=0, level=D.HARD)[0].astype(float)
        return abs(img - s.background).max()
    assert gap(0.5) == pytest.approx(gap(1.0) / 2, abs=1)
    assert gap(0.1) > 0


def test_pilot_goes_as_far_as_the_comparison():
    assert plan("hard-pilot")[0].budgets == plan("hard")[0].budgets
