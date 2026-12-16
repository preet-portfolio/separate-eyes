import numpy as np
from mini import data as D


def rng(s=0):
    return np.random.default_rng(s)


def test_shapes_in_a_scene_are_distinct_and_cells_never_collide():
    for s in D.sample_scenes(rng(), 300):
        shapes = [o.shape for o in s.objects]
        cells = [o.cell for o in s.objects] + [s.digit_cell]
        assert 2 <= len(shapes) <= 4
        assert len(set(shapes)) == len(shapes)
        assert len(set(cells)) == len(cells)


def test_render_paints_each_object_in_its_colour_inside_its_cell():
    for s in D.sample_scenes(rng(1), 50):
        img = D.render([s], noise=0)[0].astype(int)
        for o in s.objects:
            r, c = divmod(o.cell, 3)
            cell = img[r * 21:(r + 1) * 21, c * 21:(c + 1) * 21]
            hits = (cell == np.array(D.COLOR_RGB[o.color])).all(-1).sum()
            assert hits >= 40


def test_changing_only_the_digits_changes_only_the_digit_cell():
    s = D.sample_scenes(rng(2), 1)[0]
    t = s._replace(digits=tuple((d + 1) % 10 for d in s.digits))
    diff = (D.render([s], noise=0)[0] != D.render([t], noise=0)[0]).any(-1)
    r, c = divmod(s.digit_cell, 3)
    assert diff.any()
    diff[r * 21:(r + 1) * 21, c * 21:(c + 1) * 21] = False
    assert not diff.any()


def test_caption_lists_objects_in_reading_order_then_digits():
    s = D.Scene((D.Obj(0, 1, 8, 0, 0), D.Obj(2, 3, 1, 0, 0)), (4, 0, 7), 5, 0, 0, 30)
    assert D.caption(s) == [
        D.COLORS[3], D.SHAPES[2], D.CELLS[1], ".",
        D.COLORS[1], D.SHAPES[0], D.CELLS[8], ".",
        "digits", "4", "0", "7", D.CELLS[5], "."]


def test_question_answers_agree_with_the_scene():
    s = D.Scene((D.Obj(0, 1, 8, 0, 0), D.Obj(2, 1, 1, 0, 0)), (4, 0, 7), 5, 0, 0, 30)
    qs = D.questions(s, rng())
    assert set(qs) == set(D.QTYPES)
    assert qs["digits"][1] == ["4", "0", "7"]
    by_shape = {D.SHAPES[o.shape]: o for o in s.objects}
    assert qs["color"][1] == [D.COLORS[by_shape[qs["color"][0][2]].color]]
    assert qs["where"][1] == [D.CELLS[by_shape[qs["where"][0][2]].cell]]
    cell = D.CELLS.index(qs["what"][0][2])
    assert qs["what"][1] == [D.SHAPES[next(o.shape for o in s.objects if o.cell == cell)]]
    asked = D.COLORS.index(qs["count"][0][2])
    assert qs["count"][1] == [str(sum(o.color == asked for o in s.objects))]


def test_where_and_what_never_ask_about_the_same_object():
    r = rng(3)
    for s in D.sample_scenes(r, 200):
        q = D.questions(s, r)
        assert q["where"][0][2] != q["what"][1][0]


def test_image_batch_scores_only_answers_in_question_rows_and_never_padding():
    b = D.image_batch(rng(4), 16)
    assert b.images.shape == (16, 64, 64, 3) and b.tokens.shape == (16, D.TEXT_LEN + 1)
    assert not b.mask[b.tokens[:, 1:] == D.PAD].any()
    seen = set()
    for toks, mask in zip(b.tokens, b.mask):
        words = D.decode(toks)
        if words[1] == "q":
            seen.add("qa")
            assert D.decode(toks[1:][mask])[0] != "q" and "?" not in D.decode(toks[1:][mask])
        else:
            seen.add("caption")
            assert mask.sum() == (toks[1:] != D.PAD).sum()
    assert seen == {"qa", "caption"}


def test_text_batch_is_fully_packed():
    t = D.text_batch(rng(5), 8)
    assert t.shape == (8, D.TEXTONLY_LEN + 1)
    assert (t != D.PAD).all()


def test_batches_repeat_for_a_seed_and_differ_between_seeds():
    a, b, c = (D.image_batch(rng(s), 4) for s in (7, 7, 8))
    assert (a.images == b.images).all() and (a.tokens == b.tokens).all()
    assert (a.images != c.images).any()


def test_vqa_eval_rows_hold_one_question_and_point_at_its_answer():
    e = D.vqa_eval(rng(6), 25)
    for toks, start, n, qt in zip(e.tokens, e.ans_start, e.ans_len, e.qtype):
        words = D.decode(toks)
        assert words.count("q") == 1
        assert words[start - 1] == "?" and words[start + n] == "."
        assert n == (3 if D.QTYPES[qt] == "digits" else 1)
    assert np.bincount(e.qtype).tolist() == [5] * 5


def test_text_eval_rows_contain_the_description_before_the_question():
    e = D.text_eval(rng(6), 10)
    for toks, start in zip(e.tokens, e.ans_start):
        words = D.decode(toks)
        assert "digits" in words[:words.index("q")]
        assert words[start - 1] == "?"
