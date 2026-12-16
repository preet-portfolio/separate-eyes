import pytest

from mini.plot import draw, own_rate, table


def row(design, lr, budget=1e12, seed=0, **vqa):
    vqa = vqa or {"color": 80.0, "digits": 40.0}
    return dict(design=design, seed=seed, budget=budget, lr=lr, vqa=vqa, avg_vqa=sum(vqa.values()) / len(vqa),
                avg_vqa_wrong_image=10.0, caption_loss=0.5, text_qa=90.0, text_loss=1.0)


def test_main_comparison_keeps_only_the_shared_rate():
    rows = [row("encoder", 0.003), row("encoder", 0.0015), row("in_fusion", 0.003)]
    assert own_rate("main", rows) == [rows[0], rows[2]]


@pytest.mark.parametrize("name", ["hard", "houses"])
def test_new_comparisons_keep_each_design_at_its_own_rate(name):
    rows = [row("encoder", 0.0015), row("encoder", 0.003), row("encoder_free", 0.003), row("in_fusion", 0.003)]
    assert own_rate(name, rows) == [rows[0], rows[2], rows[3]]


def titles(fig):
    return [ax.get_title(loc="left") for ax in fig.axes]


def test_drawn_result_has_a_panel_per_measure(tmp_path):
    fig = draw([row("encoder", 0.0015), row("encoder_free", 0.003)], tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 0
    assert len(titles(fig)) == 3


def test_one_question_type_is_not_drawn_twice(tmp_path):
    # On house numbers the average and the number score are the same thing.
    fig = draw([row("encoder", 0.0015, digits=40.0)], tmp_path / "c.png")
    assert len(titles(fig)) == 2
    assert "All picture questions" not in " ".join(titles(fig))


def test_one_question_type_has_one_column(capsys):
    table([row("encoder", 0.0015, digits=40.0)])
    header = capsys.readouterr().out.splitlines()[0]
    assert "digits" in header and "VQA" not in header
