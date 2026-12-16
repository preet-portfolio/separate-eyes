import io
import subprocess
import sys
import tarfile

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from mini import houses as H
from mini.model import Model, train_flops
from mini.run import OUTPUTS, config_for, plan, settings_for
from mini.train import Evaluator, Settings, batch, train_ladder

BOX = dict(left=10, top=8, width=6, height=12)


def fake_archive(path, photos):
    """Same layout as SVHN: numbered PNGs plus a MATLAB file of boxes, where digit 0 is stored as 10."""
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        ref = h5py.special_dtype(ref=h5py.Reference)
        names = f.create_dataset("digitStruct/name", (len(photos), 1), dtype=ref)
        boxes = f.create_dataset("digitStruct/bbox", (len(photos), 1), dtype=ref)
        for i, (_, digits) in enumerate(photos):
            text = np.array([[ord(c)] for c in f"{i + 1}.png"], np.uint16)
            names[i, 0] = f.create_dataset(f"#refs#/n{i}", data=text).ref
            g = f.create_group(f"#refs#/b{i}")
            boxes[i, 0] = g.ref
            for key in ("label", "left", "top", "width", "height"):
                vals = [float(10 if d == 0 else d) if key == "label" else float(BOX[key] + (j * 7 if key == "left" else 0))
                        for j, d in enumerate(digits)]
                if len(vals) == 1:
                    g.create_dataset(key, data=[[vals[0]]])
                else:
                    d = g.create_dataset(key, (len(vals), 1), dtype=ref)
                    for j, v in enumerate(vals):
                        d[j, 0] = f.create_dataset(f"#refs#/v{i}{key}{j}", data=[[v]]).ref
    with tarfile.open(path, "w:gz") as t:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        for i, (img, _) in enumerate(photos):
            b = io.BytesIO()
            Image.fromarray(img).save(b, "PNG")
            add(f"train/{i + 1}.png", b.getvalue())
        add("train/digitStruct.mat", buf.getvalue())


def test_prepare_crops_to_the_number_and_reads_labels(tmp_path):
    img = np.zeros((40, 80, 3), np.uint8)
    img[8:20, 10:30] = (200, 0, 0)               # the number
    img[:, 60:] = (0, 0, 255)                    # far away: must be cropped out
    photos = [(img, [4, 0, 7]), (img, [5]), (img, [1, 2, 3, 4, 5, 6])]
    fake_archive(tmp_path / "train.tar.gz", photos)
    out = tmp_path / "out.npz"
    subprocess.run([sys.executable, "-I", "scripts/prepare_houses.py", tmp_path / "train.tar.gz", out], check=True)
    d = np.load(out)
    assert d["images"].shape == (2, 64, 64, 3) and d["images"].dtype == np.uint8   # six digits: left out
    assert d["digits"].tolist() == [[4, 0, 7, -1, -1], [5, -1, -1, -1, -1]]
    assert (d["images"][0][32, 32] == (200, 0, 0)).all()
    assert d["images"][0][..., 2].max() == 0


@pytest.fixture
def photos(tmp_path, monkeypatch):
    r = np.random.default_rng(0)
    for split, n in (("train", 50), ("test", 30)):
        digits = r.integers(0, 10, (n, 5))
        for row, k in zip(digits, r.integers(1, 6, n)):
            row[k:] = -1
        np.savez(tmp_path / f"houses-{split}.npz", images=r.integers(0, 256, (n, 64, 64, 3), np.uint8), digits=digits)
    monkeypatch.setattr(H, "FOLDER", tmp_path)
    H.load.cache_clear()
    yield
    H.load.cache_clear()


def number(words):
    return [int(w) for w in words if w.isdigit()]


def test_training_rows_pair_each_photo_with_its_own_number(photos):
    train = H.load("train")
    b = H.image_batch(np.random.default_rng(1), 20)
    for img, toks, mask in zip(b.images, b.tokens, b.mask):
        i = next(i for i, t in enumerate(train.images) if (t == img).all())
        assert number(H.decode(toks)) == [d for d in train.digits[i] if d >= 0]
        scored = H.decode(toks[1:][mask])
        assert scored[-1] == "." and "?" not in scored and "<pad>" not in scored


def test_training_never_draws_test_photos(photos):
    test = {i.tobytes() for i in H.load("test").images}
    b = H.image_batch(np.random.default_rng(1), 200)
    assert not test & {i.tobytes() for i in b.images}


def test_scoring_uses_each_test_photo_once(photos):
    e = H.vqa_eval(np.random.default_rng(2), 1000)
    assert len(e.images) == 30 and len({i.tobytes() for i in e.images}) == 30
    for toks, start, n in zip(e.tokens, e.ans_start, e.ans_len):
        words = H.decode(toks)
        assert words[start - 1] == "?" and words[start + n - 1] == "."     # a number cut short is wrong
        assert all(w.isdigit() for w in words[start:start + n - 1])


def test_text_rows_are_packed_and_text_questions_can_be_answered_from_the_text(photos):
    t = H.text_batch(np.random.default_rng(3), 4)
    assert t.shape == (4, H.LEVEL.textonly_len + 1) and (t != 0).all()
    e = H.text_eval(np.random.default_rng(3), 8)
    for toks, start, n in zip(e.tokens, e.ans_start, e.ans_len):
        words = H.decode(toks)
        answer = words[start:start + n]
        assert words[2:2 + n] == answer and answer[-1] == "."


def test_house_numbers_train_and_score_end_to_end(photos):
    s = Settings(image_rows=4, text_rows=4, warmup=2, device="cpu", compile=False, eval_rows=20, level="houses")
    assert batch(0, 0, s)[0].images.shape == (4, 64, 64, 3)
    assert set(Evaluator(s).vqa.qtype) == {0}
    cfg = config_for("in_fusion", "houses")
    rec = train_ladder(cfg, 0, [3.5 * train_flops(cfg, 4, 4)], s)[0]
    assert set(rec["vqa"]) == {"digits"} and rec["avg_vqa"] == rec["vqa"]["digits"]


def test_house_runs_have_their_own_results_and_three_seeds_per_design():
    assert OUTPUTS["houses"] not in {p for n, p in OUTPUTS.items() if n != "houses"}
    assert settings_for("houses").level == "houses"
    jobs = plan("houses")
    assert len(jobs) == 9 and len({(j.design, j.seed) for j in jobs}) == 9 and len({j.budgets for j in jobs}) == 1
