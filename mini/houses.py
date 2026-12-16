"""Real photos of house numbers (SVHN). The only question is "what is the number?".

Offers the same functions as data.py, so training and scoring work the same way. Make the two files
it reads with scripts/prepare_houses.py.
"""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .data import BOS, EvalSet, ImageBatch, _pad_rows

FOLDER = Path("data")
QTYPES = ["digits"]
MAX_DIGITS = 5


class Level(NamedTuple):
    vocab: list
    text_len: int       # <bos> q digits ? + five digits; the final "." is only ever predicted
    textonly_len: int   # 64 vision tokens + text_len


LEVEL = Level(["<pad>", "<bos>", ".", "q", "?", "digits", *map(str, range(10))], 9, 73)
_ID = {w: i for i, w in enumerate(LEVEL.vocab)}


class Photos(NamedTuple):
    images: np.ndarray
    digits: np.ndarray  # five columns, -1 where the number is shorter


@lru_cache
def load(split):
    with np.load(FOLDER / f"houses-{split}.npz") as d:
        return Photos(d["images"], d["digits"])


def encode(words):
    return [_ID[w] for w in words]


def decode(ids, level=LEVEL):
    return [level.vocab[i] for i in ids]


def _answer(digits):
    return [str(d) for d in digits if d >= 0] + ["."]


ASK = ["q", "digits", "?"]


def image_batch(rng, n, kind="mixed", level=LEVEL):
    """Photos with their numbers. Training rows ("mixed") come from the training photos only;
    "caption" rows, used for the held-out loss, come from the test photos."""
    photos = load("test" if kind == "caption" else "train")
    pick = rng.integers(0, len(photos.images), n)
    rows, mask = [], np.zeros((n, level.text_len), bool)
    for i, digits in enumerate(photos.digits[pick]):
        answer = _answer(digits)
        rows.append([BOS] + encode(ASK + answer))
        mask[i, len(ASK):len(ASK) + len(answer)] = True
    return ImageBatch(photos.images[pick], _pad_rows(rows, level.text_len + 1), mask)


def _random_number(rng):
    return _answer(rng.integers(0, 10, rng.integers(1, MAX_DIGITS + 1)))


def text_batch(rng, n, level=LEVEL):
    """Text-only rows: made-up numbers, each followed by the question about it."""
    rows = []
    for _ in range(n):
        row = []
        while len(row) < level.textonly_len + 1:
            number = _random_number(rng)
            row += [BOS] + encode(["digits"] + number + ASK + number)
        rows.append(row[:level.textonly_len + 1])
    return np.array(rows, np.int64)


def _eval_set(images, rows, answers, length):
    return EvalSet(images, _pad_rows([r + encode(a) for r, a in zip(rows, answers)], length + 1),
                   np.array([len(r) for r in rows]), np.array([len(a) for a in answers]), np.zeros(len(rows), int))


def vqa_eval(rng, n, level=LEVEL):
    """Each test photo at most once. The whole number must be right, including where it ends."""
    photos = load("test")
    pick = rng.permutation(len(photos.images))[:n]
    answers = [_answer(d) for d in photos.digits[pick]]
    return _eval_set(photos.images[pick], [[BOS] + encode(ASK)] * len(pick), answers, level.text_len)


def text_eval(rng, n, level=LEVEL):
    answers = [_random_number(rng) for _ in range(n)]
    return _eval_set(None, [[BOS] + encode(["digits"] + a + ASK) for a in answers], answers, level.textonly_len)
