"""Generated scenes: coloured shapes plus a small printed number, with captions and questions.

Stands in for the paper's MetaCLIP captions (image-text), Nemotron-CC (text) and Cambrian
VQA suite. "digits" plays the role of the OCR questions, where the paper sees the largest gap.

There are two levels. EASY is the original test. HARD keeps the picture size but has more, smaller
objects, a longer number, and pictures that range from clear to faint under heavy grain, because
every design ended up at about 99% on EASY.
"""
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np

QTYPES = ["color", "what", "where", "count", "digits"]
PAD, BOS = 0, 1
IMG = 64


@dataclass(frozen=True)
class Level:
    name: str
    side: int           # the picture is a side x side grid of cells
    cell: int           # cell size in pixels
    glyph: int          # object size in pixels
    objects: tuple      # fewest and most objects
    digits: int         # length of the printed number
    number_cells: int   # neighbouring cells the number takes up
    colors: tuple
    rgb: tuple
    shapes: tuple
    cells: tuple
    text_len: int       # text tokens after an image
    textonly_len: int   # length of a text-only row (64 vision tokens + text_len)
    noise: float = 12               # strength of the grain, out of 255
    background: tuple = (10, 50)    # darkest and lightest grey behind the objects
    contrast: tuple = (1.0, 1.0)    # faintest and clearest picture; 1 is full colour

    @cached_property
    def vocab(self):
        return ["<pad>", "<bos>", ".", "q", "?", "digits", "color", "what", "where", "count",
                *map(str, range(10)), *self.colors, *self.shapes, *self.cells]

    @cached_property
    def ids(self):
        return {w: i for i, w in enumerate(self.vocab)}

    @cached_property
    def masks(self):
        return _shape_masks(self.glyph)[:len(self.shapes)]

    @property
    def number_width(self):
        return 6 * self.digits - 1


_COLORS = ("red", "green", "blue", "yellow", "purple", "cyan", "orange", "white")
_RGB = ((225, 60, 60), (60, 185, 80), (70, 100, 235), (235, 205, 60), (170, 80, 200), (70, 205, 215),
        (240, 135, 40), (215, 215, 215))
_SHAPES = ("circle", "square", "triangle", "cross", "ring", "diamond", "bar", "pillar")

EASY = Level("easy", side=3, cell=21, glyph=15, objects=(2, 4), digits=3, number_cells=1,
             colors=_COLORS[:6], rgb=_RGB[:6], shapes=_SHAPES[:6],
             cells=tuple(f"{r}-{c}" for r in ("top", "middle", "bottom") for c in ("left", "center", "right")),
             text_len=32, textonly_len=96)
HARD = Level("hard", side=4, cell=16, glyph=11, objects=(5, 8), digits=5, number_cells=2,
             colors=_COLORS, rgb=_RGB, shapes=_SHAPES,
             cells=tuple(f"r{r}-c{c}" for r in range(1, 5) for c in range(1, 5)),
             text_len=40, textonly_len=104, noise=40, background=(80, 120), contrast=(0.1, 1.0))
LEVELS = {"easy": EASY, "hard": HARD}

# Shorthands for the original level.
COLORS, COLOR_RGB, SHAPES, CELLS, VOCAB = map(list, (EASY.colors, EASY.rgb, EASY.shapes, EASY.cells, EASY.vocab))
TEXT_LEN, TEXTONLY_LEN = EASY.text_len, EASY.textonly_len


class Obj(NamedTuple):
    shape: int
    color: int
    cell: int
    dx: int
    dy: int


class Scene(NamedTuple):
    objects: tuple
    digits: tuple
    digit_cell: int
    digit_dx: int
    digit_dy: int
    background: int
    contrast: float = 1.0


class ImageBatch(NamedTuple):
    images: np.ndarray
    tokens: np.ndarray
    mask: np.ndarray    # which next-token targets count towards the loss


class EvalSet(NamedTuple):
    images: np.ndarray | None
    tokens: np.ndarray
    ans_start: np.ndarray
    ans_len: np.ndarray
    qtype: np.ndarray


def encode(words, level=EASY):
    return [level.ids[w] for w in words]


def decode(ids, level=EASY):
    return [level.vocab[i] for i in ids]


def _shape_masks(size):
    """Square boolean masks. Proportions follow the original 15-pixel shapes (R = 7)."""
    y, x = np.mgrid[:size, :size] - size // 2
    r2, R = x * x + y * y, size // 2
    inner = round(4 * R / 7)
    arm = round(2 * R / 7)
    box = -(-6 * R // 7)  # rounded up, so a small square is not mistaken for a circle
    return [
        r2 <= R * R,
        (abs(x) <= box) & (abs(y) <= box),
        (y <= R - 1) & (2 * abs(x) <= y + R),
        ((abs(x) <= arm) | (abs(y) <= arm)) & (abs(x) <= R) & (abs(y) <= R),
        (r2 <= R * R) & (r2 >= inner * inner),
        abs(x) + abs(y) <= R,
        (abs(y) <= arm + 1) & (abs(x) <= R),
        (abs(x) <= arm + 1) & (abs(y) <= R),
    ]


_FONT = ["01110 10001 10011 10101 11001 10001 01110", "00100 01100 00100 00100 00100 00100 01110",
         "01110 10001 00001 00010 00100 01000 11111", "11111 00010 00100 00010 00001 10001 01110",
         "00010 00110 01010 10010 11111 00010 00010", "11111 10000 11110 00001 00001 10001 01110",
         "00110 01000 10000 11110 10001 10001 01110", "11111 00001 00010 00100 01000 01000 01000",
         "01110 10001 10001 01110 10001 10001 01110", "01110 10001 10001 01111 00001 00010 01100"]
_DIGITS = [np.array([[c == "1" for c in row] for row in g.split()]) for g in _FONT]


def _number_cell(free, level):
    """First free cell with enough free cells to its right, or None."""
    for c in free:
        span = range(c, c + level.number_cells)
        if c % level.side + level.number_cells <= level.side and all(x in free for x in span):
            return int(c)


def sample_scenes(rng, n, level=EASY):
    L, out = level, []
    for _ in range(n):
        k = int(rng.integers(L.objects[0], L.objects[1] + 1))
        shapes = rng.permutation(len(L.shapes))[:k]
        number = None
        while number is None:  # on HARD the leftover cells sometimes have no neighbouring pair
            cells = rng.permutation(len(L.cells))
            number = _number_cell(cells[k:], L)
        colors = rng.integers(0, len(L.colors), k)
        jit = rng.integers(0, L.cell - L.glyph + 1, (k, 2))
        objs = tuple(Obj(int(shapes[i]), int(colors[i]), int(cells[i]), int(jit[i, 0]), int(jit[i, 1]))
                     for i in range(k))
        s = Scene(objs, tuple(int(d) for d in rng.integers(0, 10, L.digits)), number,
                  int(rng.integers(0, L.number_cells * L.cell - L.number_width + 1)),
                  int(rng.integers(0, L.cell - 7 + 1)), int(rng.integers(*L.background)))
        if L.contrast != (1.0, 1.0):
            s = s._replace(contrast=float(rng.uniform(*L.contrast)))
        out.append(s)
    return out


def render(scenes, noise=None, rng=None, level=EASY):
    L = level
    noise = L.noise if noise is None else noise
    out = np.empty((len(scenes), IMG, IMG, 3), np.float32)
    for img, s in zip(out, scenes):
        img[:] = s.background
        for o in s.objects:
            r, c = divmod(o.cell, L.side)
            y, x = r * L.cell + o.dy, c * L.cell + o.dx
            img[y:y + L.glyph, x:x + L.glyph][L.masks[o.shape]] = L.rgb[o.color]
        r, c = divmod(s.digit_cell, L.side)
        y, x = r * L.cell + s.digit_dy, c * L.cell + s.digit_dx
        for i, d in enumerate(s.digits):
            img[y:y + 7, x + 6 * i:x + 6 * i + 5][_DIGITS[d]] = 245
        if s.contrast != 1:
            img[:] = s.background + s.contrast * (img - s.background)
    if noise:
        out += rng.standard_normal(out.shape, np.float32) * noise
    return out.clip(0, 255).astype(np.uint8)


def caption(s, level=EASY):
    L, words = level, []
    for o in sorted(s.objects, key=lambda o: o.cell):
        words += [L.colors[o.color], L.shapes[o.shape], L.cells[o.cell], "."]
    return words + ["digits", *map(str, s.digits), L.cells[s.digit_cell], "."]


def questions(s, rng, level=EASY):
    """One (question words, answer words) pair per type."""
    L = level
    a, b = rng.permutation(len(s.objects))[:2]
    what, where = s.objects[a], s.objects[b]  # different objects, so one cannot answer the other
    col = s.objects[rng.integers(len(s.objects))]
    if rng.random() < 0.7:
        asked = s.objects[rng.integers(len(s.objects))].color
    else:
        asked = int(rng.integers(len(L.colors)))
    return {
        "color": (["q", "color", L.shapes[col.shape], "?"], [L.colors[col.color]]),
        "what": (["q", "what", L.cells[what.cell], "?"], [L.shapes[what.shape]]),
        "where": (["q", "where", L.shapes[where.shape], "?"], [L.cells[where.cell]]),
        "count": (["q", "count", L.colors[asked], "?"], [str(sum(o.color == asked for o in s.objects))]),
        "digits": (["q", "digits", "?"], [str(d) for d in s.digits]),
    }


def _qa_words(s, rng, level):
    qs = questions(s, rng, level)
    words, scored = [], []
    for i in rng.permutation(len(QTYPES)):
        q, a = qs[QTYPES[i]]
        words += q + a + ["."]
        scored += [False] * len(q) + [True] * (len(a) + 1)
    return words, scored


def _pad_rows(rows, length):
    out = np.full((len(rows), length), PAD, np.int64)
    for dst, r in zip(out, rows):
        dst[:len(r)] = r
    return out


def image_batch(rng, n, kind="mixed", level=EASY):
    """Half captions, half question rows ("mixed"), or captions only ("caption")."""
    scenes = sample_scenes(rng, n, level)
    rows, mask = [], np.zeros((n, level.text_len), bool)
    for i, s in enumerate(scenes):
        if kind == "caption" or i % 2 == 0:
            words = caption(s, level)
            scored = [True] * len(words)
        else:
            words, scored = _qa_words(s, rng, level)
        rows.append([BOS] + encode(words, level))
        mask[i, :len(scored)] = scored
    return ImageBatch(render(scenes, rng=rng, level=level), _pad_rows(rows, level.text_len + 1), mask)


def text_batch(rng, n, level=EASY):
    """Text-only rows: scene descriptions followed by questions about them, packed end to end."""
    rows = []
    for _ in range(n):
        row = []
        while len(row) < level.textonly_len + 1:
            s = sample_scenes(rng, 1, level)[0]
            row += [BOS] + encode(caption(s, level) + _qa_words(s, rng, level)[0], level)
        rows.append(row[:level.textonly_len + 1])
    return np.array(rows, np.int64)


def _eval_rows(rng, n, with_caption, level):
    scenes = sample_scenes(rng, n, level)
    rows, start, length, qtype = [], [], [], []
    for i, s in enumerate(scenes):
        t = i % len(QTYPES)
        q, a = questions(s, rng, level)[QTYPES[t]]
        prefix = [BOS] + encode((caption(s, level) if with_caption else []) + q, level)
        rows.append(prefix + encode(a + ["."], level))
        start.append(len(prefix)), length.append(len(a)), qtype.append(t)
    return scenes, rows, np.array(start), np.array(length), np.array(qtype)


def vqa_eval(rng, n, level=EASY):
    scenes, rows, *meta = _eval_rows(rng, n, with_caption=False, level=level)
    return EvalSet(render(scenes, rng=rng, level=level), _pad_rows(rows, level.text_len + 1), *meta)


def text_eval(rng, n, level=EASY):
    _, rows, *meta = _eval_rows(rng, n, with_caption=True, level=level)
    return EvalSet(None, _pad_rows(rows, level.textonly_len + 1), *meta)
