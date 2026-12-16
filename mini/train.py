"""Train one design once, reading off a decayed result at each compute budget (paper section 2.4)."""
import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import data, houses
from .model import Model, train_flops

EVAL_SEED = 10 ** 6


@dataclass(frozen=True)
class Settings:
    image_rows: int = 64
    text_rows: int = 64
    lr: float = 3e-3
    weight_decay: float = 0.1
    clip: float = 1.0
    warmup: int = 100
    device: str = "mps"
    compile: bool = True    # about 2.7x faster on an M1; same maths
    eval_rows: int = 5000
    level: str = "easy"     # which pictures: "easy", "hard" or "houses"


def lr_scale(step, warmup, total):
    """Warmup, hold, then a linear drop to 5% over the last 10% of steps."""
    stable = hold_steps(total)
    if step >= stable:
        return 1 - 0.95 * (step + 1 - stable) / (total - stable)
    return min(1.0, (step + 1) / warmup)


def hold_steps(total):
    return int(0.9 * total)


def source(name):
    """The module that makes this level's rows, and the level to ask it for."""
    return (houses, houses.LEVEL) if name == "houses" else (data, data.LEVELS[name])


def batch(seed, step, s):
    """Every design sees the same batch at the same (seed, step)."""
    rng = np.random.default_rng([seed, step])
    D, level = source(s.level)
    return D.image_batch(rng, s.image_rows, level=level), D.text_batch(rng, s.text_rows, level)


def make_optimizers(model, s):
    """Muon for the Transformer weight matrices, AdamW for everything else (Appendix A.3)."""
    matrices, rest = [], []
    for name, p in model.named_parameters():
        (matrices if p.ndim == 2 and "blocks." in name else rest).append(p)
    return [torch.optim.Muon(matrices, lr=s.lr, weight_decay=s.weight_decay),
            torch.optim.AdamW(rest, lr=s.lr, weight_decay=s.weight_decay, betas=(0.9, 0.95))]


def token_loss(logits, targets, mask):
    losses = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none")
    return (losses * mask.flatten()).sum(), mask.sum()


def snapshot(model, opts):
    return copy.deepcopy((model.state_dict(), [o.state_dict() for o in opts]))


def restore(model, opts, saved):
    model.load_state_dict(saved[0])
    for o, state in zip(opts, saved[1]):
        o.load_state_dict(copy.deepcopy(state))


def train_step(model, opts, seed, step, scale, s):
    im, text = batch(seed, step, s)
    images, tokens, mask, text = (torch.from_numpy(a).to(s.device) for a in (*im, text))
    a, na = token_loss(model(tokens[:, :-1], images), tokens[:, 1:], mask)
    b, nb = token_loss(model(text[:, :-1]), text[:, 1:], torch.ones_like(text[:, 1:]))
    # Average each modality, so that loss weighting does not depend on row length.
    loss = a / na + b / nb
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), s.clip)
    for o in opts:
        for g in o.param_groups:
            g["lr"] = s.lr * scale
        o.step()
        o.zero_grad(set_to_none=True)
    return loss.detach()


class Evaluator:
    """Held-out scores on scenes that training never draws (separate random stream)."""

    def __init__(self, s):
        self.s = s
        D, level = source(s.level)
        self.qtypes = D.QTYPES
        streams = [np.random.default_rng([EVAL_SEED, i]) for i in range(4)]
        self.vqa = D.vqa_eval(streams[0], s.eval_rows, level)
        self.text_qa = D.text_eval(streams[1], s.eval_rows // 5, level)
        self.captions = D.image_batch(streams[2], max(8, s.eval_rows // 5), kind="caption", level=level)
        self.text = D.text_batch(streams[3], max(8, s.eval_rows // 10), level)

    def _logits(self, model, tokens, images):
        for i in range(0, len(tokens), 250):
            t = torch.from_numpy(tokens[i:i + 250]).to(self.s.device)
            im = None if images is None else torch.from_numpy(images[i:i + 250]).to(self.s.device)
            yield i, t, model(t[:, :-1], im)

    def _correct(self, model, e, images):
        """Greedy exact match: every answer token must be the model's top choice."""
        ok = []
        for i, t, logits in self._logits(model, e.tokens, images):
            hit = (logits.argmax(-1) == t[:, 1:]).cpu().numpy()
            for row, a, n in zip(hit, e.ans_start[i:], e.ans_len[i:]):
                ok.append(row[a - 1:a - 1 + n].all())
        return 100 * np.array(ok, float)

    def _loss(self, model, tokens, images, mask):
        total = count = 0
        for i, t, logits in self._logits(model, tokens, images):
            a, n = token_loss(logits, t[:, 1:], torch.from_numpy(mask[i:i + 250]).to(self.s.device))
            total, count = total + a.item(), count + n.item()
        return total / count

    @torch.no_grad()
    def __call__(self, model):
        model.eval()
        right = self._correct(model, self.vqa, self.vqa.images)
        # Control: pair each question with another scene's picture.
        wrong = self._correct(model, self.vqa, np.roll(self.vqa.images, 1, 0))
        by_type = {q: float(right[self.vqa.qtype == i].mean()) for i, q in enumerate(self.qtypes)}
        out = {
            "vqa": by_type,
            "avg_vqa": float(np.mean(list(by_type.values()))),
            "avg_vqa_wrong_image": float(wrong.mean()),
            "text_qa": float(self._correct(model, self.text_qa, None).mean()),
            "caption_loss": self._loss(model, self.captions.tokens, self.captions.images, self.captions.mask),
            "text_loss": self._loss(model, self.text, None, np.ones_like(self.text[:, 1:])),
        }
        model.train()
        return out


def train_ladder(cfg, seed, budgets, settings, log=lambda *_: None):
    s = settings
    per_step = train_flops(cfg, s.image_rows, s.text_rows)
    totals = [int(b // per_step) for b in budgets]
    torch.manual_seed(seed)
    model = Model(cfg).to(s.device)
    opts = make_optimizers(model, s)
    fast = torch.compile(model) if s.compile else model  # shares the model's weights
    evaluator = Evaluator(s)
    records, step, start = [], 0, time.time()
    for budget, total in zip(budgets, totals):
        while step < hold_steps(total):
            loss = train_step(fast, opts, seed, step, min(1.0, (step + 1) / s.warmup), s)
            step += 1
            if step % 200 == 0:
                log(f"{cfg.design} seed{seed} step {step}/{totals[-1]} loss {loss.item():.3f} {time.time() - start:.0f}s")
        # Branch: decay to a finished model, score it, then return to the constant-rate run.
        saved = snapshot(model, opts)
        for t in range(step, total):
            train_step(fast, opts, seed, t, lr_scale(t, s.warmup, total), s)
        rec = dict(design=cfg.design, seed=seed, budget=budget, flops=total * per_step, steps=total,
                   lr=s.lr, seconds=time.time() - start, **evaluator(model))
        restore(model, opts, saved)
        records.append(rec)
        log(f"== {cfg.design} seed{seed} {rec['flops']:.2e} FLOPs: VQA {rec['avg_vqa']:.1f} "
            f"caption {rec['caption_loss']:.3f} text {rec['text_loss']:.3f}")
    return records
