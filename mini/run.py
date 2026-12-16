"""Run one set of jobs:  python -m mini.run NAME

main        the comparison on the original pictures
lr          the same at other learning rates (one seed)
hard-pilot  scratch encoder only, on the hard pictures, to set the difficulty
hard        the comparison on the hard pictures
houses      the comparison on real photos of house numbers
"""
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

from .model import DESIGNS, Config, train_flops
from .train import Settings, source, train_ladder

SETTINGS = Settings(image_rows=32, text_rows=32)
# Budgets are fixed in FLOPs: what the encoder design spends in this many steps.
ENCODER_STEPS = (750, 1500, 2250, 3000)
HARD_STEPS = (1500, 2250, 3000, 4000)   # the hard pictures take longer to learn
OUTPUTS = {"main": Path("results/runs.jsonl"), "lr": Path("results/runs.jsonl"),
           "hard-pilot": Path("results/hard-pilot.jsonl"), "hard": Path("results/hard.jsonl"),
           "houses": Path("results/houses.jsonl")}
PILOT_SEED = 99     # never used in a comparison
# The scratch encoder did best at half the shared rate on the original pictures (the others did not),
# and again in the first hard pilot (results/hard-pilot-1.jsonl).
HARD_LR = {"encoder": 0.0015, "encoder_free": 0.003, "in_fusion": 0.003}


class Job(NamedTuple):
    design: str
    seed: int
    lr: float
    budgets: tuple


def config_for(design, level="easy"):
    _, L = source(level)
    return Config(design=design, vocab=len(L.vocab), text_len=L.text_len, textonly_len=L.textonly_len)


def settings_for(name):
    if name == "houses":    # score every one of the 13,068 test photos
        return replace(SETTINGS, level="houses", eval_rows=13068)
    return replace(SETTINGS, level="hard" if name.startswith("hard") else "easy")


def budgets(steps, level="easy"):
    per_step = train_flops(config_for("encoder", level), SETTINGS.image_rows, SETTINGS.text_rows)
    return tuple(float(n * per_step) for n in steps)


def plan(name):
    if name == "main":  # seed by seed, so an early stop still leaves complete comparisons
        return [Job(d, seed, SETTINGS.lr, budgets(ENCODER_STEPS)) for seed in range(3) for d in DESIGNS]
    if name == "lr":    # does the shared learning rate decide the result? (paper Appendix F.2)
        tries = [(k, d) for k in (0.5, 2) for d in DESIGNS]
        tries.append((0.25, "encoder"))  # it did best at 0.5, the lowest rate all three designs got
        return [Job(d, 0, SETTINGS.lr * k, budgets(ENCODER_STEPS[:2])) for k, d in tries]
    if name == "hard-pilot":
        return [Job("encoder", PILOT_SEED, HARD_LR["encoder"], budgets(HARD_STEPS, "hard"))]
    if name in ("hard", "houses"):
        steps = HARD_STEPS if name == "hard" else ENCODER_STEPS
        return [Job(d, seed, HARD_LR[d], budgets(steps, name)) for seed in range(3) for d in DESIGNS]
    raise SystemExit(__doc__)


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def run_jobs(jobs, path, settings, log=lambda *_: None):
    def missing(j):
        done = {r["budget"] for r in load(path) if (r["design"], r["seed"], r["lr"]) == (j.design, j.seed, j.lr)}
        return tuple(b for b in j.budgets if b not in done)

    # Untouched jobs first; gaps in partly finished ones are filled in at the end.
    for j in sorted(jobs, key=lambda j: missing(j) != j.budgets):
        todo = missing(j)
        if not todo:
            continue
        records = train_ladder(config_for(j.design, settings.level), j.seed, todo, replace(settings, lr=j.lr), log)
        with open(path, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)


def summarise(rows, metric):
    """{(design, budget): (mean, lowest seed, highest seed)}"""
    groups = defaultdict(list)
    for r in rows:
        groups[r["design"], r["budget"]].append(metric(r))
    return {k: (sum(v) / len(v), min(v), max(v)) for k, v in groups.items()}


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = plan(name)
    run_jobs(jobs, OUTPUTS[name], settings_for(name), lambda m: print(m, flush=True))
