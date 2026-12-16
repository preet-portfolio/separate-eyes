# Does a language model need separate eyes?

**Does a language model need a separate vision encoder to understand pictures?** This is a small, independent PyTorch test of three
answers: an encoder trained from scratch, no encoder at all (*encoder-free*), and picture-only parts inside the language model
(*in-fusion*). Every design gets the same amount of training, on one Apple silicon laptop.

It tests one idea from the paper [*Unbundling Multimodal Vision Encoding*](https://arxiv.org/abs/2611.17334) (Brown, Hoang et al., 2026),
with models about 300 times smaller than the paper's smallest. It has not been peer-reviewed, is not affiliated with the authors, Meta or New York
University, and neither proves nor disproves their work.

Website, with interactive charts:
<!-- auto:site-link -->
[separate-eyes.vercel.app](https://separate-eyes.vercel.app)
<!-- /auto:site-link -->

## The answer

A **vision encoder** is a separate network that looks at a picture first and passes on what it found. The language model is the part that reads
and writes text.

**At this very small size, no.** In three tests, both designs without a separate encoder did at least as well on average as the one that has it.

<!-- write:all:answer -->
- **In-fusion did at least as well as the scratch encoder.** It was ahead on average in every test, at every amount of training. That fits the
  paper.
- **So did encoder-free.** The paper found that it falls behind, most of all on reading. Here it was better than the scratch encoder at reading
  numbers in all three tests, including on real photos.
- **The gaps were small by the end.** With the most training, the averages were within a point on both tests with drawn pictures. On real house numbers,
  encoder-free read 82%, in-fusion 79% and the scratch encoder 78%.
- **The scratch encoder won at one thing.** It was the most reliable at counting faint shapes.

These models are far smaller than any in the paper, and an earlier study also found that encoder-free models do well at small sizes. So this doesn't show
that the paper is wrong, or what would happen in a real product.
<!-- /write:all:answer -->

<!-- auto:chart-main -->
![Shapes: score against training compute for the three designs](figures/main.png)
<!-- /auto:chart-main -->

*The Shapes test. Higher is better in the first two panels, lower in the third. Each point is the average of three
training runs; the bars show the lowest and highest run.*

## The three designs: scratch encoder, encoder-free and in-fusion

A language model reads a list of tokens, which are small pieces of text. A picture is cut into 64 small squares, called patches, and each patch
becomes a token too. The designs differ in what happens to the patches next.

| Design | In plain words | In the paper |
|---|---|---|
| **Scratch encoder** | A separate small network looks at the patches first and passes on what it found. It learns from scratch, along with the language model | From-scratch encoder |
| **Encoder-free** | The patches go almost straight into the language model, which has to work out how to see | Encoder-free |
| **In-fusion** | Like encoder-free, but the first 2 of the language model's 8 layers get extra parts that only the patches go through | In-fusion |

<!-- auto:sizes -->
| Design | Parameters | Used only for pictures |
| --- | --- | --- |
| Scratch encoder | 2,008,192 | 427,392 |
| Encoder-free | 1,605,505 | 24,705 |
| In-fusion | 2,007,937 | 427,137 |
<!-- /auto:sizes -->

Parameters are the numbers a model adjusts as it learns. The scratch encoder and in-fusion have almost the same amount
of picture-only machinery, in different places. All three designs start from random numbers, with no pretraining.

## What was tested

| Test | Pictures | Questions |
|---|---|---|
| **Shapes** | 2–4 coloured shapes and a 3-digit number | Colour, shape, position, how many, and what the number is |
| **Faint shapes** | 5–8 smaller shapes and a 5-digit number, from clear to almost invisible, under heavy grain | The same five |
| **House numbers** | Real street photos from the SVHN dataset | What the number is |

![Top row: four pictures from the Shapes test. Bottom row: four from the Faint shapes test, from clear to almost invisible](figures/pictures.png)

*Generated test pictures. Top: Shapes. Bottom: Faint shapes, from the clearest to the faintest.*

![Twelve street photos of house numbers with the right answer under each](figures/house-photos.png)

*Twelve photos from the House numbers test, picked at random and shown as the models see them, with the right answer under
each. Photos: SVHN dataset (Netzer et al., 2011), for non-commercial use only.*

Every design gets the same **training compute**, meaning the same number of calculations. A design that needs fewer
calculations per step gets more steps. Every design also sees the same pictures in the same order, and each was trained three times from different
random starting points (seeds).

## Results

### Shapes

Picture questions right, averaged over the five question types. Brackets show the lowest and highest of the three runs.

<!-- auto:short-main -->
| Training compute (trillion operations) | 54 | 107 | 161 | 215 |
| --- | --- | --- | --- | --- |
| Scratch encoder | 35.5% (33.1–38.9) | 72.1% (60.0–82.4) | 98.7% (98.3–99.0) | 99.4% (99.3–99.4) |
| Encoder-free | 39.6% (39.3–39.9) | 85.3% (74.7–94.6) | 99.3% (99.2–99.4) | 99.7% (99.6–99.7) |
| In-fusion | 62.5% (59.3–66.0) | 96.8% (95.5–98.2) | 99.2% (99.0–99.3) | 99.7% (99.6–99.8) |
<!-- /auto:short-main -->

- **In-fusion's early lead is the clearest result.** At the two smaller budgets, its worst run beat the best run of both other designs.
- **Encoder-free against the scratch encoder is closer.** Encoder-free was ahead on average, but their runs overlap at 107.
- **The test gets too easy.** From 161 on, every design gets about 99% right.

### Faint shapes

<!-- write:hard:readme -->
- **All three designs finished level.** At 311 they averaged 74% to 75%, and their runs overlap.
- **The scratch encoder was slower to get there.** At 175 and 233, every encoder-free and in-fusion run beat every scratch encoder run.
- **It was also the weakest at reading the number.** At 311 it read 39% of them, against 57% for encoder-free and 52% for in-fusion. The paper
  found the opposite for encoder-free.
- **But it was the best at counting.** It learned to count in all three runs. In-fusion did in two and encoder-free in one. The other runs stayed
  close to guessing, which is why the averages end up level.
<!-- /write:hard:readme -->

<!-- auto:chart-hard -->
![Faint shapes: score against training compute for the three designs](figures/hard.png)
<!-- /auto:chart-hard -->

<!-- auto:short-hard -->
| Training compute (trillion operations) | 117 | 175 | 233 | 311 |
| --- | --- | --- | --- | --- |
| Scratch encoder | 22.7% (21.3–24.6) | 33.4% (30.0–40.0) | 56.4% (50.7–61.6) | 74.3% (73.9–75.0) |
| Encoder-free | 27.2% (24.1–29.3) | 57.8% (56.6–59.2) | 68.2% (67.2–68.9) | 75.3% (72.1–80.1) |
| In-fusion | 32.4% (29.8–36.2) | 53.6% (46.8–57.2) | 65.5% (63.9–67.1) | 75.0% (70.8–77.1) |
<!-- /auto:short-hard -->

### House numbers

<!-- write:houses:readme -->
- **Encoder-free read real numbers best.** Every one of its runs beat every scratch encoder run, at every budget. The paper found the opposite.
- **The lead shrank with more training,** from 11 points at 41 to 4 points at 164.
- **In-fusion came second on average.** It was clearly ahead of the scratch encoder early on, but by 164 their runs overlap.
- **The models really are reading the photos.** When each question is paired with the wrong photo, they get about 1% right.
<!-- /write:houses:readme -->

<!-- auto:chart-houses -->
![House numbers: score against training compute for the three designs](figures/houses.png)
<!-- /auto:chart-houses -->

<!-- auto:short-houses -->
| Training compute (trillion operations) | 41 | 82 | 123 | 164 |
| --- | --- | --- | --- | --- |
| Scratch encoder | 50.1% (48.7–51.3) | 69.1% (68.9–69.3) | 75.1% (74.7–75.4) | 78.2% (78.1–78.3) |
| Encoder-free | 60.7% (56.9–63.3) | 74.6% (72.4–75.8) | 79.3% (78.1–80.4) | 82.1% (80.4–83.3) |
| In-fusion | 55.3% (54.1–56.9) | 71.1% (70.1–72.7) | 76.7% (75.9–78.0) | 79.3% (77.8–80.9) |
<!-- /auto:short-houses -->

## What this does and doesn't show

**It does show** how the three designs behave on these tests when the models are very small and get equal compute. When each question is
paired with the wrong picture, scores drop sharply, so the models really are using the pictures.

**It doesn't show** what happens in real products. In particular:

- The models have about 2 million parameters. The paper's smallest has 0.6 billion, about 300 times more. Being small may
  itself favour encoder-free.
- Two of the three tests use generated pictures, not photos.
- There are only three runs per design, and runs of the same design can differ by more than 20 points.
- Pretrained encoders, which most real systems use, were not tested.

The [full report](REPORT.md) has the method, every table, where the results disagree with the paper, and the weak spots.

## Run it yourself

You need an Apple silicon Mac and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
```

Check that everything works:

```bash
.venv/bin/python -m pytest
```

**Shapes**, about 3 hours on an M1:

```bash
.venv/bin/python -m mini.run main
```

**Learning-rate check**, about 70 minutes:

```bash
.venv/bin/python -m mini.run lr
```

**Faint shapes**, about 4.5 hours:

```bash
.venv/bin/python -m mini.run hard
```

**House numbers** need the SVHN photos first: 404 MB for training and 277 MB for testing, from Stanford. They are for
**non-commercial use only**. Apart from the small sample pictured above, they are not included here.

```bash
mkdir -p data/svhn-download
```

```bash
curl -L -o data/svhn-download/train.tar.gz http://ufldl.stanford.edu/housenumbers/train.tar.gz
```

```bash
curl -L -o data/svhn-download/test.tar.gz http://ufldl.stanford.edu/housenumbers/test.tar.gz
```

```bash
.venv/bin/python -I scripts/prepare_houses.py data/svhn-download/train.tar.gz data/houses-train.npz
```

```bash
.venv/bin/python -I scripts/prepare_houses.py data/svhn-download/test.tar.gz data/houses-test.npz
```

```bash
.venv/bin/python -m mini.run houses
```

**Charts and tables** for a test (`main`, `hard` or `houses`):

```bash
.venv/bin/python -m mini.plot main
```

Finished runs are skipped, so an interrupted test picks up where it stopped. This repo already contains the finished scores, so
move a test's `.jsonl` file out of `results/` to train it again from the start.

## What's in here

| File | What it does |
|---|---|
| [REPORT.md](REPORT.md) | The full write-up |
| `mini/data.py` | Draws the two generated tests and writes their captions and questions |
| `mini/houses.py` | Serves the SVHN photos in the same form |
| `mini/model.py` | The three designs, and the count of their calculations |
| `mini/train.py` | Training and scoring |
| `mini/run.py` | The list of runs for each test |
| `mini/plot.py` | Charts and tables |
| `scripts/prepare_houses.py` | Turns the SVHN download into 64×64 pictures |
| `tests/` | Automatic checks of all of the above |
| `results/` | Every score, one line per design, seed, learning rate and budget |
| `website/` | The source of the website, made with Next.js and Tailwind CSS |
| `website/content/` | What the website shows: the scores in `results.json` and the findings in `findings.md` |

### Run the website

You need [Node.js](https://nodejs.org) 22.18 or newer.

```bash
cd website
npm ci --ignore-scripts
npm run dev
```

Then open http://localhost:3000. `npm run build` writes the finished site to `website/out/` as plain files that any web
server can host.

The live website is built by Vercel from the `website/` folder. Every push to `main` updates it.

## Cite

If you use this, please cite the original paper first:

```bibtex
@misc{brown2026unbundling,
  title         = {Unbundling Multimodal Vision Encoding},
  author        = {Brown, Ellis and Hoang, Chris and Qian, Shengyi and Li, Shang-Wen and Lewis, Mike and
                   Ghazvininejad, Marjan and Zettlemoyer, Luke and Beyer, Lucas and Ren, Mengye and
                   Verbeek, Jakob and Xie, Saining and Xu, Hu},
  year          = {2026},
  eprint        = {2611.17334},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.17334}
}
```

For this repo, use [CITATION.cff](CITATION.cff) or GitHub's "Cite this repository" button.

## Credits and licence

By Preet Panchal. The code, experiments and text were made with [Claude Code](https://claude.com/claude-code), an AI coding tool.

The idea and the designs come from Brown, Hoang et al. (2026); their project page is
[unbundling.github.io](https://unbundling.github.io). The house-number photos come from the
[SVHN dataset](http://ufldl.stanford.edu/housenumbers) by Netzer et al. (2011).

The code is under the [MIT licence](LICENSE). That does not cover the SVHN photos,
including the samples in `figures/house-photos.png` and `website/public/pictures/`, which keep their own non-commercial terms.
