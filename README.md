# Does an AI need separate eyes?

When you show a chatbot a photo, the part that reads and writes usually isn't the part that looks. Most chatbots get help from a second
program that looks at the picture first and passes on what it saw. You could call it a pair of separate eyes.

**Are those separate eyes really needed?** Researchers at Meta and New York University
[published a paper about this in 2026](https://arxiv.org/abs/2611.17334). This project tests part of their idea with tiny AI models, trained on one
laptop.

**[See the results on the website](https://separate-eyes.vercel.app)**, with charts you can explore.

## The short answer

**For tiny models, no.** In three tests, the models without separate eyes did at least as well on average as the models that had them.

That doesn't mean chatbots should drop theirs. These models are about 300 times smaller than the smallest one in the paper, and bigger ones may
behave differently.

## What I compared

I built the same small AI in three versions. The only difference is how it sees.

| Version | How it sees | Name in the charts |
|---|---|---|
| **Separate eyes** | A small extra program looks at the picture first, then passes on what it found | Scratch encoder |
| **Built-in eyes** | The looking happens inside the main program, using a few extra parts kept just for pictures | In-fusion |
| **No special eyes** | The picture goes almost straight in, and the main program has to learn to see by itself | Encoder-free |

To keep it fair, every version saw the same pictures in the same order, and got the same amount of computer work to learn with. I trained each one
three times, because luck plays a part.

## The three tests

1. **Shapes.** Clear coloured shapes and a number, drawn by a computer. The AI answers questions such as what colour a shape is, how many there are
   and what the number says.
2. **Faint shapes.** The same idea, but with more shapes, longer numbers and pictures that are sometimes almost invisible.
3. **House numbers.** Real street photos. The AI has to read the whole number, with every digit right.

![Top row: four pictures from the Shapes test. Bottom row: four from the Faint shapes test, from clear to almost invisible](figures/pictures.png)

*Top: Shapes. Bottom: Faint shapes, from the clearest to the faintest.*

![Twelve street photos of house numbers with the right answer under each](figures/house-photos.png)

*House numbers: twelve photos picked at random, shown as the AI sees them, with the right answer under each. Photos: SVHN dataset
(Netzer et al., 2011), for non-commercial use only.*

## What happened

This is how many questions each version got right at the end of its training, averaged over its three runs.

| Test | Separate eyes | Built-in eyes | No special eyes |
|---|---|---|---|
| Shapes | 99.4% | 99.7% | 99.7% |
| Faint shapes | 74.3% | 75.0% | 75.3% |
| House numbers | 78.2% | 79.3% | 82.1% |

- **Shapes: almost a tie.** All three ended up nearly perfect. Built-in eyes learned fastest.
- **Faint shapes: a tie overall.** Separate eyes were the best at counting, but the worst at reading the number.
- **House numbers: no special eyes did best.** Every run with no special eyes beat every run with separate eyes.

**Were they really looking?** Yes. When I asked the same questions with the wrong picture, the scores dropped sharply. On house numbers they fell to
about 1%.

![House numbers: score against training compute for the three designs](figures/houses.png)

*The House numbers test. Left: how many numbers were read correctly, so higher is better. Right: how far off the AI was when describing a photo, so
lower is better. Purple is separate eyes, green is built-in eyes and orange is no special eyes. Further right means more training.*

## Does this agree with the paper?

**Partly.**

- **Agrees:** built-in eyes did at least as well as separate eyes.
- **Disagrees:** the paper found that models with no special eyes fall behind, most of all at reading. Here they didn't, and they read numbers
  better than the models with separate eyes.

Size may be part of the reason, but I didn't test bigger models, so I can't say for sure.

## What this can't tell you

- **What happens in real products.** They are far bigger than these models.
- **Whether the paper is right or wrong.** This project is too small to settle that.
- **Whether a small gap is real.** With only three runs each, a small difference may be luck.
- **How ready-made eyes would do.** Most real systems use eyes that were trained in advance. I didn't test those.

This is an independent project. It hasn't been checked by other scientists, and it isn't connected to the paper's authors, Meta or New York
University.

## Want the details?

The [full report](REPORT.md) explains the method, every result and the weak spots. The exact scores are here too:

<details>
<summary><b>All the scores</b></summary>

Training is measured in trillions of calculations. Each score is the average of three runs, with the lowest and highest in brackets.

**Shapes**

| Training compute (trillion operations) | 54 | 107 | 161 | 215 |
| --- | --- | --- | --- | --- |
| Scratch encoder | 35.5% (33.1–38.9) | 72.1% (60.0–82.4) | 98.7% (98.3–99.0) | 99.4% (99.3–99.4) |
| Encoder-free | 39.6% (39.3–39.9) | 85.3% (74.7–94.6) | 99.3% (99.2–99.4) | 99.7% (99.6–99.7) |
| In-fusion | 62.5% (59.3–66.0) | 96.8% (95.5–98.2) | 99.2% (99.0–99.3) | 99.7% (99.6–99.8) |

![Shapes: score against training compute for the three designs](figures/main.png)

**Faint shapes**

| Training compute (trillion operations) | 117 | 175 | 233 | 311 |
| --- | --- | --- | --- | --- |
| Scratch encoder | 22.7% (21.3–24.6) | 33.4% (30.0–40.0) | 56.4% (50.7–61.6) | 74.3% (73.9–75.0) |
| Encoder-free | 27.2% (24.1–29.3) | 57.8% (56.6–59.2) | 68.2% (67.2–68.9) | 75.3% (72.1–80.1) |
| In-fusion | 32.4% (29.8–36.2) | 53.6% (46.8–57.2) | 65.5% (63.9–67.1) | 75.0% (70.8–77.1) |

![Faint shapes: score against training compute for the three designs](figures/hard.png)

**House numbers**

| Training compute (trillion operations) | 41 | 82 | 123 | 164 |
| --- | --- | --- | --- | --- |
| Scratch encoder | 50.1% (48.7–51.3) | 69.1% (68.9–69.3) | 75.1% (74.7–75.4) | 78.2% (78.1–78.3) |
| Encoder-free | 60.7% (56.9–63.3) | 74.6% (72.4–75.8) | 79.3% (78.1–80.4) | 82.1% (80.4–83.3) |
| In-fusion | 55.3% (54.1–56.9) | 71.1% (70.1–72.7) | 76.7% (75.9–78.0) | 79.3% (77.8–80.9) |

</details>

<details>
<summary><b>How big the models are</b></summary>

Parameters are the numbers a model adjusts as it learns. The paper's smallest model has 0.6 billion. All three versions here start from random
numbers.

| Design | Parameters | Used only for pictures |
| --- | --- | --- |
| Scratch encoder | 2,008,192 | 427,392 |
| Encoder-free | 1,605,505 | 24,705 |
| In-fusion | 2,007,937 | 427,137 |

</details>

## Run it yourself

You need a Mac with an Apple chip and [uv](https://docs.astral.sh/uv/), a free tool that sets up Python. Download this repo, open its folder in
Terminal, and run:

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
```

Check that everything works:

```bash
.venv/bin/python -m pytest
```

<details>
<summary><b>Train the models again</b></summary>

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

</details>

<details>
<summary><b>Run the website on your computer</b></summary>

You need [Node.js](https://nodejs.org) 22.18 or newer.

```bash
cd website
npm ci --ignore-scripts
npm run dev
```

Then open http://localhost:3000. `npm run build` writes the finished site to `website/out/` as plain files that any web server can host.

The live website is built by Vercel from the `website/` folder. Every push to `main` updates it.

</details>

<details>
<summary><b>What each file does</b></summary>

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

</details>

## Credit the researchers

The idea and the three designs come from *Unbundling Multimodal Vision Encoding* by Brown, Hoang and others (2026). Their
[project page](https://unbundling.github.io) has more. If you use this project in your own work, please cite their paper first:

<details>
<summary><b>Copy the citation</b></summary>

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

</details>

The house-number photos come from the [SVHN dataset](http://ufldl.stanford.edu/housenumbers) by Netzer et al. (2011).

## Who made this

By Preet Panchal. The code, experiments and text were made with [Claude Code](https://claude.com/claude-code), an AI coding tool.

You can use the code freely under the [MIT licence](LICENSE). That does not cover the house-number photos, including the samples in
`figures/house-photos.png` and `website/public/pictures/`, which are for non-commercial use only.
