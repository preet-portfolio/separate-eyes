# Does a language model need separate eyes?

**Scratch vision encoder, encoder-free or in-fusion: a small, independent test of *Unbundling Multimodal Vision Encoding***

Preet Panchal, December 2026

*This is not a peer-reviewed paper. It is an independent project, not affiliated with the authors of the paper it tests,
Meta or New York University. The code, experiments and text were made with Claude Code, an AI coding tool.*

## Abstract

Language models that look at pictures usually have a separate network, called a vision encoder, that reads the picture
first. Brown, Hoang et al. (2026) argue that what matters is having some machinery reserved for vision, and that it can
sit inside the language model instead of in front of it. This report tests that idea with models of about 2 million
parameters, trained on a laptop. Three designs are compared at equal training compute: a vision encoder trained from
scratch, no encoder, and vision-only weights inside the first layers (in-fusion). On generated pictures of coloured shapes,
in-fusion learned fastest, which is consistent with the paper. Encoder-free did at least as well on average as the
scratch encoder, which is not. With enough training, all three came within a point of each other at about 99%, so
two harder tests were added, one of them on real photos.

<!-- write:all:abstract -->
On faint shapes, the scratch encoder learned more slowly and read numbers worse, but counted more reliably, and all three finished level at 74% to 75%. On real
house numbers, encoder-free read 82.1% correctly, in-fusion 79.3% and the scratch encoder 78.2%. Across the three tests, both designs without a separate
encoder were ahead of the scratch encoder on average at every budget. For in-fusion this agrees with the paper. For encoder-free it does not, and reading numbers, where the
paper finds its largest gap, is where the results differ most clearly. The models are about 300 times smaller than the paper's smallest, with three seeds per design, so
this does not show what happens at useful sizes.
<!-- /write:all:abstract -->

## 1. Objective

The aim is to find out whether the paper's main pattern also shows up in models small enough to train on one laptop. Three questions:

1. **Is in-fusion at least as good as a separate encoder** for the same training compute?
2. **Does the encoder-free design fall behind**, as the paper finds?
3. **Is the gap largest for reading** printed numbers, as the paper finds for text and charts?

A match would not prove the paper right, because these models are far smaller. A mismatch would not prove it wrong, for
the same reason. Either way, it shows how the designs behave when they are very small.

## 2. Background

A language model works on a list of **tokens**, small pieces of text. To handle a picture, the picture is cut into square
**patches** and each patch becomes a token. A **vision encoder** is a separate network that processes those patches before the
language model sees them. Most systems use an encoder that was trained earlier, on other data.

The paper separates three things that come bundled with such an encoder: what it learned in advance, the parameters only
pictures use, and its position in front of the language model. Training everything from scratch at matched compute, it reports that:

- an encoder trained from scratch does as well as a pretrained one (Section 3);
- a model with no encoder trails on visual questions, most of all on reading text and charts, while its language scores
  stay comparable (Section 4);
- vision-only parameters placed in the first layers of the language model do about as well as a separate encoder (Section 5);
- these comparisons hold at half and twice the shared learning rate (Appendix F.2).

Earlier work disagrees on the second point. Shukor et al. (2025) found that models without an encoder match or slightly beat those with
one, mainly at smaller sizes. Brown, Hoang et al. discuss this, and suggest that the earlier study may have under-trained its encoder, or used an
averaged loss that can hide the encoder's benefit (Section 4 and Appendix D.4). That matters here, because this test is also at a low parameter count and also found the
encoder sensitive to its learning rate (Section 4.1 below).

## 3. Method

### 3.1 The three designs

All three share the same language model: 8 Transformer layers, 128 numbers per token. Pictures are 64×64 pixels, cut into 64
patches of 8×8 pixels.

| Design | What happens to the patches |
|---|---|
| **Scratch encoder** | A 7-layer vision network, half as wide as the language model, processes them first |
| **Encoder-free** | One matrix turns each patch into a token |
| **In-fusion** | As encoder-free, plus vision-only attention and feed-forward weights in the first 2 of the 8 layers. They start at zero, so training begins from the encoder-free model |

<!-- auto:sizes -->
| Design | Parameters | Used only for pictures |
| --- | --- | --- |
| Scratch encoder | 2,008,192 | 427,392 |
| Encoder-free | 1,605,505 | 24,705 |
| In-fusion | 2,007,937 | 427,137 |
<!-- /auto:sizes -->

*Counts are for the Shapes test. The other tests use slightly different vocabularies, which changes the totals a little.*

The vision-only parts of the scratch encoder and in-fusion are sized to match, as in the paper. Encoder-free is therefore the
smallest model. The paper also tested enlarging it to the same total size, which did not close its gap (Section 4). That
check was not repeated here.

### 3.2 Equal compute

Budgets are fixed in matrix-multiply operations, counting the forward pass and twice that for the backward pass. Each budget is
what the scratch encoder spends in a round number of steps. A cheaper design gets more steps for the same budget:

<!-- auto:steps -->
| Test | Design | Budget 1 | Budget 2 | Budget 3 | Budget 4 |
| --- | --- | --- | --- | --- | --- |
| Shapes | Scratch encoder | 750 (54) | 1,500 (107) | 2,250 (161) | 3,000 (215) |
| Shapes | Encoder-free | 817 (54) | 1,635 (107) | 2,453 (161) | 3,271 (215) |
| Shapes | In-fusion | 760 (54) | 1,521 (107) | 2,281 (161) | 3,042 (215) |
| Faint shapes | Scratch encoder | 1,500 (117) | 2,250 (175) | 3,000 (233) | 4,000 (311) |
| Faint shapes | Encoder-free | 1,624 (117) | 2,436 (175) | 3,248 (233) | 4,330 (311) |
| Faint shapes | In-fusion | 1,519 (117) | 2,279 (175) | 3,038 (233) | 4,051 (311) |
| House numbers | Scratch encoder | 750 (41) | 1,500 (82) | 2,250 (123) | 3,000 (164) |
| House numbers | Encoder-free | 841 (41) | 1,683 (82) | 2,524 (123) | 3,366 (164) |
| House numbers | In-fusion | 763 (41) | 1,527 (82) | 2,291 (123) | 3,055 (164) |
<!-- /auto:steps -->

*Training steps, with the compute in trillions of operations in brackets.*

The count is checked against PyTorch's own counter in the automatic tests. The scores at the four budgets come from one training run:
at each budget the run branches, its learning rate falls to 5% over the last tenth of the steps, the result is scored, and then
the run goes back to the branching point and continues. The paper does the same (Section 2.4).

### 3.3 Training

Each step uses 32 rows with a picture and 32 rows of text only. Within a seed, every design sees the same rows in the same order.
Weight matrices in the Transformer layers are trained with Muon (Jordan et al., 2024) and everything else with AdamW (Loshchilov
and Hutter, 2019), in PyTorch (Ansel et al., 2024). Each design is trained with three seeds, meaning three different random starts and data orders.

### 3.4 The three tests

| | Shapes | Faint shapes | House numbers |
|---|---|---|---|
| Pictures | Generated | Generated | Real photos (SVHN) |
| Contents | 2–4 shapes, 3-digit number | 5–8 smaller shapes, 5-digit number | A house number of 1–5 digits |
| Clarity | Clear, light grain | Clear to almost invisible, heavy grain | As photographed |
| Question types | 5 | 5 | 1 |
| Test questions | 5,000 | 5,000 | 13,068 (every test photo) |

![Top row: four pictures from the Shapes test. Bottom row: four from the Faint shapes test, from clear to almost invisible](figures/pictures.png)

**House numbers** uses the Street View House Numbers dataset (Netzer et al., 2011). Each photo is cropped to its number plus 30% and
resized to 64×64, a preparation close to that of Goodfellow et al. (2013). Training uses 33,401 photos from the official training set,
leaving out one whose number has more than five digits. The dataset's extra training photos were not used. The text-only rows for
this test are made-up numbers.

![Twelve street photos of house numbers with the right answer under each](figures/house-photos.png)

*Twelve photos from the House numbers test, picked at random and shown as the models see them, with the right answer under
each. Photos: SVHN dataset (Netzer et al., 2011), for non-commercial use only.*

### 3.5 Scoring

An answer is right only if every part of it is right. A five-digit number with one wrong digit counts as wrong. With five question
types, the average weights them equally. Two checks help in reading the scores:

- **Wrong picture:** each question is also asked with a different test picture. A model that really looks at the picture should
  score badly here.
- **Guessing:** some questions can be answered fairly often without looking. Always giving the most common answer would score:

<!-- auto:guess -->
| Test | Colour | What shape | Where | How many | Reading the number |
| --- | --- | --- | --- | --- | --- |
| Shapes | 18.7% | 18.1% | 12.3% | 56.9% | 0.6% |
| Faint shapes | 14.0% | 14.3% | 7.8% | 47.4% | 0.2% |
<!-- /auto:guess -->

## 4. How the settings were chosen

These choices were made along the way. They affect how much weight the results can carry.

### 4.1 Learning rates

The learning rate sets how big each training step is. In the Shapes test, all designs share one rate, 0.003. Afterwards, seed 0 was
retrained at other rates to see whether that rate had decided the result:

![Score against learning rate for the three designs](figures/learning-rate.png)

<!-- auto:rates -->
| Compute | Design | 0.00075 | 0.0015 | 0.003 | 0.006 |
| --- | --- | --- | --- | --- | --- |
| 54 | Scratch encoder | 33.9% | 39.3% | 34.6% | 31.7% |
| 54 | Encoder-free | not run | 41.4% | 39.9% | 39.8% |
| 54 | In-fusion | not run | 54.1% | 59.3% | 59.0% |
| 107 | Scratch encoder | 52.3% | 77.7% | 60.0% | 52.1% |
| 107 | Encoder-free | not run | 90.0% | 94.6% | 72.7% |
| 107 | In-fusion | not run | 94.2% | 95.5% | 95.4% |
<!-- /auto:rates -->

*Picture questions right, seed 0 only.*

The order of the designs is the same at every rate that all three were given. The scratch encoder did best at half the shared
rate, at both budgets, so the Shapes results may understate it. The quarter rate was tried only for the scratch encoder, after
seeing that result.

For the two later tests, each design uses the rate that suited it in this check: **0.0015 for the scratch encoder and 0.003 for the other
two**. The evidence is thin: one seed, on the easier test. At the smaller budget, encoder-free was in fact slightly better at half
the rate. Only the scratch encoder was tried at more than one rate on the harder pictures.

### 4.2 The first harder test was still too easy

The harder test was tuned in two pilots, using the scratch encoder only and a seed (99) that appears in no comparison.

The first version had more objects and a longer number, but clear pictures. By the end, the scratch encoder was right at least 99% of the
time on four of the five question types, and no better than guessing on the fifth, counting. Such a test could not have separated the designs:

<!-- auto:pilot-1 -->
| Learning rate | Steps | Average | Colour | What shape | Where | How many | Reading the number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0015 | 750 | 20.8% | 32.1% | 13.9% | 14.1% | 43.9% | 0.0% |
| 0.0015 | 1,500 | 41.0% | 50.4% | 92.5% | 16.7% | 44.7% | 0.5% |
| 0.0015 | 2,250 | 87.1% | 99.6% | 99.7% | 95.0% | 43.5% | 97.6% |
| 0.0015 | 3,000 | 88.5% | 100.0% | 99.7% | 99.7% | 43.9% | 99.4% |
| 0.003 | 750 | 22.8% | 34.5% | 22.0% | 13.3% | 44.0% | 0.0% |
| 0.003 | 1,500 | 38.3% | 33.3% | 98.6% | 15.6% | 43.7% | 0.5% |
| 0.003 | 2,250 | 59.4% | 38.9% | 99.5% | 15.5% | 44.6% | 98.7% |
| 0.003 | 3,000 | 88.6% | 99.9% | 99.8% | 99.3% | 44.4% | 99.8% |
<!-- /auto:pilot-1 -->

*First pilot, clear pictures.*

So the test was changed: pictures now range from clear to almost invisible, the grain is heavier, and training is longer. The
second pilot rose steadily without reaching the top, and this version was used for the comparison:

<!-- auto:pilot-2 -->
| Learning rate | Steps | Average | Colour | What shape | Where | How many | Reading the number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0015 | 1,500 | 21.9% | 31.2% | 14.1% | 16.8% | 47.4% | 0.0% |
| 0.0015 | 2,250 | 32.9% | 39.6% | 46.9% | 30.4% | 47.4% | 0.0% |
| 0.0015 | 3,000 | 56.4% | 75.8% | 77.4% | 69.0% | 47.5% | 12.2% |
| 0.0015 | 4,000 | 67.3% | 83.9% | 84.2% | 82.0% | 47.6% | 38.7% |
<!-- /auto:pilot-2 -->

*Second pilot, the pictures used in the Faint shapes test.*

The change was made before the other two designs were trained on any harder pictures, so it could not have been chosen to favour one of
them. It was, however, tuned to be neither too easy nor too hard for the scratch encoder.

### 4.3 A budget added late

The 161 budget in the Shapes test was added after the scratch encoder's first run had already reached about 99% at 215. No other design had
scores at that point.

## 5. Results

### 5.1 Shapes

<!-- auto:chart-main -->
![Shapes: score against training compute for the three designs](figures/main.png)
<!-- /auto:chart-main -->

<!-- auto:short-main -->
| Training compute (trillion operations) | 54 | 107 | 161 | 215 |
| --- | --- | --- | --- | --- |
| Scratch encoder | 35.5% (33.1–38.9) | 72.1% (60.0–82.4) | 98.7% (98.3–99.0) | 99.4% (99.3–99.4) |
| Encoder-free | 39.6% (39.3–39.9) | 85.3% (74.7–94.6) | 99.3% (99.2–99.4) | 99.7% (99.6–99.7) |
| In-fusion | 62.5% (59.3–66.0) | 96.8% (95.5–98.2) | 99.2% (99.0–99.3) | 99.7% (99.6–99.8) |
<!-- /auto:short-main -->

*Picture questions right, average of five types. Average of three seeds, with the lowest and highest in brackets.*

**In-fusion learned fastest.** At 54 and 107, its worst seed beat the best seed of both other designs, though only narrowly over
encoder-free at 107 (95.5% against 94.6%).

**Encoder-free did not trail the scratch encoder.** It was ahead on average at every budget. At 54 the two sets of runs do not overlap,
but the gap is small. At 107 the average gap is 13 points, but the runs overlap.

**Reading the number separated them most.** At 107:

<!-- auto:number-main -->
| Training compute (trillion operations) | 54 | 107 | 161 | 215 |
| --- | --- | --- | --- | --- |
| Scratch encoder | 0.2% (0.0–0.3) | 27.5% (15.6–49.2) | 95.1% (93.0–96.6) | 97.9% (97.6–98.4) |
| Encoder-free | 0.4% (0.3–0.4) | 74.6% (51.2–87.4) | 98.2% (97.7–98.9) | 99.3% (99.2–99.5) |
| In-fusion | 0.5% (0.2–0.8) | 87.7% (80.2–93.5) | 97.9% (97.8–97.9) | 99.4% (98.9–99.7) |
<!-- /auto:number-main -->

*Reading the number right.*

Every encoder-free run read the number better than every scratch encoder run at 107. The paper finds its largest gap on reading too, but in the
opposite direction.

**Runs of the same design differ a lot in the middle of training.** At 107, the three scratch encoder runs range from 60.0% to 82.4%, and
the encoder-free runs from 74.7% to 94.6%.

**The test has a ceiling.** From 161 on, all designs are between 98% and 100%, so it cannot say which is best with plenty of training.

**The designs also differ on text.** On questions with no picture at 107, the scratch encoder got 80.8%, encoder-free 93.4% and in-fusion
99.9%. All reach 100% by 161. Part of the early gap on picture questions may therefore come from how quickly each design learns the language
side. This was not separated out.

### 5.2 Faint shapes

<!-- write:hard:report -->
**All three designs finished level.** At 311 the averages are 74.3% for the scratch encoder, 75.3% for encoder-free and 75.0% for in-fusion, and the
runs overlap. Scores were still rising, so this does not show where each design would end with more training.

**The scratch encoder was slower to get there.** At 175 and 233, every encoder-free and in-fusion run beat every scratch encoder run. At 117, so did
every in-fusion run. Encoder-free was ahead of in-fusion on average at 175 and 233. Their runs overlap at 175 and almost
touch at 233, where the worst encoder-free run got 67.2% and the best in-fusion run 67.1%.

**The scratch encoder was the weakest at reading the number.** From 175 on, every run of the other two designs read it better than every scratch encoder
run. At 311 the averages are 39.3% for the scratch encoder, 56.8% for encoder-free and 51.7% for in-fusion. Within each seed, encoder-free was
also ahead of in-fusion at 175, 233 and 311, sometimes by less than a point. As in the Shapes test, this is the opposite of what the paper finds for
encoder-free.

**The scratch encoder was the most reliable at counting.** Always giving the most common answer scores 47.4%. At 311 the scratch encoder's three runs
scored 83.4% to 86.0%. In-fusion's scored 82.3%, 75.0% and 47.9%, and encoder-free's 87.0%, 50.5% and 47.4%. The designs seem to pick
this skill up suddenly or not at all within the training given, so one question type can move the average by several points.

**The level finish hides these two differences.** The scratch encoder lost ground on reading and won it back on counting. Leaving counting out, the averages
at 311 would be 71.7%, 78.7% and 76.7%, with no overlap between designs. That calculation was made after seeing the results, so it helps
explain the average but is not a finding of its own. The average over all five types, chosen beforehand, remains the main score.

**Text-only questions were too variable to rank.** At 311 the scratch encoder's runs range from 69.9% to 100.0%, encoder-free's from 88.2% to 99.4%, and
in-fusion's from 87.3% to 99.7%.
<!-- /write:hard:report -->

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

### 5.3 House numbers

<!-- write:houses:report -->
**Encoder-free read real house numbers best.** Every encoder-free run beat every scratch encoder run at all four budgets. At 164 the averages are 82.1% for
encoder-free, 79.3% for in-fusion and 78.2% for the scratch encoder. This is again the opposite of what the paper finds for reading.

**Its lead over the scratch encoder shrank with training,** from 10.6 points at 41 to 3.9 points at 164. Scores were still rising at 164, so the order could
change with more training.

**In-fusion was between the two on average.** Every in-fusion run beat every scratch encoder run at 41, 82 and 123. At 164 the gap is 1.2 points and the runs overlap. Within
each seed, encoder-free was ahead of in-fusion at every budget, but across seeds their runs overlap or almost touch.

**The models are reading the photos.** With the wrong photo, every design scores about 1.3%. Always answering "2", the most common number in the
test photos, would score 3.1%.

**This test says nothing about language.** Its text-only questions are very simple, and every run got 100% of them right.
<!-- /write:houses:report -->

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

## 6. Against the paper

| The paper's finding | Shapes | Faint shapes and House numbers |
|---|---|---|
| In-fusion is comparable to a separate encoder (Section 5) | **Consistent.** Ahead early, level at the end | **Consistent.** Faint shapes: ahead early, level at the end. House numbers: ahead early, runs overlap at the end |
| Encoder-free trails a separate encoder (Section 4) | **Not seen.** Ahead on average at every budget | **Not seen.** Ahead on average at every budget in both tests |
| The encoder-free gap is largest on reading text and charts (Section 4) | **Not seen.** At 107, encoder-free read the number better than the scratch encoder | **Not seen.** Encoder-free read numbers better in both tests |
| Language scores are comparable across designs (Sections 4 and 5.4) | **Only with enough training.** Different at 107, equal from 161 | **Unclear.** Faint shapes: too variable to rank. House numbers: too easy, 100% for all |
| The comparisons hold from half to twice the learning rate (Appendix F.2) | **Consistent.** The order here did not change either | Not tested |
| A pretrained encoder has no advantage (Section 3) | Not tested | Not tested |

<!-- write:all:comparison -->
**In-fusion: agrees.** The paper finds in-fusion comparable to a separate encoder. Here it was ahead on average at all 12 points of comparison (three tests, four budgets
each), and by a point or less at the highest budget of the two generated tests.

**Encoder-free: disagrees.** The paper finds that encoder-free trails. Here it was also ahead of the scratch encoder on average at all 12 points. At the highest budget the
lead was 0.3 points on Shapes, 1.0 on Faint shapes and 3.9 on House numbers. The runs do not overlap on Shapes, where all scores are near 100%, or on House numbers. They do on Faint
shapes. Held-out caption loss, which the paper uses as a second check, was also lower for encoder-free than for the scratch encoder at all 12 points.

**Reading: disagrees most clearly.** The paper finds its largest encoder-free gap on text and charts. Here, encoder-free read numbers better than the scratch encoder in all three tests.
Reading one printed number is much simpler than the documents and charts in the paper's benchmarks, so the two are not the same skill.

**Which of the two did better depends on the test.** In-fusion learned Shapes faster. Encoder-free read house numbers better.
<!-- /write:all:comparison -->

Where the results disagree, size is one possible reason. The paper's smallest language model has 0.6 billion parameters, about 300 times
the largest model here. Between 0.6 and 6.4 billion the paper found the same pattern at every size (Section 5.4), but it did not test smaller ones. Shukor et al. (2025) report that models without an encoder match or slightly beat those with one, mainly at smaller sizes. This test cannot tell
that apart from the other differences listed next.

## 7. Limitations

- **Tiny models.** About 2 million parameters. Nothing here shows what happens at useful sizes.
- **Three seeds.** Enough to show that runs vary a lot, not enough for firm conclusions about small gaps. No significance tests were run.
- **Mostly generated pictures.** Two of the three tests use drawn shapes and a small vocabulary. The third has real photos but one question.
- **Thin learning-rate evidence.** One seed, on the Shapes test. The later tests give the scratch encoder a different rate from the other two.
- **Difficulty tuned on one design.** See Section 4.2.
- **Compute, not time.** Budgets count matrix multiplications. They leave out other work and say nothing about speed on real hardware.
- **No pretrained encoder.** The paper's first finding, and the most common real-world setup, were not tested.
- **Other differences from the paper.** Half the training rows have pictures, instead of 30%. Questions are part of the main training, instead of a
  separate stage afterwards. The loss is averaged separately over picture rows and text rows. Muon treats each attention matrix as a whole, not per
  head. The paper measures real benchmarks, while these are purpose-made questions.

## 8. Conclusion

<!-- write:all:conclusion -->
The three questions from Section 1, for models of about 2 million parameters:

1. **Is in-fusion at least as good as a separate encoder?** Yes. It was ahead on average in every test and at every budget, though often only slightly by the end.
2. **Does encoder-free fall behind?** No. It was also ahead of the scratch encoder on average throughout. The one clear exception was counting faint shapes, where the scratch encoder was
   the most reliable.
3. **Is the gap largest for reading?** Reading did separate the designs clearly, but in the other direction: encoder-free was better at it than the scratch encoder.

So at this size, a separate encoder trained from scratch brought no overall advantage. That supports the paper's claim that a separate encoder is not essential, but not its finding that
vision needs its own parameters. Size is one possible reason, and Shukor et al. (2025) also found encoder-free models strongest at small sizes. But the paper saw encoder-free trail at every size it tried, from 0.6 to 6.4 billion
parameters, so size could explain the difference only if the pattern changes somewhere below that range. Nothing here tests that. The useful next steps would be larger models, more seeds, and a
learning-rate check on every test.
<!-- /write:all:conclusion -->

## 9. Reproducing this

Everything ran on one Apple M1 computer with 16 GB of memory. The [README](README.md#run-it-yourself) has the commands. Every score is in `results/`, one
line per design, seed, learning rate and budget, and the tables and charts here are made from those files. The data for each step
depends only on the seed and the step number, so the training rows are the same on every machine. Scores may still differ slightly on other hardware.

The SVHN photos are for non-commercial use only. Apart from the twelve pictured in Section 3.4, they are not
included and have to be downloaded from Stanford.

## References

- Ansel, J., Yang, E., He, H., et al. (2024). PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph
  Compilation. *ASPLOS 2024*. [doi:10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366)
- Brown, E.\*, Hoang, C.\*, Qian, S., Li, S.-W., Lewis, M., Ghazvininejad, M., Zettlemoyer, L., Beyer, L., Ren, M.†, Verbeek, J.†, Xie, S.†, and
  Xu, H.† (2026). Unbundling Multimodal Vision Encoding. [arXiv:2611.17334](https://arxiv.org/abs/2611.17334). (\* equal contribution, † equal advising)
- Goodfellow, I. J., Bulatov, Y., Ibarz, J., Arnoud, S., and Shet, V. (2013). Multi-digit Number Recognition from Street View Imagery using Deep
  Convolutional Neural Networks. [arXiv:1312.6082](https://arxiv.org/abs/1312.6082)
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. (2024). Muon: An optimizer for hidden layers in neural
  networks. [kellerjordan.github.io/posts/muon](https://kellerjordan.github.io/posts/muon/)
- Loshchilov, I., and Hutter, F. (2019). Decoupled Weight Decay Regularization. *ICLR 2019*. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- Netzer, Y., Wang, T., Coates, A., Bissacco, A., Wu, B., and Ng, A. Y. (2011). Reading Digits in Natural Images with Unsupervised Feature
  Learning. *NIPS Workshop on Deep Learning and Unsupervised Feature Learning*. [ufldl.stanford.edu/housenumbers](http://ufldl.stanford.edu/housenumbers)
- Shukor, M., Fini, E., Turrisi da Costa, V. G., Cord, M., Susskind, J., and El-Nouby, A. (2025). Scaling Laws for Native Multimodal Models.
  *ICCV 2025*. [arXiv:2504.07951](https://arxiv.org/abs/2504.07951)

## Appendix: full tables

Each cell is the average of three seeds, with the lowest and highest in brackets. "Compute" is in trillions of operations.

**Shapes**

<!-- auto:full-main -->
| Compute | Design | Picture questions | Colour | What shape | Where | How many | Reading the number | Text-only questions | Wrong picture | Caption loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 54 | Scratch encoder | 35.5% (33.1–38.9) | 49.3% (47.9–50.2) | 23.0% (19.1–25.9) | 36.9% (36.0–38.0) | 68.2% (60.0–82.3) | 0.2% (0.0–0.3) | 57.8% (53.7–60.7) | 18.0% (14.5–19.8) | 0.570 (0.512–0.669) |
| 54 | Encoder-free | 39.6% (39.3–39.9) | 47.2% (46.0–48.9) | 26.4% (24.3–28.6) | 38.1% (34.6–40.0) | 85.8% (84.1–87.1) | 0.4% (0.3–0.4) | 64.9% (64.4–65.3) | 14.9% (14.6–15.2) | 0.505 (0.476–0.550) |
| 54 | In-fusion | 62.5% (59.3–66.0) | 82.6% (79.9–85.8) | 82.8% (73.9–87.5) | 72.9% (61.3–80.3) | 73.4% (56.9–82.8) | 0.5% (0.2–0.8) | 75.8% (65.5–88.7) | 16.4% (14.4–19.6) | 0.420 (0.391–0.445) |
| 107 | Scratch encoder | 72.1% (60.0–82.4) | 78.4% (51.2–95.9) | 96.4% (95.5–97.4) | 60.1% (36.9–72.0) | 98.0% (97.3–98.3) | 27.5% (15.6–49.2) | 80.8% (76.9–86.5) | 14.9% (14.7–15.2) | 0.158 (0.097–0.190) |
| 107 | Encoder-free | 85.3% (74.7–94.6) | 80.1% (50.0–96.0) | 97.1% (93.3–99.5) | 77.2% (41.0–95.8) | 97.5% (97.3–97.7) | 74.6% (51.2–87.4) | 93.4% (85.3–98.8) | 14.9% (14.7–15.2) | 0.059 (0.031–0.111) |
| 107 | In-fusion | 96.8% (95.5–98.2) | 99.9% (99.9–99.9) | 99.6% (99.3–99.9) | 99.9% (99.8–100.0) | 96.8% (94.8–97.9) | 87.7% (80.2–93.5) | 99.9% (99.8–100.0) | 15.0% (14.8–15.2) | 0.026 (0.016–0.038) |
| 161 | Scratch encoder | 98.7% (98.3–99.0) | 100.0% (100.0–100.0) | 99.6% (99.3–99.8) | 99.7% (99.5–99.8) | 99.4% (99.1–99.6) | 95.1% (93.0–96.6) | 100.0% (100.0–100.0) | 15.0% (14.8–15.0) | 0.012 (0.009–0.016) |
| 161 | Encoder-free | 99.3% (99.2–99.4) | 99.7% (99.4–100.0) | 99.8% (99.5–99.9) | 99.9% (99.7–100.0) | 99.2% (99.0–99.3) | 98.2% (97.7–98.9) | 100.0% (99.9–100.0) | 14.8% (14.5–15.1) | 0.006 (0.005–0.008) |
| 161 | In-fusion | 99.2% (99.0–99.3) | 99.9% (99.9–99.9) | 99.6% (99.4–99.8) | 99.9% (99.8–100.0) | 98.6% (97.5–99.3) | 97.9% (97.8–97.9) | 100.0% (100.0–100.0) | 14.8% (14.6–15.0) | 0.004 (0.004–0.005) |
| 215 | Scratch encoder | 99.4% (99.3–99.4) | 100.0% (99.9–100.0) | 99.8% (99.4–100.0) | 99.6% (99.3–99.9) | 99.5% (99.2–99.6) | 97.9% (97.6–98.4) | 100.0% (100.0–100.0) | 14.8% (14.6–15.0) | 0.004 (0.003–0.005) |
| 215 | Encoder-free | 99.7% (99.6–99.7) | 99.9% (99.8–100.0) | 99.8% (99.8–99.9) | 100.0% (100.0–100.0) | 99.3% (98.7–99.8) | 99.3% (99.2–99.5) | 100.0% (100.0–100.0) | 14.8% (14.7–14.9) | 0.002 (0.002–0.003) |
| 215 | In-fusion | 99.7% (99.6–99.8) | 100.0% (100.0–100.0) | 100.0% (100.0–100.0) | 99.9% (99.8–100.0) | 99.2% (99.0–99.4) | 99.4% (98.9–99.7) | 100.0% (100.0–100.0) | 15.2% (14.8–15.6) | 0.002 (0.002–0.003) |
<!-- /auto:full-main -->

**Faint shapes**

<!-- auto:full-hard -->
| Compute | Design | Picture questions | Colour | What shape | Where | How many | Reading the number | Text-only questions | Wrong picture | Caption loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 117 | Scratch encoder | 22.7% (21.3–24.6) | 36.0% (33.4–38.8) | 14.5% (11.9–18.9) | 15.3% (13.8–18.0) | 47.4% (47.4–47.5) | 0.0% (0.0–0.0) | 54.1% (51.3–58.9) | 15.4% (15.2–15.6) | 0.665 (0.648–0.683) |
| 117 | Encoder-free | 27.2% (24.1–29.3) | 38.7% (31.7–43.1) | 24.7% (20.5–28.0) | 25.4% (15.8–30.4) | 47.4% (47.4–47.4) | 0.0% (0.0–0.0) | 54.6% (48.2–58.0) | 15.5% (15.3–15.8) | 0.552 (0.521–0.579) |
| 117 | In-fusion | 32.4% (29.8–36.2) | 35.7% (31.4–43.1) | 53.4% (43.0–59.4) | 25.6% (17.1–32.7) | 47.4% (47.4–47.5) | 0.0% (0.0–0.0) | 51.5% (40.2–58.6) | 15.2% (15.0–15.4) | 0.539 (0.529–0.545) |
| 175 | Scratch encoder | 33.4% (30.0–40.0) | 46.6% (43.8–51.4) | 34.1% (15.9–66.1) | 29.5% (23.5–34.2) | 57.0% (48.2–64.1) | 0.0% (0.0–0.1) | 69.9% (69.5–70.2) | 13.6% (12.4–15.1) | 0.501 (0.477–0.518) |
| 175 | Encoder-free | 57.8% (56.6–59.2) | 77.4% (75.4–78.7) | 79.3% (78.1–80.0) | 75.8% (73.9–77.6) | 47.4% (47.4–47.4) | 8.9% (6.3–12.8) | 59.2% (58.7–59.6) | 15.4% (14.9–15.7) | 0.338 (0.328–0.348) |
| 175 | In-fusion | 53.6% (46.8–57.2) | 71.4% (61.7–77.3) | 77.8% (76.8–78.6) | 65.6% (46.6–76.6) | 47.4% (47.4–47.4) | 5.9% (1.3–12.0) | 55.7% (50.9–58.5) | 15.4% (15.3–15.6) | 0.371 (0.337–0.405) |
| 233 | Scratch encoder | 56.4% (50.7–61.6) | 69.8% (61.2–79.2) | 67.2% (48.0–80.1) | 59.3% (49.7–73.7) | 75.7% (73.0–78.3) | 10.0% (2.1–18.8) | 78.1% (69.0–95.2) | 12.4% (12.2–12.8) | 0.344 (0.319–0.372) |
| 233 | Encoder-free | 68.2% (67.2–68.9) | 83.5% (82.9–84.4) | 84.2% (83.4–84.6) | 84.6% (84.3–84.9) | 48.2% (47.4–49.7) | 40.6% (36.1–45.5) | 83.5% (74.1–88.7) | 15.3% (14.9–15.6) | 0.249 (0.245–0.255) |
| 233 | In-fusion | 65.5% (63.9–67.1) | 82.8% (80.9–85.3) | 82.7% (81.9–83.8) | 82.5% (80.8–84.0) | 47.4% (47.4–47.4) | 32.3% (27.2–41.0) | 81.0% (66.5–88.2) | 15.5% (15.3–15.6) | 0.272 (0.257–0.281) |
| 311 | Scratch encoder | 74.3% (73.9–75.0) | 83.7% (80.5–85.7) | 83.5% (81.5–85.1) | 80.5% (76.4–83.5) | 84.7% (83.4–86.0) | 39.3% (30.9–46.7) | 80.4% (69.9–100.0) | 12.6% (12.4–12.7) | 0.245 (0.240–0.249) |
| 311 | Encoder-free | 75.3% (72.1–80.1) | 85.9% (85.7–86.1) | 86.1% (85.6–86.7) | 85.9% (84.8–87.1) | 61.6% (47.4–87.0) | 56.8% (55.8–57.7) | 92.1% (88.2–99.4) | 13.7% (12.6–15.3) | 0.208 (0.208–0.209) |
| 311 | In-fusion | 75.0% (70.8–77.1) | 84.8% (84.0–85.7) | 85.3% (84.7–85.8) | 84.8% (84.0–86.1) | 68.4% (47.9–82.3) | 51.7% (48.5–56.3) | 95.4% (87.3–99.7) | 13.6% (12.6–15.5) | 0.221 (0.215–0.226) |
<!-- /auto:full-hard -->

**House numbers.** "Caption loss" here is the loss on the numbers in the test photos.

<!-- auto:full-houses -->
| Compute | Design | Reading the number | Text-only questions | Wrong picture | Caption loss |
| --- | --- | --- | --- | --- | --- |
| 41 | Scratch encoder | 50.1% (48.7–51.3) | 100.0% (100.0–100.0) | 1.3% (1.3–1.4) | 0.778 (0.758–0.804) |
| 41 | Encoder-free | 60.7% (56.9–63.3) | 100.0% (100.0–100.0) | 1.3% (1.3–1.4) | 0.599 (0.564–0.656) |
| 41 | In-fusion | 55.3% (54.1–56.9) | 100.0% (100.0–100.0) | 1.3% (1.3–1.4) | 0.693 (0.670–0.709) |
| 82 | Scratch encoder | 69.1% (68.9–69.3) | 100.0% (100.0–100.0) | 1.3% (1.3–1.3) | 0.458 (0.455–0.465) |
| 82 | Encoder-free | 74.6% (72.4–75.8) | 100.0% (100.0–100.0) | 1.3% (1.2–1.3) | 0.385 (0.366–0.415) |
| 82 | In-fusion | 71.1% (70.1–72.7) | 100.0% (100.0–100.0) | 1.2% (1.1–1.3) | 0.436 (0.417–0.445) |
| 123 | Scratch encoder | 75.1% (74.7–75.4) | 100.0% (100.0–100.0) | 1.3% (1.2–1.3) | 0.372 (0.362–0.377) |
| 123 | Encoder-free | 79.3% (78.1–80.4) | 100.0% (100.0–100.0) | 1.3% (1.2–1.3) | 0.311 (0.292–0.329) |
| 123 | In-fusion | 76.7% (75.9–78.0) | 100.0% (100.0–100.0) | 1.3% (1.2–1.3) | 0.345 (0.330–0.354) |
| 164 | Scratch encoder | 78.2% (78.1–78.3) | 100.0% (100.0–100.0) | 1.3% (1.3–1.3) | 0.325 (0.316–0.330) |
| 164 | Encoder-free | 82.1% (80.4–83.3) | 100.0% (100.0–100.0) | 1.3% (1.2–1.3) | 0.267 (0.256–0.287) |
| 164 | In-fusion | 79.3% (77.8–80.9) | 100.0% (100.0–100.0) | 1.2% (1.2–1.3) | 0.311 (0.284–0.334) |
<!-- /auto:full-houses -->
