<!-- Every sentence on the website that depends on the results is in this file.
     Edit it, then run:  .venv/bin/python publish/build.py
     **bold** and [links](https://example.com) work. Leave a blank line between paragraphs. Keep the ## headings and the write: markers. -->

## introduction

This is a small, independent test of that idea, with models tiny enough to train on a laptop. In all three tests, **building the looking in worked at
least as well** on average as a separate encoder, which fits the paper. But so did **having no encoder at all**, which does not.

## shapes

- **In-fusion learned fastest.** At the two smaller amounts of training, its worst run beat the best run of both other designs.
- **Encoder-free kept up with the scratch encoder.** It was ahead on average every time. At 107 their runs overlap, so this is not firm.
- **Reading the number separated them most.** At 107, every encoder-free run read it better than every scratch encoder run. The paper found the
  opposite.
- **Then the test gets too easy.** From 161 on, every design gets about 99% right. That is why two harder tests were added.

## faint shapes

<!-- write:hard:site -->
- **All three finished level.** With the most training, each design got 74% to 75% right on average, and their runs overlap.
- **The scratch encoder took longer to get there.** At 175 and 233, every run of the other two designs beat every one of its runs.
- **It was also the weakest at reading the number.** It ended at 39%, against 57% for encoder-free and 52% for in-fusion. The paper found the opposite
  for encoder-free.
- **But it was the best at counting.** It learned to count in all three runs. In-fusion did in two, and encoder-free in one. That is why the averages
  end up level.
<!-- /write:hard:site -->

## house numbers

<!-- write:houses:site -->
- **Encoder-free read real numbers best.** With the most training it got 82% right, against 79% for in-fusion and 78% for the scratch encoder.
- **It beat the scratch encoder every time.** At every amount of training, each of its runs beat every scratch encoder run. The paper found the opposite.
- **The lead shrank with more training,** from 11 points to 4.
- **The models really are reading the photos.** Shown the wrong photo, they get about 1% right.
<!-- /write:houses:site -->

## putting it together

<!-- write:all:site -->
**At this very small size, a separate encoder brought no overall advantage.** Both designs without one were ahead of it on average in every test, at every amount
of training. By the end the gaps were small: a point or less on the two tests with drawn pictures, and up to 4 points on real house numbers.

- **In-fusion did at least as well as the scratch encoder.** That fits the paper.
- **So did encoder-free,** and it was better at reading numbers in all three tests. The paper found that it falls behind, most of all on reading.
- **The scratch encoder won at one thing.** It was the most reliable at counting faint shapes.

Size may be one reason for the difference. The paper’s smallest model is about 300 times bigger, and an earlier study also found that encoder-free models do well
when they are small. This project didn’t test bigger ones, so it can’t say for sure.
<!-- /write:all:site -->

## does a language model need a separate vision encoder

Not in these tests, with very small models. Both designs without a separate encoder did at least as well on average as the one that has it, on two sets of
computer-drawn pictures and on real photos of house numbers.

<!-- write:all:question -->
That doesn’t settle the question for real products. These models are about 300 times smaller than the smallest in the paper, and the paper found that encoder-free models fall
behind at every size it tried.
<!-- /write:all:question -->

## do these results agree with the paper

Partly. In-fusion did at least as well as a separate encoder in all three tests, which fits the paper. Encoder-free did not fall behind, and read numbers better than the
scratch encoder, which doesn’t fit. An earlier study, Shukor et al. (2025), found that encoder-free models match or slightly beat those with an encoder, mainly at smaller
sizes. The paper’s authors think that study may have under-trained its encoder, or used a measure that hid the encoder’s benefit. This project
neither proves nor disproves the paper.
