# Presentation script (~5 minutes, 20 slides)

## Introduction (~0:15)

**Slide 1: Where does a galaxy classifier fail, and why?**
Hi everyone, we are the Two Dimensional Thinkers.
Our model, AstroVision-Advanced, looks at a picture of a galaxy and sorts it into one of five types: spiral, elliptical, edge-on disk, irregular or merger.
In Phase I we treated it as a black box. We only looked at what goes in and what comes out. Our question: where does it fail, and why?

## Human-only part (~1:50)

**Slide 2: First, by hand: same split, same 92.9%**
First, by hand, with no AI tools. We rebuilt the author's 80/20 split with the same seed and got exactly the reported 92.9%. For each of the 3,547 validation images we stored the answer, the confidence, and four properties: distance, size, core brightness and redness.

**Slide 3: The rarest class is also the weakest**
The 92.9% hides one problem. Irregular galaxies have only 876 training images, six times fewer than spirals, and only 56% of them are recognised.

**Slide 4: Four classes work, irregular galaxies don't**
The other four classes are between 91 and 98%. Most missed irregulars are called Spiral or Elliptical: 85 images, a third of all mistakes.

**Slide 5: On irregular galaxies, the model is confidently wrong**
For the other classes, a wrong answer comes with clearly lower confidence, so it warns you. For irregulars it doesn't: wrong answers have 87% confidence, almost the 95% of the right ones.

**Slide 6: The surest mistakes often look like fair answers**
Many of the 99–100% mistakes look like fair answers: a spiral with a close neighbour is called Merger, a disturbed galaxy with clear arms is called Spiral. These galaxies fit two classes.

**Slide 7: Image properties barely matter, except for irregulars**
For the other classes, the four properties make no difference: 94 to 96% in every group. Irregulars do best when near, large, faint-cored or blue.

**Slide 8: Colour matters more than distance**
Far galaxies also look redder, so we split by both. Near and blue irregulars work well, 70%. Red ones are called Elliptical about 30% of the time, near or far. So colour seemed to matter more than distance.

**Slide 9: Most irregulars called Elliptical don't look disturbed**
Is it the model or the label? We labelled all 91 wrong irregular answers by eye, with the prediction hidden. Only 24 clearly look disturbed. Most of the ones called Elliptical are smooth, round and reddish, like ordinary ellipticals.

**Slide 10: Partly the labels, partly the model**
So, our human-only conclusion: irregular is the weak spot, colour seemed to beat distance, and many labels are debatable. With only 205 irregulars and our own subjective labels, these numbers are noisy.

## AI-aided part (~2:00)

**Slide 11: Two AI tools: ChatGPT, Claude Code**
Now the AI-aided part. With ChatGPT we tested 25 new images, five per class, and edited one merger image in many ways. With Claude Code we used the full validation set and edited 1,820 galaxies one change at a time.

**Slide 12: On independent images, mergers look irregular**
On the new images, three of five mergers were called Irregular. This Hubble merger is called Irregular with 97%.

**Slide 13: Image quality didn't change the answer, framing did**
Greyscale, lower resolution, lower contrast and blur changed nothing. But cropping, a brighter background and a larger scale flipped it from Irregular to Spiral. The true answer, Merger, never appeared.

**Slide 14: When a galaxy loses detail, the model calls it an elliptical**
With Claude Code we tested causes by editing images. Shrink or blur a spiral, and the model starts calling it Elliptical. The cause is loss of detail, not size: without visible arms it looks like a smooth blob. Real ellipticals are not affected.

**Slide 15: Harmless edits flip the answer for irregular galaxies**
Irregular answers are fragile. Just rotating by 90 degrees changes many of them, far more than for other galaxies. The ones that flip have only 70% confidence, so they sit close to a tipping point.

**Slide 16: The model is often very sure even when it is wrong**
86 of the 252 mistakes, a third, have at least 90% confidence. And the volunteer votes show the label is wrong in only about 1 in 10 mistakes. Irregulars called Spiral are mostly disturbed spirals.

**Slide 17: What does not confuse the model**
Just as important: what didn't change anything. Making red irregulars bluer: still 32% Elliptical. So colour is not the cause, even though it looked like one; a smoother shape is the likely reason. A pattern in the data is not a cause: only the edit tells them apart.

**Slide 18: What the two AI tools did, and where we had to step in**
ChatGPT proposed experiments and made every edited image. Claude Code read the author's code, built the pipeline and ran the tests. But its first map used the model's internal features, which belong to Phase II, so we replaced it. Its own label judgement was wrong, and both tools kept digging into one topic, so we decided when to move on. The AI was best at proposing tests and worst at judging images by eye.

## Comparison and conclusion (~1:00)

**Slide 19: Humans saw the patterns, AI tested the causes**
Both approaches found the same blind spot. By hand we saw that colour seemed to matter; by editing images, the AI-aided work showed it does not. One question is still open: by eye many labels look debatable, while the votes say few are wrong, but they checked different galaxies.

**Slide 20: 92.9% hides one weak, unstable class**
To sum up: irregular is the blind spot. Test, don't just observe. It is not just bad labels. And sure isn't the same as right.
For Phase II we look inside the model: what does it look at on irregulars, does it need the arms to say Spiral, why does framing flip the answer, and are irregulars a group of their own inside the model? Thank you.
