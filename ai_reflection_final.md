# AI Reflection: Whole Project

| Phase | AI-aided pair | Human-only pair |
|---|---|---|
| I  | Zsófia Demjén-Nagy (k12413807), Livia Koch (k09956227) | Daniel Morgunov (k12141900) |
| II | Daniel Morgunov (k12141900) | Livia Koch (k09956227), Zsófia Demjén-Nagy (k12413807) |

In Phase II, Daniel Morgunov did the AI-aided part, and Zsófia Demjén-Nagy worked in the human-only pair with Livia Koch. Zsófia Demjén-Nagy and Livia Koch did the summary files, the presentation slides and the videos. Daniel Morgunov did the AI-aided analysis on his own, so the two pairs' analyses were done by different people.

Tools: Claude Code (both phases), ChatGPT (Phase I).
Full records: [Phase I AI-use log](ai-interactions/phase_1_ai-use-log.md), [Phase II AI-use log](ai-interactions/phase_2_ai-use-log.md), [midpoint reflection](ai_reflection_midpoint.md).

## 1. Did the two pairs ask different questions or go in different directions?

**Phase I: different breadth, same starting point.** Both pairs started from accuracy per class and found the irregular blind spot. The human-only pair stayed close to the model's outputs: confidence per class, four simple image properties and a visual check of all 91 wrong irregulars. We went much wider: ten kinds of image edits, a map of the model's answers with clusters, a train vs validation comparison and the volunteers' votes.

**Phase II: same three topics, different angles.** Both pairs took their questions from the open points of the midpoint, so they ended up with the same three topics:

| Topic | Human-only pair | AI-aided pair |
|---|---|---|
| Where the model looks on irregulars | core vs outer parts, split by how the galaxy looks (disturbed or normal) | core and colour vs tidal tails, split by the model's answer |
| Irregulars as a group | own group, or a label problem? (eye labels) | own group inside the model? (volunteer votes) |
| Spiral arms | needed to say Spiral? (10 galaxies, external images) | needed to say Spiral? (300 spirals, control group) |

**1a. Directions the AI suggested that the human-only pair did not consider**
- *Phase I:* testing patterns by editing the images, which separates causes from coincidences. Checking the labels with the volunteers' votes. Looking at class imbalance after reading the author's code.
- *Phase II:* an edit that removes only the arms, with ellipticals as a control and one change at a time. Linear probes per stage, which ask whether the information is in the features at all. Comparing two attribution methods instead of trusting one.

**1b. Directions of the human-only pair that we overlooked**
- *Phase I:* confidence histograms per class, which show "confidently wrong" at a glance. A 2×2 near/far × blue/red table that separates two linked factors without any editing.
- *Phase II:* splitting the wrong irregulars by how they look. Covering the core or the outskirts directly (occlusion), which is simpler and more direct than our gradient methods. Testing on images from other telescopes, and blurring hand-drawn arm regions.

## 2. How did the visualisation designs differ?

**Phase I.** Ours were interactive and linked (map, calibration, confusion matrix, gallery) plus a findings page with 7 takeaways. Theirs were static charts and image grids, each showing one finding. Ours allowed more exploration but took much longer to check and to simplify.

**Phase II.** Ours summarise hundreds of galaxies per figure (ring profiles per group, fade curves, paths through feature space, probe curves, a t-SNE map), with a few example strips. Theirs show single galaxies (occlusion maps, Grad-CAM overlays, neighbour grids). Theirs are easier to follow. Ours support stronger claims but hide the single cases.

**2a. Did AI help with design alternatives, implementation or refinement?** Yes, mostly with implementation and refinement. Building the linked explorer by hand would not have been possible in the time. The AI also simplified the findings page when we asked, rewrote it for readers without a machine-learning background, and added n and legends to every chart. In Phase II it made the figures directly from the results, so we could redo them after every fix.

**2b. Were there inappropriate suggestions or implementation issues?**
- *Phase I:* the first map was built from the model's internal features, which belong to Phase II, so we replaced it with one based only on the model's outputs. The first findings page was far too detailed. The AI renamed "Irregular" to "disturbed" without telling us. Several charts had overlapping labels that only showed when rendered.
- *Phase II:* Grad-CAM often lit up empty sky instead of the galaxy. We kept one figure as a failed design with an explanation. The first figure titles were written before the AI had looked at the maps, and they claimed too much.

## 3. Did both pairs reach similar findings?

Yes, for the main results. Both found the irregular blind spot in Phase I. In Phase II both found that the tidal tails do not decide the answer (the human-only pair showed directly that covering the core changes it), that colour is not why red irregulars are called Elliptical, that Irregular has no clear group of its own inside the model, and that Grad-CAM does not show the spiral arms.

**3a. Findings one pair overlooked**
- *Only we:* loss of detail turns galaxies into "Elliptical" (Phase I). With the arms removed, 51% of spirals are still called Spiral, and the flat disc is the main cue left. The information to recognise irregulars is mostly missing from the features (probe 64% vs 92–97%). Colour pushes missed irregulars towards Spiral.
- *Only the human-only pair:* covering the core turns 83% of the disturbed-looking wrong irregulars into Irregular. Disturbed-looking wrong irregulars have more Irregular neighbours than normal-looking ones (26% vs 12%). We found no link with the volunteers' disturbance votes, so this point is not settled between the pairs.

**3b. Did AI contribute to misinterpretations?** Yes, several times. Most were caught before they reached our results.
- *Phase I:* the AI's visual impression was that about 16 of 40 confident mistakes were wrong labels. The volunteers' votes showed this explains only about 1 in 10 mistakes. It also claimed that the groups hidden among spirals on the map are disturbed spirals, which the votes did not support.
- *Phase II:* the first figure titles said "the evidence sits in the core", based mainly on Integrated Gradients, which favours bright pixels anyway. The first arm-removal edit made flat galaxies too round, so the arms looked more important than they are (44% instead of 51% still Spiral). A second bug merged close neighbours into the galaxy and turned about 1 in 10 edits into a long streak.

## 4. How did we collaborate with the AI?

**4a. Where AI was most and least helpful**
- *Most helpful:* setting up the model and reproducing the author's validation split, building pipelines and interactive views, running analyses at scale (Grad-CAM on all 3,547 validation images), suggesting ways to *test* an idea, and explaining why a method fails (for example why Grad-CAM breaks on this model).
- *Least helpful:* judging images, writing conclusions (they were often too strong), and first versions of image edits. None of the Phase II bugs caused an error message. Every time the numbers looked plausible.

**4b. Where human intervention mattered most**
- *Setting the direction.* We chose the questions. In Phase II we gave the AI our three hypotheses one per prompt, so it worked on our questions and not its own.
- *Looking at images.* Every correction that changed a result came from a human looking at example images or maps: the too-round edit, the streaks from close neighbours, the empty-sky Grad-CAM maps, and the overstated titles.
- *Insisting on outside evidence.* The volunteers' votes overturned the AI's label impression in Phase I.
- *Deciding what we can claim.* We only state where the model looks when both attribution methods agree, and we dropped weak findings (the Cigar-shaped Elliptical result in Phase I).

**4c. How our way of working evolved, and best practices**

In Phase I we started open-ended, and the AI filled the gaps with its own standard approach, even where that did not fit the task. Over time we gave it the rules up front, asked for simpler output for a clear audience, and asked it to test claims instead of describing patterns. In Phase II we started with exact questions, checked the setup against Phase I before any analysis, and looked at the edited test images before every run. Late in Phase II we went back to the check pictures and found a second bug that the first check had missed.

Best practices we found:
1. Give the AI the exact task rules and questions at the start.
2. Check the setup against a known result before trusting new numbers.
3. Test a pattern by changing the input, always with a control, and change one thing at a time.
4. Look at the test images before running the test, especially the hardest cases (very flat galaxies, close neighbours), not only a few random ones.
5. Use two methods, and treat their disagreement as a finding.
6. Check visual impressions and conclusions against outside data.
7. Read every summary sentence against the figure it describes. The AI tends to claim too much.
8. Keep the old results when fixing a bug, so you can see how much the fix changed.

## 5. Summary

Both pairs found the same main results in both phases, so AI was not needed to find the irregular blind spot or that the tails do not decide the answer. AI made the analysis much broader and moved us from observing to testing: recolouring and the volunteers' votes in Phase I, the arm-removal edit and the probes in Phase II. But the AI's first versions were often wrong in ways that looked right. What we could finally claim was decided by human checks, mostly by looking at images.
