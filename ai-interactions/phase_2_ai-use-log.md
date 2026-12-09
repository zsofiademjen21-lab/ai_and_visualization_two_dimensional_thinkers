# AI-Use Log, Phase II (AI-aided pair)

AI-aided pair: Daniel Morgunov (k12141900), Zsófia Demjén-Nagy (k12413807)

AI tool: Claude Code (Claude Opus 5.5). Claude wrote and ran all the code. We chose the questions, checked the setup, looked at the images and maps, and decided what to keep. All code, results and figures are in [`../phase_2_ai_aided/`](../phase_2_ai_aided/). The written results are in [`report_phase2.md`](../phase_2_ai_aided/report_phase2.md).

Each entry says what we asked or what Claude did, what went wrong (if anything), what we decided, and what we learned.

---

## 1. Giving Claude the Phase II questions

**Prompts:** We gave Claude our three Phase II hypotheses ("Questions for Phase II"), one per prompt:
1. **Tidal tails:** On irregular galaxies, does the model look at the core and colour, or at the tidal tails?
2. **Spiral arms:** Does it need the arms to say Spiral?
3. **Own group:** Are irregulars their own group inside the model?

---

## 2. Choosing the methods

**What Claude suggested:** One script per question. Each one uses information from inside the model and at least two techniques:

| | Internal information | Techniques |
|---|---|---|
| 1 | gradients and activations | Grad-CAM, Integrated Gradients (compared with each other), colour attribution from a grey version of each image |
| 2 | features, logits, gradients | an edit that removes only the arms step by step, followed through feature space, and Grad-CAM on arm pixels vs the gaps between arms |
| 3 | features after every stage | linear probes per stage, silhouette, t-SNE map, position between the Spiral and Irregular groups vs volunteer votes |

**Our decision:** Accepted. Every question uses information from inside the model and at least two techniques, as the course asks.

---

## 3. Checking the setup first

**What Claude did:** It reused the Phase I model loader and checked that the new code gives the same answers as in Phase I. On a random sample, the logits differ by less than 0.00001. It also checked that its Grad-CAM code, which starts the model halfway through, gives the same output as the normal model.

**Our decision:** Accepted. This is the Phase I lesson again: check the setup before trusting any result.

---

## 4. Integrated Gradients needed more steps

**What went wrong:** With 16 steps, Integrated Gradients did not add up. The attributions should add up to the change in the logit, but they were about 70% off (−3.7 out of 5.5). With 32 steps the error was about 10%, and with 48 steps about 2%.

**What changed:** Claude now uses 48 steps and saves the error for every image, so we can check it.

**What we learned:** Default settings can give wrong results, just like in Phase I. Attribution methods have built-in checks like this one, and we should use them.

---

## 5. The two attribution methods disagree

**What Claude found in the test run:** For the same galaxy, Grad-CAM and Integrated Gradients sometimes point to very different places (rank correlation as low as −0.85). Integrated Gradients gives most of the credit to the bright core.

**Claude's explanation:** Integrated Gradients compares each pixel with a starting image (here an empty sky image). Bright pixels differ the most, so they get more credit. A strong core result from Integrated Gradients alone could come from the method itself.

**Claude's suggestion:** Do not pick one method. Use the places where both methods agree as a result.

**Our decision:** Accepted. This became the rule for the tidal-tails hypothesis: we only say *where* the model looks when both methods agree (section 10).

---

## 6. The arm-removal edit

**What Claude did:** To test the spiral-arms hypothesis, it made an edit that replaces each spiral with a smooth copy of itself. The copy takes the median brightness and colour along ellipses that follow the galaxy's shape. Size, brightness, shape, direction and colour stay the same. Only the arms (and other uneven structure) disappear. A strength setting goes from the original (0) to no arms (1). Ellipticals get the same edit as a control.

**Check:** Claude showed the edit for four spirals and one elliptical, and we looked at them before running the test.

**What went wrong:** The smooth copy had no pixel noise, so the galaxy looked too clean. The model might react to that and not to the missing arms. Claude added noise at the same level as the image's own sky noise.

**What we learned:** The same as in Phase I: look at edited images before running a test, and check for artefacts.

---

## 7. First spiral-arms result, later corrected

**Result of the first run** (replaced, see section 8): Removing the arms changes the answer for about half of the spirals.
- Share of correctly classified spirals still called Spiral, from strength 0 to 1: 100% → 98% → 83% → 65% → 44%. The other 55% become Elliptical. This is the same for barred, tight and loose spirals.
- Control: ellipticals with the same edit stay Elliptical (95%). So the edit itself does not push galaxies towards Elliptical.

**The techniques disagree:** Grad-CAM gives the arm pixels and the gaps between the arms the same attention (0.98 for both). The edit shows that the arms matter, but Grad-CAM is too coarse to see them.

**Open question:** Why do 44% of spirals stay Spiral without arms?

---

## 8. Spiral-arms follow-up, and a bug we found by looking at the images

**What Claude did:** It compared the spirals that stay Spiral without arms with those that change. The ones that stay are bluer (median colour −0.10 vs 0.02, p = 0.002), flatter (axis ratio 0.77 vs 0.85, p < 0.001) and a little larger. This is only a correlation. So Claude wrote a follow-up test that changes one thing at a time: no arms + grey (no colour), and no arms + round (same area, round shape).

**What went wrong:** In the follow-up images, flat spirals became too round after the arms were removed. The shape was measured in a round window, so sky noise and stars made galaxies look rounder. The first spiral-arms run tested "rounder" as well as "no arms", and rounder galaxies look more Elliptical. So the first numbers in section 7 make the arms look more important than they are.

**What changed:** The shape is now measured only from galaxy pixels, in an elliptical window that is adjusted a few times. Flat galaxies stay flat. The new axis ratio agrees well with the Phase I measurement (correlation 0.82). The spiral-arms test was run again with the fixed edit. The old results are kept in `cache/` for comparison.

**What we learned:** Check edited images for the hardest cases (here very flat galaxies), not just a few random ones. Our first check used random spirals and missed this.

**Result after the fix (updated in section 11):**
- With the arms removed, 53% of spirals are still called Spiral (the first, wrong run said 44%). Tight and barred spirals keep the answer more often (57–58%) than loose spirals (44%). Ellipticals with the same edit stay Elliptical (96%).
- One change at a time: original + grey 97% Spiral, no arms 53%, no arms + grey 38%, no arms + round 12%.
- So the model uses the arms. Without them, the flat disc shape is the main thing left. Colour helps a little, but only when the arms are gone.
- Inside the model (final features, PCA map), removing the arms moves spirals towards the Elliptical group, even when they are still called Spiral.
- Grad-CAM still gives the arms and the gaps between them the same attention (0.97 vs 1.00). The map does not show what the edit shows.

---

## 9. Own-group results (feature space)

**What Claude did:** It took the features after each of the four ConvNeXt stages and the final 640 features for all 3,547 validation images. It trained linear probes on them, measured how well each class forms its own group (silhouette), made a t-SNE map, and compared where irregulars sit with the Phase I volunteer votes.

**Result:**
- Irregular has no group of its own: silhouette −0.05, against 0.40–0.67 for the other classes. On the map, missed irregulars lie inside the Spiral and Elliptical groups.
- Even a balanced probe on the final features finds only 64% of irregulars (the model itself: 56%), against 92–97% for the other classes. So the information is mostly missing from the features. The last layer (trained without class weights) is not the only problem.
- Irregulars get a little easier to find in deeper stages (41% → 60% → 64%), but stay far behind.
- For the 86 irregulars with volunteer votes: the closer an irregular is to the Spiral group, the more volunteers saw a spiral (ρ = −0.48). The same holds for Elliptical and "smooth" (ρ = −0.59). There is no link with how many volunteers saw a disturbance (ρ = 0.05). So the features show how spiral-like or smooth an irregular looks, not how disturbed it is.

**Check:** All labelled irregulars have a high disturbance vote (50–100%), so the range is narrow. This may make the last correlation weaker.

---

## 10. Tidal-tails results (where the model looks), and Grad-CAM failing

**What Claude did:** It made Grad-CAM maps for all 3,547 validation images and ran Integrated Gradients on 305 galaxies. It also ran Integrated Gradients from the grey version to the colour version of the 205 irregulars (about 2 hours in total).

**Result:**
- Neither method shows the model relying mainly on the far outskirts, where tidal tails are. They get less than their fair share of the evidence in every group.
- Missed irregulars look inside like the class they are called. For irregulars called Spiral, Grad-CAM puts the Spiral evidence in the core and the Irregular evidence around it. Integrated Gradients does not confirm the core part, so this is only a hint.
- Colour pushes missed irregulars towards Spiral (+0.63 logits, p = 1e-7). In grey, 24% of them become Irregular. Colour does not push towards Elliptical, which agrees with the Phase I recolouring test.

**What went wrong:** In the example maps, Grad-CAM often lit up a frame of empty sky and not the galaxy. This happened most for irregulars called Elliptical, and also for some correct ellipticals and recognised irregulars. Claude's explanation: in the late layers each cell sees most of the image, and the model's head normalises the features (LayerNorm), which Grad-CAM does not handle well. Claude also wrote the first figure titles ("the evidence sits in the core") before looking at the maps, and they claimed too much.

**What changed:** The titles now say only what both methods agree on. The example figure shows the Grad-CAM failure openly, as a failed design with an explanation, which the course allows. Grad-CAM positions are used only where Integrated Gradients agrees.

**What we learned:** When two explanation methods disagree, that is a finding, not something to hide. Look at example maps before trusting summary numbers.

---

## 11. A second bug in the edit: close neighbours

**What we noticed:** Looking at the follow-up check picture again (`phase_2_ai_aided/figures/check_follow_up_before_fix.png`), one galaxy did not look right. The original was fairly round, but without arms it became a thin streak.

**What Claude did:** It checked all 450 edited galaxies and showed us the worst ones. When a neighbouring galaxy or a bright star sits close by, the shape measurement treats both as one object. The smooth copy then becomes a long streak that joins them. This affected about 1 in 10 edits (48 of 450). In the worst case, a round elliptical became a thin disc, and the model then called it Edge-on.

**What changed:** The shape is now measured only from the light of the central galaxy. Neighbours are split off first. We compared the old and new edits side by side for 16 of the affected galaxies (`phase_2_ai_aided/figures/check_neighbour_fix.png`). The new edit looked right in 15 of them, and one was hard to judge. The new shapes agree less with the Phase I axis ratio (correlation 0.67 instead of 0.75). The galaxies that cause this are the ones we checked by eye, so the Phase I measurement is thrown off by neighbours too. The spiral-arms test, the follow-up and the figures were run again. The old results are kept in `cache/before_neighbour_fix/`.

**Result after the second fix:**
- With the arms removed, 51% of spirals are still called Spiral (before this fix: 53%). Barred spirals keep the answer most often (58%), then tight (51%) and loose spirals (43%). Ellipticals with the same edit stay Elliptical (97%).
- One change at a time: original + grey 97% Spiral, no arms 51%, no arms + grey 34%, no arms + round 12%.
- The conclusions stay the same.

**What we learned:** A fixed bug can hide another one. Looking again at the check pictures, not only at the summary numbers, found a problem that a single check had missed.

---

## Which AI suggestions we accepted, changed or rejected

**Accepted**
- Working on exactly the three questions we gave it from the midpoint slide (section 1).
- The method plan: one script per question, each with internal information and at least two techniques (section 2).
- Checking the setup against Phase I before any analysis (section 3).
- 48 steps for Integrated Gradients, with the error saved for every image (section 4).
- Using the disagreement between Grad-CAM and Integrated Gradients as a result, not picking one method (section 5).
- The arm-removal edit with ellipticals as a control, and the follow-up that changes one thing at a time (sections 6 and 8).
- The own-group analysis (probes, silhouette, t-SNE, votes) as suggested (section 9).

**Changed**
- The arm-removal edit, three times. Sky noise was added because the smooth copy looked too clean (section 6). The shape measurement was fixed after flat galaxies came out too round (section 8), and again after close neighbours were measured as part of the galaxy (section 11). Each time the spiral-arms test was run again.
- The tidal-tails figure titles. They were written before looking at the maps and claimed too much. Now they say only what both methods agree on (section 10).
- How we report the tidal-tails results. We only say where the model looks when both methods agree, and we mark results that come from Grad-CAM alone.

**Rejected**
- The first spiral-arms numbers (44% still Spiral). The edit made flat galaxies rounder, so the arms looked more important than they are (sections 7 and 8).
- The edits where a close neighbour turned the galaxy into a streak (section 11).
- Grad-CAM positions where Grad-CAM lit up empty sky and not the galaxy (section 10).
- A strong "the evidence sits in the core" claim based only on Integrated Gradients, because that method favours bright pixels (sections 5 and 10).

## How the AI changed the direction of our analysis

- **We only trust a place when both methods point to it.** We planned to use Grad-CAM and Integrated Gradients just to check each other. But they often pointed to different places, and Grad-CAM sometimes showed empty sky. So for the tidal-tails hypothesis we only say where the model looks when both methods agree. Our question went from "where does the model look?" to "where do both methods say it looks?".
- **From maps to edits.** For the spiral-arms hypothesis, Grad-CAM gave the arms and the gaps between them the same attention, but removing the arms changed the answer for about half of the spirals. After that, when they disagreed, we trusted edits with controls more than attribution maps.
- **A new question inside the spiral-arms hypothesis.** Half of the spirals stayed Spiral without arms, which led to the follow-up test (grey, round). It showed that the flat disc is the main cue left, which we had not planned to test.
- **The own-group hypothesis: the model does not ignore the information, it mostly does not have it.** The linear probes showed that the information needed to recognise irregulars is mostly missing from the features. A better last layer would not fix this.
- **Our own role.** The most important corrections came from looking at images and maps: the too-round edit, the streaks caused by close neighbours, the empty-sky Grad-CAM maps and the titles that claimed too much. The AI planned and ran the analysis quickly, but these checks decided what we could claim.
