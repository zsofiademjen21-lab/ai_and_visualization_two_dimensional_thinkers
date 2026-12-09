# Supplementary material

Visualisations and findings that support the final presentation but did not fit into its time limit. All of them come from the Phase II work of the AI-aided pair. The full Phase II report is [`phase_2_ai_aided/report_phase2.md`](phase_2_ai_aided/report_phase2.md).

| | Question | Why it matters for the presentation |
|---|---|---|
| [S1](#s1-are-the-attribution-maps-faithful) | Do the attribution maps show what the model really uses? | We base the tidal-tails answer on Integrated Gradients. This shows that it is the more faithful method. |
| [S2](#s2-does-the-tidal-tails-answer-depend-on-the-baseline) | Does the tidal-tails answer depend on the starting image of Integrated Gradients? | The sky baseline favours bright pixels. This shows that the conclusion holds with other baselines. |
| [S3](#s3-checking-the-arm-removal-edit) | Does the arm-removal edit remove only the arms? | The spiral-arms answer rests on this edit. Looking at it found two bugs that changed the numbers. |

---

## S1. Are the attribution maps faithful?

![Deletion test](phase_2_ai_aided/figures/h1_check_deletion.png)

**Why we checked.** For the tidal-tails hypothesis, Grad-CAM and Integrated Gradients often pointed to different places, and Grad-CAM sometimes lit up empty sky. Comparing two maps shows *that* they disagree, but not which one is right.

**What we did.** For each of the 305 galaxies, we replaced the 8 × 8 px patches that a map ranks highest with sky colour, a little more at each step, and recorded the probability of the predicted class. If a map finds what the model really uses, the probability should fall fast. A random order of patches is the reference.

**How to read it.** Left: mean probability over all galaxies as more patches are deleted. Right: the mean probability while the first 10% of patches are deleted, per group. Lower is better. The grey line between the markers shows how far each map is from random.

**Findings**
- Deleting the top 1% of patches drops the probability from 0.89 to 0.36 with Integrated Gradients, to 0.63 with Grad-CAM and to 0.88 with random patches.
- Over the first 10% of patches, Integrated Gradients beats the random order on 92% of galaxies, Grad-CAM on only 73%.
- For recognised irregulars, Grad-CAM is barely better than random (0.79 vs 0.89). So the Grad-CAM values for this group, such as its relatively high outskirts value (0.82), are the least reliable in our analysis.
- Averaging Integrated Gradients over three baselines (see S2) does not make it more faithful. The two curves are almost the same.
- Beyond about 20% deleted, random deletion also destroys the prediction. The patchy images no longer look like galaxy images (grey area). So we only compare the first 10%.

**What it changes.** It supports our rule from the report: we only state where the model looks when both methods agree, and where they disagree we trust Integrated Gradients more.

---

## S2. Does the tidal-tails answer depend on the baseline?

![Baselines](phase_2_ai_aided/figures/h1_check_baselines.png)

**Why we checked.** Integrated Gradients measures the change from a starting image (the baseline) to the real image. With an empty sky as the start, bright pixels differ the most and get the most credit, and the core is the brightest part. So a "the core matters" result could partly come from the method itself.

**What we did.** We repeated Integrated Gradients from two more baselines: a blurred copy of the galaxy (Gaussian, σ = 12 px) and sky with random noise. We also averaged the three normalised maps. Each marker is the median attention density of a group in one region (1 = attention in proportion to area).

**Findings**
- **The core leads with every baseline** (median density 28–75). The blurred baseline lowers it for ellipticals and for irregulars called Elliptical, but it stays far above the other regions.
- **The outskirts stay below fair share** in every group and with every baseline, with one exception: correct ellipticals with the blurred baseline (1.11).
- The blurred baseline gives the outskirts about 2–3 times more credit than the sky baseline (recognised irregulars 0.69 vs 0.25). So the exact values depend on the baseline, but the conclusion "the model does not rely mainly on the tidal tails" does not.
- Completeness check (the attributions should add up to the change in the logit): error 0.2% with the blurred baseline, 10% with noisy sky and 9% with the sky baseline.

---

## S3. Checking the arm-removal edit

The spiral-arms answer rests on an edit that replaces each galaxy with a smooth copy of itself (the median brightness and colour along ellipses that follow its shape). The copy should keep size, shape, orientation and colour, and lose only the arms. We looked at the edited images three times, and each time found something.

### First check: the edit looks right, but too clean

![First check](phase_2_ai_aided/figures/check_arm_removal_first.png)

Four spirals and one elliptical (bottom row, as a control), from the original (a=0) to no arms (a=1), with the removed structure (residual) and a zoom. The residuals show that the edit removes the arms and leaves the rest. The zoom showed that the smooth copy had no pixel noise. The model could react to that instead of the missing arms, so we added noise at the image's own sky level.

### Second check: flat galaxies became too round

![Follow-up check before the fix](phase_2_ai_aided/figures/check_follow_up_before_fix.png)

The follow-up test (no arms + grey, no arms + round) needed the galaxies' shape. In the follow-up images, flat spirals came out rounder than the original. The shape was measured in a round window, so sky noise and stars pulled the axis ratio towards round. Rounder galaxies look more Elliptical, so the first run made the arms look more important than they are: **44%** still Spiral without arms. After the fix: 53%.

### Third check: close neighbours turned galaxies into streaks

![Neighbour fix](phase_2_ai_aided/figures/check_neighbour_fix.png)

Row 2 of the second check still looked wrong. The galaxy is round, but without arms it became a thin streak. A scan of all 450 edited galaxies showed the cause: when a neighbouring galaxy or a bright star sits close by, the shape measurement treated both as one object. This affected about 1 in 10 edits (48 of 450). In the worst case (row 2 above), a round elliptical became a thin disc, and the model then called it Edge-on. The shape is now measured only from the light of the central galaxy, after splitting neighbours off. Left: original. Middle: before the fix. Right: after the fix.

**Effect on the result:** 51% of spirals are still called Spiral without arms (53% before this fix). Removing the arms and also making the galaxy round leaves 12% in both versions. The conclusions did not change, but the numbers in the report are from the final version.

**What this shows.** None of these bugs caused an error, and the numbers looked plausible every time. All three were found by looking at edited images, and the last two only by looking at the hardest cases (very flat galaxies, close neighbours).

---

**Reproducing.** S1 and S2: `python src/h1_checks.py` (about 2.5 h, after the Hypothesis 1 run), then `python src/make_figures.py checks`, both from [`phase_2_ai_aided/`](phase_2_ai_aided/README.md). S3: the edit is in `phase_2_ai_aided/src/common.py`, and the spiral-arms results come from `src/h2_spiral_arms.py` and `src/h2b_without_arms.py`.
