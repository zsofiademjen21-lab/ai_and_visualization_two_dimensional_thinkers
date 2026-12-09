# Phase II: Why does the model behave this way? (AI-aided pair)

**AI-aided pair:** Daniel Morgunov (k12141900)

**Model.** [zev-walker/astrovision-advanced](https://huggingface.co/zev-walker/astrovision-advanced), a Zoobot ConvNeXt-Nano fine-tuned on Galaxy10 DECals, with five classes: Spiral, Elliptical, Edge-on Disk, Irregular, Merger. I use the same validation split as in Phase I (3,547 images, seed 42). My code reproduces the Phase I logits to within 0.00001.

**AI tool.** Claude Code (Claude Opus 5.5) wrote and ran all code. Prompts, decisions and corrections are in [`../ai-interactions/phase_2_ai-use-log.md`](../ai-interactions/phase_2_ai-use-log.md).

# 1. Questions and why I asked them

I wanted to ask 3 questions. Each comes from a Phase I observation that black-box tests could not explain:

| | Question | Phase I observation behind it |
|---|---|---|
| Hypothesis 1 | On irregular galaxies, does the model look at the core and colour, or at the tidal tails? | Only 56% of irregulars are recognised. Red irregulars are often called Elliptical, but recolouring did not change the answer. |
| Hypothesis 2 | Does the model need the arms to say Spiral? | Shrunk or blurred spirals become Elliptical: loss of detail matters. Which detail? |
| Hypothesis 3 | Are irregulars their own group inside the model? | Missed irregulars look like spirals or ellipticals, and the labels are debatable. |

# 2. Internal information and visualisation techniques

| | Internal information | How I extracted it | Visualisation |
|---|---|---|---|
| Hypothesis 1 | gradients w.r.t. stage-3 activations, gradients w.r.t. input pixels | **Grad-CAM** at stage 3 (14 × 14 grid) for the predicted class and for Irregular, on all 3,547 images. **Integrated Gradients** (48 steps, sky-coloured baseline) on 305 galaxies. IG from the **grey** version of each image, which attributes the effect of colour itself. IG from **blurred and noisy-sky baselines** and a **deletion test** to check the maps | ring profiles per group, attribution overlays, colour-effect strip plot |
| Hypothesis 2 | logits, final 640-d features, Grad-CAM at stage 2 | a **counterfactual edit** that removes only the arms, in 5 steps, and the features at every step | fade curves, path of each galaxy through feature space (PCA), follow-up bars |
| Hypothesis 3 | pooled features after each of the 4 stages and the final 640-d features | **linear probes** per stage, **silhouette**, **t-SNE**, position on the axis between two class centres | probe curves per stage, t-SNE map with silhouette bars, position vs volunteer votes |

**Regions (Hypothesis 1).** Galaxies differ in size, so regions are measured in units of each galaxy's half-light radius r50 (Phase I measurement, median 21.5 px in the 256 px images): core < 0.75 r50, body 0.75–2 r50, outskirts 2–4 r50 (where tails and disturbances are), surroundings beyond. Because the outer rings are much larger than the core, I report **attention density**: the share of positive attribution in a ring divided by the ring's share of the image (1 = attention in proportion to area).

# 3. Findings

## Hypothesis 1: Where does the model look on irregular galaxies?

I compare the 85 irregulars the model calls Spiral (49) or Elliptical (36) with the 114 it recognises, and with correctly classified spirals and ellipticals. The other 6 missed irregulars (called Edge-on or Merger) are too few to show as a group.

**Rule for reading the maps.** The two methods have different weaknesses (see below), so I only state *where* in a galaxy the evidence lies when both methods agree. Claims supported by one method only are marked as such.

![Where the model looks](figures/h1_where_the_model_looks.png)

- **The far outskirts, where tidal tails are, get less than their fair share of the evidence for the answer, in every group, and both methods agree on this.** Integrated Gradients gives the outskirts (2–4 r50) a density of only 0.10–0.41, and Grad-CAM 0.08–0.82. Recognised irregulars get the most outskirts evidence of the correctly classified groups with Grad-CAM (0.82, against 0.08 for spirals and 0.47 for ellipticals), but even for them it stays below fair share. This Grad-CAM value is the least reliable one: for recognised irregulars Grad-CAM is barely more faithful than a random map (see *Checking the maps* below), and Integrated Gradients gives them only 0.25. The evidence for *Irregular* in missed irregulars reaches the outskirts at about fair share (Grad-CAM 0.65–1.6), but is strongest closer in (see below).
- **A missed irregular looks inside like the class it is called.** Irregulars called Spiral have the profile of real spirals with both methods (core density 33 vs 28 with Integrated Gradients, 16 vs 22 with Grad-CAM). *Integrated Gradients only:* irregulars called Elliptical have the profile of real ellipticals (68 vs 75). Grad-CAM cannot check this, because it fails on exactly this group (see below). *Grad-CAM only:* the evidence for the wrong Spiral answer is more concentrated in the core than the evidence of recognised irregulars (density 16 vs 4.3, p = 0.02). Integrated Gradients does not confirm this difference (33 vs 32, p = 0.4), and recognised irregulars are a group where Grad-CAM often fails (see below), so I treat it as a hint only.
- ***Grad-CAM only:* within the same wrong galaxy, the core argues for the wrong answer and the body for Irregular.** I ran Integrated Gradients only for the predicted class, so it cannot check this. For irregulars called Spiral, 22% of the Spiral evidence lies in the core but only 3% of the Irregular evidence (p = 0.003). The Irregular evidence sits in the body (0.75–2 r50, density 5.4, against 1.2 for real spirals, p = 0.005).

![Examples](figures/h1_examples.png)

**The two attribution methods disagree, and Grad-CAM fails here.** Integrated Gradients always stays on the galaxy. Grad-CAM often lights up a frame of empty sky, most of all for irregulars called Elliptical (median 75% of the attention lies beyond 4 r50). It also happens in part of the correct ellipticals and recognised irregulars (on average 36% and 17% of the attention beyond 4 r50, median 0%). The median rank correlation between the two maps is only 0.39–0.56. I do not trust the Grad-CAM positions in these cases. At stages 3 and 4, every cell sees most of the image, so a cell's position is not a pixel position. In addition, the model's head normalises the pooled features (LayerNorm), which breaks the linear assumption behind Grad-CAM. Integrated Gradients has its own bias: it scales with the difference to the empty-sky baseline, so bright pixels (the core) get more credit in every group. Its region values are therefore inflated towards the core, and I use them for regions only where Grad-CAM agrees (as for the outskirts above).

**Checking the maps.** I ran two extra checks on the 305 galaxies with Integrated Gradients.
- *Other baselines.* I repeated Integrated Gradients from a blurred copy of the image (Gaussian, σ = 12 px) and from sky with noise, and averaged the three normalised maps. The core stays by far the strongest region with every baseline (median core density 28–75), and the outskirts stay below fair share in every group except correct ellipticals with the blurred baseline (1.11). The blurred baseline gives the outskirts about 3 times more credit than the sky baseline (2.7–4.3×, recognised irregulars 0.69 vs 0.25), so the exact values depend on the baseline, but the conclusion does not. Completeness error: 0.2% (blurred), 10% (noisy sky), 9% (sky).
- *Deletion test.* I replaced the 8 × 8 px patches a map ranks highest with sky colour and recorded the probability of the predicted class. A faithful map makes it fall fast. Deleting the top 1% of patches drops the probability from 0.89 to 0.36 with Integrated Gradients, to 0.63 with Grad-CAM and to 0.88 with random patches. Over the first 10% of patches, Integrated Gradients beats a random order on 92% of galaxies, Grad-CAM on only 73%. For recognised irregulars Grad-CAM is barely better than random (mean probability 0.79 vs 0.89). Averaging three baselines does not make the map more faithful than the sky baseline alone. Beyond about 20% deleted, random deletion also destroys the prediction (the patchy image no longer looks like a galaxy image), so I compare only the first 10%.

![Colour](figures/h1_colour.png)

**Colour.** Integrated Gradients from the grey version of each image to the colour version measures how much colour itself pushes the answer.
- For irregulars wrongly called **Spiral**, colour adds +0.63 to the Spiral logit (p = 1e-7), more than for real spirals (+0.39, p = 0.01). In grey, 24% of them are called Irregular.
- For irregulars wrongly called **Elliptical**, colour does not push towards Elliptical (−0.17, not significant), and 81% stay Elliptical in grey. Red colour is not the reason for the Elliptical answers, which confirms the Phase I recolouring test with internal information.
- Colour acts mostly in the body of the galaxy (36–47% of the colour attribution), not in the core. This comes from Integrated Gradients only (Grad-CAM cannot separate colour from the rest). From a grey baseline it gives more credit to strongly coloured pixels, not simply to bright ones.

**Answer to Hypothesis 1.** Neither: the model does not rely mainly on the tidal tails (both methods agree, with every Integrated Gradients baseline), and the wrong answer is not mainly a colour effect. For irregulars called Spiral, colour supports the wrong answer. Grad-CAM alone suggests that the Spiral evidence sits in the core and the Irregular evidence in the body around it, but Integrated Gradients cannot confirm this. For irregulars called Elliptical, the model treats the galaxy like a real elliptical, and colour plays no role.

## Hypothesis 2: The arms matter, but for about half of the spirals the flat disc is enough

**The edit.** Each galaxy is blended towards a smooth copy of itself: the median brightness and colour along ellipses that follow its own shape. The copy keeps size, light profile, axis ratio, orientation and colour, and removes only what is not symmetric: arms, bars, clumps. I checked the edited images by eye, including the flattest galaxies and galaxies with close neighbours (section 5).

![Arm removal](figures/h2_arm_removal.png)

- With the arms fully removed, only **51%** of 300 correctly classified spirals are still called Spiral. Almost all of the rest become Elliptical (138 of 148, with 6 Edge-on, 3 Irregular, 1 Merger). Loose spirals lose the answer most often (43% kept), then tight spirals (51%) and barred spirals (58%).
- **Control:** 150 ellipticals with the same edit stay Elliptical (97%). The edit itself does not push galaxies towards Elliptical.

![What else says Spiral](figures/h2_what_else_says_spiral.png)

**What keeps the other half "Spiral"?** I changed one more thing at a time:
- Turning the original grey changes almost nothing (97% Spiral). Colour alone is not used much while the arms are there.
- Without arms, grey lowers the share from 51% to 34%: colour helps a little once the arms are gone.
- Without arms and made round (same area and light profile, colour kept), only **12%** are still called Spiral. The **flat disc shape** is the main cue left.

![Feature paths](figures/h2_feature_paths.png)

**Inside the model.** On the axis from the Spiral centre (0) to the Elliptical centre (1) of the final features, every one of the 300 spirals moves towards Elliptical as the arms fade, by a median of 0.50. Those that flip end at 0.72, those that stay Spiral at 0.33 (`results/h2_feature_axis.csv`). So even when the answer does not change, the model's representation does.

**Attribution does not show this.** Grad-CAM at stage 2 (8 px cells) gives arm pixels and the gaps between arms at the same radius the same attention (density 0.98 vs 1.00). The edit proves that the arms matter, but the attribution map cannot see them. Attribution maps alone would have led to the wrong conclusion here.

**Answer to Hypothesis 2.** Yes, the model uses the arms: removing them flips about half of the spirals. For the other half, a flat disc is enough to say Spiral. This explains the Phase I finding that blurred or shrunk spirals become Elliptical: both edits remove the arms.

## Hypothesis 3: Irregulars have no group of their own inside the model

![Feature map](figures/h3_feature_map.png)

- **Silhouette** (how much closer a galaxy is to its own class than to the nearest other class, in the final features): Irregular −0.05, against 0.40 (Spiral) to 0.67 (Edge-on). On the t-SNE map, recognised irregulars form a small patch next to the spirals, and missed irregulars lie inside the Spiral and Elliptical groups.

![Probes](figures/h3_probes_per_stage.png)

- **Linear probes.** A balanced linear probe on the final features recognises only **64%** of irregulars, against 92–97% for the other classes. The model itself reaches 56%. So the information is **mostly missing from the features**, not only under-used by the last layer (which was trained without class weights). A better last layer could gain only about 8 points.
- Irregular becomes more recognisable at deeper stages (41% at stages 1–2, 60% at stage 3, 64% at stage 4), but it always stays far behind the other classes.

![Position vs votes](figures/h3_position_vs_votes.png)

- **Link to people.** For 86 irregulars with Galaxy Zoo votes, the position between the Spiral and Irregular centres follows the share of volunteers who saw a spiral (Spearman ρ = −0.48, p = 3e-6). The same holds for Elliptical and "smooth" (ρ = −0.59, p = 2e-9). There is no link to the share who saw a disturbance (ρ = +0.05, p = 0.6).

**Answer to Hypothesis 3.** No. Inside the model, an irregular sits where its spiral-like or smooth features put it. How disturbed it is plays no role in its position. The model's features describe the traits the other classes are built on (arms, smoothness, shape), and a disturbance is not one of them. Caveat: all labelled irregulars have high disturbance votes (50–100%), so this range is narrow.

# 4. Summary of answers

| | Question | Expected (from Phase I) | Result | Answer |
|---|---|---|---|---|
| Hypothesis 1 | core and colour, or tidal tails? | the model relies on the core and colour, not on the tails | **partly confirmed:** not the tails (confirmed), colour matters only for Spiral answers (contradicted for Elliptical answers), core only a hint | not mainly the tails (outskirts below their fair share in every group, both methods). For Spiral answers colour supports the wrong answer (the core's role is shown by Grad-CAM only), for Elliptical answers colour plays no role |
| Hypothesis 2 | does it need the arms to say Spiral? | yes, loss of detail (the arms) turns spirals into Elliptical | **partly confirmed:** the arms matter, but half of the spirals stay Spiral without them | partly: without arms 51% are still Spiral, then mainly the flat disc decides, colour helps a little |
| Hypothesis 3 | are irregulars their own group? | no, missed irregulars sit with spirals and ellipticals | **confirmed** | no: silhouette −0.05, probe recall 64% vs 92–97%. Position follows spiral/smooth votes, not disturbance votes |

# 5. Confidence and limitations

- **Edits can create images the model never saw.** Every edit has a control: ellipticals for the arm removal, the grey and round versions for the follow-up. I only interpret differences to the controls.
- **The arm-removal edit.** A first version made flat galaxies too round (the shape measurement was pulled towards round by sky noise and stars). This made the arm effect look larger (44% instead of 51% still Spiral). I found it by looking at the flattest galaxies, fixed it and re-ran everything. A second check found that a close neighbour or bright star could be measured as part of the galaxy, which turned about 1 in 10 edits into a long streak (for example, a round elliptical became a thin disc). The shape is now measured only from the light of the central galaxy, and everything was re-run again. This changed the main result only slightly (53% → 51%, see `figures/check_neighbour_fix.png`). Remaining artefacts: a faint ghost of a bright neighbour inside the galaxy's window, and outer arm ends left outside the window of the round copy (which can only make "round" look more like Spiral, so the 12% is an upper bound).
- **Attribution methods.** Grad-CAM is coarse (16 px cells at stage 3, 8 px at stage 2), so thin tails and arms are smaller than one cell. On this model it also often highlights empty sky (section 3, Hypothesis 1), so I state positions only where Integrated Gradients agrees, and mark Grad-CAM-only results. Integrated Gradients is fine but gives more credit to bright pixels, because it scales with the difference to the baseline. With a blurred baseline the outskirts get about 3 times more credit (2.7–4.3×), though still below fair share. In the deletion test Integrated Gradients was clearly more faithful than Grad-CAM. I therefore never base a position claim on one method alone.
- **Sample sizes.** 205 Irregular galaxies, of which 91 are missed. 86 irregulars have votes. Several tests are run without correcting for multiple comparisons. The main results have p-values far below any correction (for example 2e-9), but the smaller effects should be read as trends.
- **Probes measure linear information.** A non-linear probe might find more, but the model's own last layer is linear too.

# 6. Use of AI in this phase

Claude Code proposed the techniques and wrote all code. I checked the setup against Phase I, looked at the edited images, and questioned the results. The most important corrections came from looking at images and charts: the too-round arm-removal edit, the streaks caused by close neighbours, figure titles written before looking at the maps, and the disagreement between Grad-CAM and Integrated Gradients. Details are in the [Phase II AI-use log](../ai-interactions/phase_2_ai-use-log.md).
