# AI-aided pair: Phase II (white-box)

In Phase II we open the model and use its internal information to answer the three questions we
left open at the end of Phase I (last slide of the midpoint presentation):

| | Question | Internal information | Techniques |
|---|---|---|---|
| H1 | On irregular galaxies, does the model look at the core and colour, or at the tidal tails? | gradients and activations | Grad-CAM, Integrated Gradients (two methods, compared), colour attribution from a grey baseline |
| H2 | Does the model need the arms to say Spiral? | features, logits, gradients | arm-removal edit with the path through feature space, Grad-CAM on arms vs gaps between arms |
| H3 | Are irregulars their own group inside the model? | features after every stage | linear probes per stage, silhouette, t-SNE map, axis position vs volunteer votes |

The written report is [`report_phase2.md`](report_phase2.md). The figures are in [`figures/`](figures/),
the result tables in [`results/`](results/).

## Running it

Install the packages and download the dataset as described in the [main README](../README.md#reproducing-the-results).
The code reuses the Phase I model loader and Phase I tables (`../phase_1_ai_aided/claude/`).
Run from this folder, in this order:

| Step | Command | Time on a 4-core CPU |
|---|---|---|
| H1 attribution (Grad-CAM on all 3,547 validation images, Integrated Gradients on 305) | `python src/h1_irregular_attention.py` | about 2 h |
| H2 arm removal (450 galaxies × 5 strengths) | `python src/h2_spiral_arms.py` | about 15 min |
| H2 follow-up (grey and round versions of the arm-free spirals) | `python src/h2b_without_arms.py` | about 5 min |
| H3 feature space (features of all stages, probes, t-SNE) | `python src/h3_feature_space.py` | about 10 min |
| Figures | `python src/make_figures.py` | 1 min |

The H1 and H2 scripts can be smoke-tested on a few images with `QUICK=1 python src/<script>.py`.
The first script also caches the validation images in `cache/` (about 700 MB, not committed).
