# Phase II – Human-only pair: Why does AstroVision behave this way?

**Human-only pair:** Livia Koch (k09956227), Zsófia Demjén-Nagy (k12413807)

In Phase II we open the model and use its internal information (gradients, activations and
features) to explain what we found in Phase I. Each hypothesis has its own folder with a notebook,
its figures and its results.

| | Hypothesis | Folder | Methods |
|---|---|---|---|
| H1 | On the Irregular galaxies it gets wrong, the model looks at the bright core and the colour, not at the faint outer parts | [`H1_core_vs_outer_parts/`](H1_core_vs_outer_parts/) | occlusion maps, covering the core or the outskirts, grey images |
| H2 | The model needs visible spiral arms to classify a galaxy as Spiral | [`H2_spiral_arms_needed_for_spiral/`](H2_spiral_arms_needed_for_spiral/) | Grad-CAM, blurring selected regions, blurring hand-drawn arm regions |
| H3 | Wrong Irregular galaxies that look normal sit among spirals and ellipticals inside the model, the ones that look disturbed closer to other Irregular galaxies | [`H3_own_group_or_label_problem/`](H3_own_group_or_label_problem/) | nearest training neighbours in the model's features |

## H1: Where the model looks on Irregular galaxies

Notebook: [`phase_2_human_only_H1.ipynb`](H1_core_vs_outer_parts/phase_2_human_only_H1.ipynb).

We split the 91 wrongly predicted Irregular galaxies by how they look (24 look disturbed, 67 look
normal, labelled by eye in Phase I) and compare them with the 114 correct ones and with 50 correct
spirals and ellipticals.

**Result: partly true.** The model sees the disturbed outer parts, but the bright centre wins.
- The evidence for the wrong answer sits in the core, and the outer parts hold evidence for Irregular.
- Covering the core makes 83% of the disturbed-looking wrong galaxies Irregular, more than the
  reference groups (about 55%, Fisher p = 0.02).
- Covering the outskirts of the correct ones drops their Irregular probability from 0.95 to 0.30.
- Colour is not why red Irregular galaxies are called Elliptical (29% in colour, 26% in grey).

## H2: Does the model need spiral arms?

Notebook: [`SpiralArms.ipynb`](H2_spiral_arms_needed_for_spiral/SpiralArms.ipynb). The full write-up
is [`takeaways_spiral_arms.md`](H2_spiral_arms_needed_for_spiral/takeaways_spiral_arms.md).

Grad-CAM on 10 random spirals, blurring of selected regions (centre, outer ring, bar, bulge) on the
same galaxies and on three external images, and blurring of hand-drawn arm regions on one Galaxy10
and one external image.

**Result: no simple yes or no.** The model does not rely only on visible arms: many galaxies stay
Spiral after the arms or other regions are blurred, and Grad-CAM is strongest near the centre.
Blurring the hand-drawn arm regions, also the expanded ones, never lowered the Spiral confidence
(it stayed at 99.9% for the Galaxy10 example and above 98% for the external image), because the
blurred arms are still visible.
The samples are small (10 galaxies, 3 external images, 2 arm tests).

## H3: A group of their own, or a label problem?

Notebook: [`phase_2_human_only_H3.ipynb`](H3_own_group_or_label_problem/phase_2_human_only_H3.ipynb).

For every galaxy we look at the classes of its 10 most similar training images in the model's
640 final features.

**Result: partly true.**
- The disturbed-looking wrong galaxies have more Irregular neighbours than the normal-looking ones
  (mean 26% vs 12%, p = 0.01).
- The normal-looking ones sit among spirals and ellipticals. This fits a label problem but does not
  prove it.
- Irregular is the only class without a clear group of its own (58% same-class neighbours, against
  91–97% for the other classes).

## Folder contents

```
H1_core_vs_outer_parts/
    phase_2_human_only_H1.ipynb
    figures/   p2_fig1_outskirts.png
    results/   phase2_groups.csv, phase2_h1_attention.csv
H2_spiral_arms_needed_for_spiral/
    SpiralArms.ipynb, takeaways_spiral_arms.md
    figures/   h2_01 … h2_17 (exported from the notebook, in notebook order)
    data/      three external galaxy images (ESO and ESA/Hubble)
    gradcam_spirals.npz, gradcam_spirals2.npz   saved Grad-CAM maps
H3_own_group_or_label_problem/
    phase_2_human_only_H3.ipynb
    figures/   p2_fig2_neighbour_classes.png, p2_fig3_neighbour_examples.png, p2_fig4_same_class_neighbours.png
    results/   phase2_groups.csv
```

## Running the notebooks

Install the packages and download the dataset as described in the [main README](../README.md#reproducing-the-results).

**H1 and H3** load the model with plain `timm` and expect `data/Galaxy10_DECals.h5` and
`models/zoobot_finetuned.ckpt` at the repository root (two folders above each notebook), and the
Phase I results in `../../phase_1_human_only/results/`. Each notebook runs on its own: both repeat
the same setup (validation split, model, groups) before their own analysis. The first run caches
the validation images in `results/validation_images.npy` (about 700 MB). H1 also caches its
occlusion maps (`h1_maps.npz`) and H3 the features of all images (`features.npz`). These files are
not in git.

**H2** loads the model with `zoobot` and also needs `opencv-python`, `seaborn` and `ipympl`
(`pip install "zoobot[pytorch]" opencv-python seaborn ipympl`). It reads `data/Galaxy10_DECals.h5`
and `models/zoobot_finetuned.ckpt` from the repository root (`../../`), like H1 and H3. The arm regions are drawn by hand in an
interactive plot, so this part cannot be re-run without drawing them again.
