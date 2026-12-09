# Two Dimensional Thinkers: Vis4AI on AstroVision-Advanced

Group project for the course *AI and Visualization*. We use visualisation to understand how an image classifier behaves: what it gets right, where it fails, and why.

## Model

[zev-walker/astrovision-advanced](https://huggingface.co/zev-walker/astrovision-advanced) is a Zoobot (ConvNeXt-Nano) galaxy morphology classifier, a convolutional neural network (CNN), fine-tuned on [Galaxy10 DECals](https://zenodo.org/records/10845026). It sorts galaxy images into five classes: Spiral, Elliptical, Edge-on Disk, Irregular and Merger. The author reports 92.9% validation accuracy.

## Dataset

[Galaxy10 DECals](https://zenodo.org/records/10845026) (`Galaxy10_DECals.h5`, 2.7 GB) contains 17,736 colour images of galaxies from the DESI Legacy Imaging Surveys (DECaLS), each 256 × 256 pixels. Each image has one of 10 labels, based on votes of Galaxy Zoo volunteers. The model merges these into its five classes:

| Model class | Galaxy10 labels | Images | Validation images |
|---|---|---|---|
| Spiral | Barred Spiral, Unbarred Tight Spiral, Unbarred Loose Spiral | 6,500 | 1,300 |
| Elliptical | Round Smooth, In-between Round Smooth, Cigar Shaped Smooth | 5,006 | 984 |
| Edge-on Disk | Edge-on without Bulge, Edge-on with Bulge | 3,296 | 648 |
| Irregular | Disturbed | 1,081 | 205 |
| Merger | Merging | 1,853 | 410 |

The model was trained on a random 80/20 split. We rebuilt the same split (seed 42) and evaluate on the 3,547 validation images the model never saw during training. Some analyses also use the volunteer votes from the public Galaxy Zoo DECaLS catalogues ([Walmsley et al. 2022](https://zenodo.org/records/4573248)) to check how strongly the volunteers supported a label, only about 46% of the Galaxy10 galaxies are in these catalogues.

## Team

| Name | Student ID |
|---|---|
| Zsófia Demjén-Nagy | k12413807 |
| Livia Koch | k09956227 |
| Daniel Morgunov | k12141900 |
| Bence Kovács | K12245534 | (dropped out)

| Phase | AI-aided | Human-only |
|---|---|---|
| Phase I | Zsófia Demjén-Nagy and Livia Koch | Daniel Morgunov |
| Phase II | Daniel Morgunov | Livia Koch and Zsófia Demjén-Nagy |

Bence Kovács dropped out of the course. In Phase II, Daniel Morgunov did the AI-aided part, and Zsófia Demjén-Nagy worked in the human-only pair with Livia Koch. As Daniel Morgunov had to work alone, both in the human-only part of Phase I and in the AI-aided part of Phase II, we wanted to even out the workload. So Zsófia Demjén-Nagy and Livia Koch did the summary files, the presentation slides and the videos. Daniel Morgunov still did the AI-aided analysis on his own, so the two pairs' analyses were done by different people. With this, all three of us contributed about equally, and the workload is split evenly. Choosing the model and dataset, the Phase II questions, comparing the two pairs' results and the AI reflections were done together. Details are in [`team-info.json`](team-info.json) and [`workload.json`](workload.json).

## Where to start

**Phase I (black-box)**
- **Report (AI-aided pair):** [`phase_1_ai_aided/report_phase1.md`](phase_1_ai_aided/report_phase1.md). It covers both AI-aided parts (ChatGPT and Claude Code) and compares them.
- **Key takeaways page:** open [`phase_1_ai_aided/claude/vis/findings.html`](phase_1_ai_aided/claude/vis/findings.html) in a browser.
- **Interactive explorer:** open [`phase_1_ai_aided/claude/vis/explorer.html`](phase_1_ai_aided/claude/vis/explorer.html) in a browser (confusion matrix, map of the model's answers, calibration, image gallery).
- **Human-only pair:** [`phase_1_human_only/README.md`](phase_1_human_only/README.md), with all code and figures in [`phase_1_human_only/Phase1_Human_Only.ipynb`](phase_1_human_only/Phase1_Human_Only.ipynb).
- **AI reflection (midpoint):** [`ai_reflection_midpoint.md`](ai_reflection_midpoint.md).

**Phase II (white-box)**
- **AI-aided pair:** [`phase_2_ai_aided/report_phase2.md`](phase_2_ai_aided/report_phase2.md), with code, results and figures described in [its README](phase_2_ai_aided/README.md).
- **Human-only pair:** [`phase_2_human_only/README.md`](phase_2_human_only/README.md), with one folder per hypothesis.
- **AI reflection (whole project):** [`ai_reflection_final.md`](ai_reflection_final.md).
- **Supplementary material:** [`suppl.md`](suppl.md), with robustness checks of the attribution maps that did not fit into the presentation.

The HTML pages are self-contained: they need no server and no downloads.

## Repository structure

| Path | Contents |
|---|---|
| [`phase_1_ai_aided/`](phase_1_ai_aided/) | AI-aided pair's Phase I work and report (see [its README](phase_1_ai_aided/README.md)) |
| [`phase_1_ai_aided/chatgpt/`](phase_1_ai_aided/chatgpt/) | ChatGPT part: 25 independent galaxy images and image-editing tests on one image (figures only) |
| [`phase_1_ai_aided/claude/`](phase_1_ai_aided/claude/) | Claude Code part: full Galaxy10 validation set, with code (`src/`), results (`results/`), interactive pages (`vis/`) and one chart per takeaway (`figures/`) |
| [`phase_1_human_only/`](phase_1_human_only/) | Human-only pair's Phase I work: notebook, figures (`figures/`) and results (`results/`) |
| [`phase_2_ai_aided/`](phase_2_ai_aided/) | AI-aided pair's Phase II work: code (`src/`), results (`results/`), figures (`figures/`) and report |
| [`phase_2_human_only/`](phase_2_human_only/) | Human-only pair's Phase II work: one folder per hypothesis (H1, H2, H3), each with its notebook and figures |
| [`ai-interactions/`](ai-interactions/) | AI-use logs for [Phase I](ai-interactions/phase_1_ai-use-log.md) and [Phase II](ai-interactions/phase_2_ai-use-log.md): prompts, AI answers and what we checked or changed |
| [`ai_reflection_midpoint.md`](ai_reflection_midpoint.md) | Midpoint reflection on working with AI, including a comparison with the human-only pair |
| [`suppl.md`](suppl.md) | Supplementary visualisations and findings |
| [`ai_reflection_final.md`](ai_reflection_final.md) | Final reflection on working with AI over both phases, including a comparison with the Phase II human-only pair |
| `data/` | Shared dataset (gitignored, see below) |
| `models/` | Shared model checkpoint, stored with Git LFS (see below) |

## Reproducing the results

The dataset (2.7 GB) and the checkpoint (172 MB) are shared by the whole group, so they live at the repository root. The dataset is not committed. The checkpoint is committed with [Git LFS](https://git-lfs.com/), so run `git lfs install` once before cloning (or `git lfs pull` after cloning) to get the real file instead of a small placeholder.

```bash
pip install torch torchvision timm h5py pandas scikit-learn pillow huggingface_hub
mkdir -p data
curl -L -o data/Galaxy10_DECals.h5 https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5
```

If `models/zoobot_finetuned.ckpt` is missing, the AI-aided code downloads it from Hugging Face on the first run. For the AI-aided code the `zoobot` package is **not** needed: `phase_1_ai_aided/claude/src/model.py` rebuilds the network with plain `timm` and loads the checkpoint with `weights_only=True`.

The full pipeline (inference, measurements, image-editing tests, data for the pages) is described step by step in [`phase_1_ai_aided/README.md`](phase_1_ai_aided/README.md#pipeline).

The Phase II AI-aided code also uses only `timm`. How to run it is in [`phase_2_ai_aided/README.md`](phase_2_ai_aided/README.md#running-it).

The Phase I human-only notebook loads the model with `zoobot` (`pip install zoobot[pytorch]`) and expects the same `data/` and `models/` folders. See [`phase_1_human_only/README.md`](phase_1_human_only/README.md#running-the-notebook). The Phase II human-only notebooks are described in [`phase_2_human_only/README.md`](phase_2_human_only/README.md#running-the-notebooks).
