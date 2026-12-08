"""H1: On irregular galaxies, does the model look at the core and colour, or at the tidal tails?

Internal information
  - Grad-CAM at stage 3 (14x14 grid) for the predicted class and for Irregular, all 3,547 images
  - Integrated Gradients (pixel level, sky-coloured baseline, 48 steps) for the predicted class:
    all 205 Irregular galaxies + 50 correct Spirals + 50 correct Ellipticals
  - Integrated Gradients from the GREY version of each image to the colour version (32 steps):
    attributes the effect of colour itself, and where in the galaxy it acts (205 Irregular galaxies)

Two attribution methods are used on purpose, so their agreement can be checked.

Outputs
  results/h1_gradcam_regions.csv   attention density per region, all validation images
  results/h1_ig_regions.csv        same for Integrated Gradients (+ completeness error)
  results/h1_colour.csv            colour effect on the predicted-class logit and where it acts
  cache/h1_maps.npz                downsampled maps for the figures / page
Usage:  python src/h1_irregular_attention.py   (about 1.5 h on a 4-core CPU, mostly IG)
"""
import os
import time

import numpy as np
import pandas as pd
import torch.nn.functional as F
import torch

from common import (CACHE, IRREGULAR, RESULTS, SHORT, grad_cam, grey, integrated_gradients, load_model,
                    region_density, region_share, sample, sky_baseline, validation_images, validation_table)


def groups_of(table):
    g = np.where(table["correct"], "correct", "wrong")
    group = np.full(len(table), "", dtype=object)
    irr = table["true"] == "Irregular"
    group[irr & table["correct"]] = "Irregular, correct"
    group[irr & ~table["correct"] & (table["predicted"] == "Spiral")] = "Irregular → Spiral"
    group[irr & ~table["correct"] & (table["predicted"] == "Elliptical")] = "Irregular → Elliptical"
    group[irr & ~table["correct"] & ~table["predicted"].isin(["Spiral", "Elliptical"])] = "Irregular → other"
    for c in ["Spiral", "Elliptical", "Edge-on", "Merger"]:
        group[(table["true"] == c) & table["correct"]] = c + ", correct"
    group[(table["true"] != "Irregular") & ~table["correct"]] = "other mistakes"
    return group, g


def down(maps, size=28):
    t = torch.from_numpy(np.ascontiguousarray(maps))[:, None].float()
    return F.adaptive_avg_pool2d(t, size)[:, 0].numpy().astype(np.float16)


def main():
    table = validation_table()
    images = validation_images(table)
    model = load_model()
    table["group"], _ = groups_of(table)
    quick = os.environ.get("QUICK")                    # smoke test: QUICK=1 runs every step on a few images
    if quick:
        table = pd.concat([table[table["true"] == "Irregular"].head(4), table[table["true"] != "Irregular"].head(300)])
        table = table.reset_index(drop=True)

    # ---------- Grad-CAM, all validation images, predicted class and Irregular
    t0 = time.time()
    rows, cam_pred28, cam_irr28, cam_pred14 = [], [], [], []
    for start in range(0, len(table), 256):
        part = table.iloc[start:start + 256]
        block = images[part["pos"].values]
        maps = {"predicted": grad_cam(model, block, part["pred"].values),
                "Irregular": grad_cam(model, block, np.full(len(part), IRREGULAR))}
        for j, (_, row) in enumerate(part.iterrows()):
            for target, m in maps.items():
                rows.append({"idx": row["idx"], "group": row["group"], "target": target,
                             **region_density(m[j], row["r50"]),
                             **{"share_" + k: v for k, v in region_share(m[j], row["r50"]).items()}})
        cam_pred28.append(down(maps["predicted"])); cam_irr28.append(down(maps["Irregular"]))
        cam_pred14.append(down(maps["predicted"], 14))
        print(f"Grad-CAM {start + len(part)}/{len(table)}  {time.time() - t0:.0f} s", flush=True)
    cam_pred28, cam_irr28, cam_pred14 = map(np.concatenate, (cam_pred28, cam_irr28, cam_pred14))
    out = (lambda name: RESULTS / ("quick_" + name if quick else name))
    pd.DataFrame(rows).to_csv(out("h1_gradcam_regions.csv"), index=False)

    # ---------- Integrated Gradients (sky baseline): irregulars + references
    n_ref = 2 if quick else 50
    chosen = pd.concat([table[table["true"] == "Irregular"],
                        sample(table, (table["true"] == "Spiral") & table["correct"], n_ref),
                        sample(table, (table["true"] == "Elliptical") & table["correct"], n_ref)])
    ig_maps, rows = {}, []
    t0 = time.time()
    for k, (i, row) in enumerate(chosen.iterrows()):
        image = np.asarray(images[row["pos"]])
        attribution, error, delta = integrated_gradients(model, image, int(row["pred"]), sky_baseline(image), steps=48)
        amap = attribution.sum(0)
        ig_maps[row["idx"]] = amap
        rows.append({"idx": row["idx"], "group": row["group"], "ig_error": error, "ig_delta": delta,
                     **region_density(amap, row["r50"]),
                     **{"share_" + k2: v for k2, v in region_share(amap, row["r50"]).items()}})
        if k % 25 == 0:
            print(f"IG {k}/{len(chosen)}  {time.time() - t0:.0f} s", flush=True)
    ig = pd.DataFrame(rows)
    # agreement between the two methods on the same 14x14 grid
    agree = []
    for idx in ig["idx"]:
        i = int(table.index[table["idx"] == idx][0])
        a = F.adaptive_avg_pool2d(torch.from_numpy(np.clip(ig_maps[idx], 0, None))[None, None], 14).flatten().numpy()
        b = cam_pred14[i].astype(np.float32).flatten()
        agree.append(pd.Series(a).corr(pd.Series(b), method="spearman"))
    ig["gradcam_agreement"] = agree
    ig.to_csv(out("h1_ig_regions.csv"), index=False)

    # ---------- colour: IG from the grey image to the colour image (irregulars)
    rows, colour_maps = [], {}
    t0 = time.time()
    irregulars = table[table["true"] == "Irregular"]
    for k, (i, row) in enumerate(irregulars.iterrows()):
        image = np.asarray(images[row["pos"]])
        attribution, error, delta = integrated_gradients(model, image, int(row["pred"]), grey(image), steps=32)
        amap = attribution.sum(0)
        colour_maps[row["idx"]] = amap
        absolute = np.abs(amap)
        rows.append({"idx": row["idx"], "group": row["group"], "colour_effect": delta, "ig_error": error,
                     **{"colour_share_" + k2: v for k2, v in region_share(absolute, row["r50"]).items()}})
        if k % 25 == 0:
            print(f"colour IG {k}/{len(irregulars)}  {time.time() - t0:.0f} s", flush=True)
    colour = pd.DataFrame(rows)
    # colour effect for every validation image (forward passes only): logit(colour) - logit(grey)
    from common import logits_of
    grey_logits = logits_of(model, np.stack([grey(images[p]) for p in table["pos"]]))
    colour_logits = table[["logit_" + c for c in ["Spiral", "Elliptical", "Edge-on Disk", "Irregular", "Merger"]]].values
    all_colour = pd.DataFrame({"idx": table["idx"], "group": table["group"],
                               "colour_effect_predicted": colour_logits[np.arange(len(table)), table["pred"]]
                               - grey_logits[np.arange(len(table)), table["pred"]],
                               "grey_pred": np.array(SHORT)[grey_logits.argmax(1)]})
    colour.to_csv(out("h1_colour.csv"), index=False)
    all_colour.to_csv(out("h1_colour_all.csv"), index=False)

    ig_idx = np.array(list(ig_maps))
    colour_idx = np.array(list(colour_maps))
    np.savez_compressed(CACHE / ("quick_h1_maps.npz" if quick else "h1_maps.npz"),
                        cam_pred=cam_pred28, cam_irr=cam_irr28, cam_idx=table["idx"].values,
                        ig=np.stack([ig_maps[i] for i in ig_idx]).astype(np.float16), ig_idx=ig_idx,
                        colour=np.stack([colour_maps[i] for i in colour_idx]).astype(np.float16), colour_idx=colour_idx)
    print("done")


if __name__ == "__main__":
    main()
