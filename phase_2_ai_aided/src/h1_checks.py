"""H1 checks: are the attribution maps trustworthy, and does the core result depend on the baseline?

1. Integrated Gradients from several starting images (baselines)
   The sky baseline gives more credit to bright pixels (the core). We add two more baselines and
   average the three maps (an "expected gradients"-style estimate):
     - blurred: the galaxy itself, heavily blurred (keeps brightness, removes structure)
     - noisy sky: the sky colour plus sky-level pixel noise
   Same 305 galaxies and 48 steps as the sky run in h1_irregular_attention.py.

2. Deletion curves
   For each of the 305 galaxies, 8 x 8 px patches are replaced by the sky colour, most important
   first according to a map, and the probability of the predicted class is recorded.
   A map that finds what the model really uses makes the probability fall fast.
   Orders compared: Grad-CAM, IG (sky), IG (three baselines), random.
   Area under the curve (AUC): lower = the map is more faithful to the model.

Outputs
  results/h1_ig_baselines.csv     region density per galaxy and baseline (+ completeness error)
  results/h1_deletion.csv         probability after deleting each share of patches, per galaxy and order
  cache/h1_multi_ig.npz           the new IG maps (28 x 28 patch sums of positive attribution)
Usage:  python src/h1_checks.py        (QUICK=1 for a smoke test on a few galaxies)
"""
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from common import (CACHE, RESULTS, integrated_gradients, load_model, normalise, region_density, sky_baseline,
                    sky_colour, to_tensor, validation_images, validation_table)

FRACTIONS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
PATCH = 8                                         # 224 / 8 = 28 x 28 patches


def blurred_baseline(image, sigma=12):
    out = np.stack([gaussian_filter(np.asarray(image[..., c], np.float32), sigma) for c in range(3)], -1)
    return out.round().clip(0, 255).astype(np.uint8)


def noisy_sky_baseline(image, rng):
    img = np.asarray(image, np.float32)
    border = np.concatenate([img[:10].reshape(-1, 3), img[-10:].reshape(-1, 3),
                             img[:, :10].reshape(-1, 3), img[:, -10:].reshape(-1, 3)])
    noise = rng.normal(0, border.std(0), img.shape)
    return (sky_colour(image) + noise).round().clip(0, 255).astype(np.uint8)


def patch_sum(amap224):
    t = torch.from_numpy(np.clip(np.asarray(amap224, np.float32), 0, None))[None, None]
    return (F.avg_pool2d(t, PATCH)[0, 0] * PATCH * PATCH).numpy()


def deletion(model, image, cls, orders):
    """Probability of `cls` after deleting the top patches of each order. Returns {name: [p per fraction]}."""
    x = to_tensor(np.asarray(image)[None])[0]
    sky = torch.from_numpy(sky_colour(image).astype(np.float32) / 255).view(3, 1, 1)
    batch, keys = [], []
    for name, order in orders.items():
        for f in FRACTIONS:
            k = int(round(f * order.size))
            mask = np.zeros(order.size, bool)
            mask[order[:k]] = True
            m = torch.from_numpy(mask.reshape(28, 28)).repeat_interleave(PATCH, 0).repeat_interleave(PATCH, 1)
            batch.append(torch.where(m, sky, x))
            keys.append((name, f))
    with torch.no_grad():
        p = torch.softmax(model(normalise(torch.stack(batch))), 1)[:, cls].numpy()
    out = {}
    for (name, f), v in zip(keys, p):
        out.setdefault(name, []).append(v)
    return out


def main():
    quick = os.environ.get("QUICK")
    table = validation_table()
    images = validation_images(table)
    model = load_model()
    ig_old = pd.read_csv(RESULTS / "h1_ig_regions.csv")
    maps = np.load(CACHE / "h1_maps.npz")
    ig_sky = dict(zip(maps["ig_idx"], maps["ig"]))
    cam = dict(zip(maps["cam_idx"], maps["cam_pred"]))
    chosen = ig_old[["idx", "group"]].merge(table[["idx", "pos", "pred", "r50"]], on="idx")
    if quick:
        chosen = chosen.groupby("group").head(1)

    prefix = "quick_" if quick else ""
    partial = CACHE / f"{prefix}h1_checks_partial.pkl"      # progress, so an interrupted run can resume
    rows_ig, rows_del, multi = [], [], {}
    if partial.exists():
        rows_ig, rows_del, multi = pickle.loads(partial.read_bytes())
        print(f"resuming: {len(multi)} galaxies already done", flush=True)
    t0 = time.time()
    for k, row in enumerate(chosen.itertuples()):
        if row.idx in multi:
            continue
        rng = np.random.default_rng(42 + int(row.idx))   # per galaxy, so a resumed run gives the same result
        image = np.asarray(images[row.pos])
        cls = int(row.pred)
        sky_map = ig_sky[row.idx].astype(np.float32)
        new = {}
        for name, base in [("blurred", blurred_baseline(image)), ("noisy sky", noisy_sky_baseline(image, rng))]:
            attribution, error, delta = integrated_gradients(model, image, cls, base, steps=48)
            new[name] = attribution.sum(0)
            rows_ig.append({"idx": row.idx, "group": row.group, "baseline": name, "ig_error": error,
                            "ig_delta": delta, **region_density(new[name], row.r50)})
        # average of the three maps, each scaled to the same total positive attribution
        scaled = [m / max(np.clip(m, 0, None).sum(), 1e-9) for m in [sky_map, new["blurred"], new["noisy sky"]]]
        mean_map = np.mean(scaled, 0)
        rows_ig.append({"idx": row.idx, "group": row.group, "baseline": "three baselines", "ig_error": np.nan,
                        "ig_delta": np.nan, **region_density(mean_map, row.r50)})
        multi[row.idx] = patch_sum(mean_map)

        cam28 = cam[row.idx].astype(np.float32)
        orders = {"Grad-CAM": np.argsort(-cam28.ravel(), kind="stable"),
                  "IG (sky)": np.argsort(-patch_sum(sky_map).ravel(), kind="stable"),
                  "IG (three baselines)": np.argsort(-multi[row.idx].ravel(), kind="stable"),
                  "random": rng.permutation(28 * 28)}
        for name, probs in deletion(model, image, cls, orders).items():
            rows_del.append({"idx": row.idx, "group": row.group, "order": name,
                             **{f"p_{f:g}": p for f, p in zip(FRACTIONS, probs)}})
        partial.write_bytes(pickle.dumps((rows_ig, rows_del, multi)))   # small, saved after every galaxy
        if k % 10 == 0:
            print(f"{k + 1}/{len(chosen)}  {time.time() - t0:.0f} s", flush=True)

    pd.DataFrame(rows_ig).to_csv(RESULTS / f"{prefix}h1_ig_baselines.csv", index=False)
    pd.DataFrame(rows_del).to_csv(RESULTS / f"{prefix}h1_deletion.csv", index=False)
    np.savez_compressed(CACHE / f"{prefix}h1_multi_ig.npz", idx=np.array(list(multi)),
                        maps=np.stack(list(multi.values())).astype(np.float16))
    partial.unlink(missing_ok=True)
    print("done")


if __name__ == "__main__":
    main()
