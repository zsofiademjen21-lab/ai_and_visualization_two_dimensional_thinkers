"""H2: Does the model need the arms to say Spiral?

Test (counterfactual edit, measured inside the model)
  Every galaxy is blended towards a smooth copy of itself (median along its own ellipses).
  The smooth copy keeps size, brightness profile, shape, orientation and colour, and removes
  only what is not symmetric: arms, bars, clumps. Strength 0 = original, 1 = no arms.
  Samples (validation, correct answers only): 300 Spirals (100 per subtype), 150 Ellipticals as control.
  For each strength: predicted class, logits and the 640-d features.

Where the model looks
  Grad-CAM for the Spiral class at stage 2 (28x28 grid, 8 px cells, finer than stage 3).
  Arm pixels = the brightest 25% of the positive residual (original - smooth copy) between
  0.75 and 3 r50; gap pixels = the most negative 25% at the same radii. Same distance from the
  centre, so the contrast between them is not a centre-vs-edge effect.

Outputs
  results/h2_fade.csv          one row per galaxy and strength
  results/h2_arm_attention.csv arm vs gap Grad-CAM density per spiral
  cache/h2_paths.npz           features along the fade (for the map figure)
Usage:  python src/h2_spiral_arms.py   (about 15 min)
"""
import os

import numpy as np
import pandas as pd

from common import (CACHE, RESULTS, SHORT, SPIRAL, grad_cam, load_model, predict, remove_arms, smooth_model,
                    validation_images, validation_table)

STRENGTHS = [0.0, 0.25, 0.5, 0.75, 1.0]
SPIRAL_TYPES = ["Barred Spiral", "Unbarred Tight Spiral", "Unbarred Loose Spiral"]


def main():
    quick = os.environ.get("QUICK")
    n_per_type, n_ell = (3, 3) if quick else (100, 150)
    table = validation_table()
    images = validation_images(table)
    model = load_model()

    chosen = [table[(table["subtype"] == s) & table["correct"]].sample(n_per_type, random_state=42) for s in SPIRAL_TYPES]
    chosen.append(table[(table["true"] == "Elliptical") & table["correct"]].sample(n_ell, random_state=42))
    chosen = pd.concat(chosen).reset_index(drop=True)

    rows, arm_rows, feats = [], [], []
    edited_all = []
    residuals = []
    for _, row in chosen.iterrows():
        image = np.asarray(images[row["pos"]])
        smooth, re, residual = smooth_model(image, row["r50"])
        edited_all.append([remove_arms(image, row["r50"], s, smooth, re) for s in STRENGTHS])
        residuals.append((residual, re))
    edited_all = np.array(edited_all)                                  # (G, S, 256, 256, 3)
    flat = edited_all.reshape(-1, 256, 256, 3)
    probs, features = predict(model, flat, features=True)
    probs = probs.reshape(len(chosen), len(STRENGTHS), 5)
    features = features.reshape(len(chosen), len(STRENGTHS), -1)
    for g, row in chosen.iterrows():
        for k, s in enumerate(STRENGTHS):
            p = probs[g, k]
            rows.append({"idx": row["idx"], "true": row["true"], "subtype": row["subtype"], "strength": s,
                         "predicted": SHORT[p.argmax()], **{"p_" + c: p[i] for i, c in enumerate(SHORT)}})
    fade = pd.DataFrame(rows)

    # Grad-CAM for Spiral on the original spirals: arms vs gaps at the same radii
    spirals = chosen[chosen["true"] == "Spiral"]
    cams = grad_cam(model, edited_all[spirals.index, 0], np.full(len(spirals), SPIRAL), stage=1)
    import torch
    import torch.nn.functional as F
    for j, (g, row) in enumerate(spirals.iterrows()):
        residual, re = residuals[g]
        cam256 = F.interpolate(torch.from_numpy(cams[j])[None, None], size=(256, 256), mode="bilinear",
                               align_corners=False)[0, 0].numpy()
        ring = (re > 0.75 * row["r50"]) & (re < 3 * row["r50"])
        hi, lo = np.quantile(residual[ring], [0.75, 0.25])
        arms, gaps = ring & (residual >= hi), ring & (residual <= lo)
        cam = np.clip(cam256, 0, None)
        density = lambda m: cam[m].mean() / cam[ring].mean() if cam[ring].mean() > 0 else np.nan
        arm_rows.append({"idx": row["idx"], "subtype": row["subtype"], "arm_density": density(arms),
                         "gap_density": density(gaps),
                         "ring_share": cam[ring].sum() / cam.sum() if cam.sum() > 0 else np.nan,
                         "arm_strength": residual[arms].mean() - residual[gaps].mean()})
    arm = pd.DataFrame(arm_rows)

    prefix = "quick_" if quick else ""
    fade.to_csv(RESULTS / f"{prefix}h2_fade.csv", index=False)
    arm.to_csv(RESULTS / f"{prefix}h2_arm_attention.csv", index=False)
    np.savez_compressed(CACHE / f"{prefix}h2_paths.npz", features=features.astype(np.float32), idx=chosen["idx"].values,
                        true=chosen["true"].values.astype(str), subtype=chosen["subtype"].values.astype(str),
                        strengths=np.array(STRENGTHS))
    # a few edited examples for the figures
    np.savez_compressed(CACHE / f"{prefix}h2_examples.npz", images=edited_all[:: max(1, len(chosen) // 12)][:12],
                        idx=chosen["idx"].values[:: max(1, len(chosen) // 12)][:12])

    summary = fade.groupby(["true", "subtype", "strength"])["predicted"].apply(lambda s: (s == "Spiral").mean()).unstack()
    print("share called Spiral by fade strength\n", summary.round(2))
    print(fade.groupby(["true", "strength"])["predicted"].value_counts(normalize=True).unstack().round(2))
    print(arm[["arm_density", "gap_density"]].median().round(2))


if __name__ == "__main__":
    main()
