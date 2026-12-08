"""H2 follow-up: what keeps a spiral 'Spiral' once its arms are gone?

In h2_spiral_arms.py, 44% of spirals are still called Spiral with the arms fully removed. Those are
bluer and flatter than the ones that flip. This script tests the two candidates by editing again,
one thing at a time, on the arm-free versions of the same 300 spirals:
  no arms                 the arm-free galaxy (strength 1), as before
  no arms + grey          colour removed as well
  no arms + round         the smooth copy made round (axis ratio 1), colour kept
  original + grey         arms kept, colour removed (to see colour on its own)

Output: results/h2b_without_arms.csv
Usage:  python src/h2b_without_arms.py   (a few minutes)
"""
import numpy as np
import pandas as pd

from common import RESULTS, SHORT, galaxy_shape, grey, load_model, predict, remove_arms, smooth_model, validation_images, validation_table

EDITS = ["original", "original + grey", "no arms", "no arms + grey", "no arms + round"]


def round_copy(image, r50):
    """Arm-free copy made round, with the same area and the same light profile.

    An ellipse with semi-major axis a has the area of a circle with radius a*sqrt(q), so the
    profile at elliptical radius re is placed at circular radius re*sqrt(q).
    """
    smooth, re, _ = smooth_model(image, r50)
    q, _ = galaxy_shape(image, r50)
    r = np.hypot(*(np.mgrid[:256, :256] - 127.5))
    bins = np.floor(re).astype(int).ravel()
    profile = np.zeros((bins.max() + 1, 3), np.float32)
    counts = np.bincount(bins)
    for c in range(3):
        profile[:, c] = np.bincount(bins, smooth[..., c].ravel()) / np.maximum(counts, 1)
    rb = np.clip(np.floor(r / np.sqrt(q)).astype(int), 0, len(profile) - 1)
    round_smooth = profile[rb]
    # same blending window and noise as remove_arms, measured in the same (area-preserving) radius
    return remove_arms(image, r50, 1.0, smooth=round_smooth, re=r / np.sqrt(q))


def main():
    table = validation_table()
    images = validation_images(table)
    model = load_model()
    fade = pd.read_csv(RESULTS / "h2_fade.csv")
    spirals = fade[(fade["true"] == "Spiral") & (fade["strength"] == 1.0)][["idx", "subtype", "predicted"]]
    spirals = spirals.rename(columns={"predicted": "no_arms_answer"}).merge(table[["idx", "pos", "r50", "colour", "axis_ratio"]], on="idx")

    rows = []
    for start in range(0, len(spirals), 16):
        part = spirals.iloc[start:start + 16]
        batch = []
        for _, row in part.iterrows():
            image = np.asarray(images[row["pos"]])
            no_arms = remove_arms(image, row["r50"], 1.0)
            batch += [image, grey(image), no_arms, grey(no_arms), round_copy(image, row["r50"])]
        probs = predict(model, np.array(batch)).reshape(len(part), len(EDITS), 5)
        for j, (_, row) in enumerate(part.iterrows()):
            for e, edit in enumerate(EDITS):
                rows.append({"idx": row["idx"], "subtype": row["subtype"], "colour": row["colour"],
                             "axis_ratio": row["axis_ratio"], "edit": edit, "predicted": SHORT[probs[j, e].argmax()],
                             "p_Spiral": probs[j, e, 0], "p_Elliptical": probs[j, e, 1]})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "h2b_without_arms.csv", index=False)
    print(out.groupby("edit")["predicted"].value_counts(normalize=True).unstack().reindex(EDITS).round(2))


if __name__ == "__main__":
    main()
