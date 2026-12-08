"""H3: Are Irregular galaxies their own group inside the model?

Internal information: the feature maps after each of the 4 ConvNeXt stages (global-average pooled,
80/160/320/640 channels) and the 640-d head features that the final linear layer reads.

1. Linear probes per stage: a balanced logistic regression trained on the features (5-fold
   cross-validation on the 3,547 validation images). Recall per class tells whether the
   information to recognise a class is present at that depth. Comparing the probe with the
   model's own recall separates "the information is missing" from "the final layer under-uses it".
2. Group structure of the head features: silhouette per class (cosine distance) and a t-SNE map.
3. Link to people: for Irregular galaxies, the position on the axis from the Spiral centre to the
   Irregular centre, compared with the share of volunteers who voted Spiral or Irregular (Phase I votes).

Outputs
  results/h3_probes.csv     recall per class and stage (probe) + model recall
  results/h3_points.csv     t-SNE coordinates, silhouette and axis position per validation image
Usage:  python src/h3_feature_space.py   (about 10 min; features are cached in cache/val_features.npz)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import recall_score, silhouette_samples
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from common import RESULTS, SHORT, validation_features, validation_table


def main():
    table = validation_table()
    feats = validation_features()
    y = table["label5"].values
    folds = StratifiedKFold(5, shuffle=True, random_state=42)

    rows = []
    model_recall = recall_score(y, table["pred"].values, average=None)
    for i, c in enumerate(SHORT):
        rows.append({"layer": "model's own answer", "class": c, "recall": model_recall[i]})
    for layer in ["stage1", "stage2", "stage3", "stage4", "head"]:
        for weighting in ["balanced", None]:
            probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight=weighting))
            pred = cross_val_predict(probe, feats[layer], y, cv=folds)
            recall = recall_score(y, pred, average=None)
            for i, c in enumerate(SHORT):
                rows.append({"layer": layer, "weighting": weighting or "unweighted", "class": c, "recall": recall[i]})
            print(layer, weighting, np.round(recall, 2), flush=True)
    probes = pd.DataFrame(rows)
    probes.to_csv(RESULTS / "h3_probes.csv", index=False)

    head = feats["head"]
    unit = head / np.linalg.norm(head, axis=1, keepdims=True)
    silhouette = silhouette_samples(unit, y, metric="cosine")
    tsne = TSNE(2, perplexity=40, init="pca", random_state=42, metric="cosine").fit_transform(
        PCA(50, random_state=42).fit_transform(unit))

    # axis from the Spiral centre to the Irregular centre (correct answers only define the centres)
    centre = {c: unit[(y == i) & table["correct"].values].mean(0) for i, c in enumerate(SHORT)}
    axis = centre["Irregular"] - centre["Spiral"]
    position = (unit - centre["Spiral"]) @ axis / (axis @ axis)          # 0 = Spiral centre, 1 = Irregular centre
    axis_e = centre["Irregular"] - centre["Elliptical"]
    position_e = (unit - centre["Elliptical"]) @ axis_e / (axis_e @ axis_e)

    points = table[["idx", "true", "predicted", "subtype", "correct", "confidence",
                    "vote_Spiral", "vote_Elliptical", "vote_Irregular", "vote_Merger", "votes"]].copy()
    points["tsne_x"], points["tsne_y"] = tsne[:, 0], tsne[:, 1]
    points["silhouette"] = silhouette
    points["spiral_to_irregular"] = position
    points["elliptical_to_irregular"] = position_e
    points.to_csv(RESULTS / "h3_points.csv", index=False)
    print(points.groupby("true")["silhouette"].agg(["mean", "median"]).round(3))


if __name__ == "__main__":
    main()
