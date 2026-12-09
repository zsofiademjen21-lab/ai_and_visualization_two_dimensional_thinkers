"""All Phase II figures (AI-aided pair). Each figure states its finding in the title.

Colours: the class colours of Phase I (Spiral blue, Elliptical orange,
Edge-on green, Irregular purple, Merger red). Where only Irregular matters, it is purple and
everything else grey. Class identity is never shown by colour alone: lines carry direct labels.

Usage:  python src/make_figures.py [h1|h2|h3|checks ...]   (default: all whose results exist)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from common import CACHE, CLASS_COLOURS, FIGURES, RESULTS, SHORT  # noqa: E402

COLOUR = dict(zip(SHORT, CLASS_COLOURS))
GREY, INK, MUTED = "#c4c4c4", "#191919", "#666666"
RING = dict(mec="white", mew=1.2)            # 2 px surface ring around markers
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "axes.labelsize": 9.5, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8.5, "legend.title_fontsize": 8.5,
    "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "figure.facecolor": "white", "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print("saved", name)


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")


# ====================================================================== H3
def h3():
    probes = pd.read_csv(RESULTS / "h3_probes.csv")
    layers = ["stage1", "stage2", "stage3", "stage4", "head"]
    names = ["stage 1", "stage 2", "stage 3", "stage 4", "final\nfeatures"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    p = probes[probes["weighting"] == "balanced"]
    for c in SHORT:
        y = [p[(p["layer"] == l) & (p["class"] == c)]["recall"].iloc[0] for l in layers]
        irregular = c == "Irregular"
        ax.plot(range(5), y, color=COLOUR[c] if irregular else GREY, lw=2.2 if irregular else 1.4,
                marker="o", ms=6.5 if irregular else 5, zorder=3 if irregular else 2, **RING)
        if c in ("Irregular", "Edge-on"):
            ax.text(4.12, y[-1], f"{c} {y[-1]:.0%}", va="center", fontsize=9,
                    color=INK if irregular else MUTED, fontweight="bold" if irregular else "normal")
    close = [p[(p["layer"] == "head") & (p["class"] == c)]["recall"].iloc[0] for c in ["Spiral", "Elliptical", "Merger"]]
    ax.text(4.12, np.mean(close) - 0.035, f"Spiral, Elliptical, Merger\n{min(close):.0%}–{max(close):.0%}",
            va="center", fontsize=9, color=MUTED)
    own = probes[(probes["layer"] == "model's own answer") & (probes["class"] == "Irregular")]["recall"].iloc[0]
    ax.scatter([4], [own], marker="_", s=300, color=INK, lw=2, zorder=4)
    ax.annotate(f"model's own answer\nfor Irregular: {own:.0%}", (4, own), (2.6, 0.22), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xticks(range(5), names)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-0.2, 4.9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_ylabel("recall: share of the class's images\nthat a linear probe on the features finds")
    ax.set_title("Even read directly from the features, Irregular is recognised only 64% of the time", pad=22)
    subtitle(ax, "Balanced linear probe per ConvNeXt stage, 5-fold cross-validation on 3,547 validation images; "
                 "grey = other classes")
    save(fig, "h3_probes_per_stage.png")

    points = pd.read_csv(RESULTS / "h3_points.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.25})
    others = points[points["true"] != "Irregular"]
    for c in ["Spiral", "Elliptical", "Edge-on", "Merger"]:
        part = others[others["true"] == c]
        ax.scatter(part["tsne_x"], part["tsne_y"], s=4, color=COLOUR[c], alpha=0.25, lw=0)
        cx, cy = part["tsne_x"].median(), part["tsne_y"].median()
        ax.text(cx, cy, c, fontsize=11, fontweight="bold", color=INK, ha="center",
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.5), zorder=5)
    irr = points[points["true"] == "Irregular"]
    ax.scatter(irr[irr["correct"]]["tsne_x"], irr[irr["correct"]]["tsne_y"], s=22, color=COLOUR["Irregular"],
               ec="white", lw=0.6, label=f"Irregular, recognised (n={int(irr['correct'].sum())})", zorder=3)
    ax.scatter(irr[~irr["correct"]]["tsne_x"], irr[~irr["correct"]]["tsne_y"], s=22, facecolor="white",
               ec=COLOUR["Irregular"], lw=1.3, label=f"Irregular, missed (n={int((~irr['correct']).sum())})", zorder=3)
    ax.scatter([], [], s=12, color=GREY, label="other images, coloured by true class (named)")
    ax.legend(loc="lower left", fontsize=9, markerscale=1.2)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title("Irregular galaxies have no group of their own inside the model", pad=34)
    subtitle(ax, "t-SNE map of the 640 final features of all 3,547 validation images\n"
                 "t-SNE axes have no units: only closeness counts")
    sil = points.groupby("true")["silhouette"].mean().reindex(SHORT[::-1])
    bx.barh(range(5), sil.values, color=[COLOUR[c] for c in sil.index], height=0.42)
    for k, (c, v) in enumerate(sil.items()):
        bx.text(max(v, 0) + 0.02, k, f"{v:+.2f}", va="center", fontsize=9, color=INK)
    bx.set_yticks(range(5), sil.index)
    bx.axvline(0, color="#888888", lw=0.8)
    bx.set_xlim(-0.15, 0.9)
    bx.set_xlabel("mean silhouette (cosine, −1 to 1)\n> 0: closer to own class\nthan to other classes")
    bx.set_title("How well each class\nforms a group", fontsize=11)
    save(fig, "h3_feature_map.png")

    voted = points[(points["true"] == "Irregular") & points["votes"].notna()]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=False)
    panels = [("vote_Spiral", "spiral_to_irregular", "share of volunteers who saw a spiral", "Spiral centre", 0),
              ("vote_Elliptical", "elliptical_to_irregular", "share of volunteers who saw a smooth galaxy", "Elliptical centre", 0),
              ("vote_Irregular", "spiral_to_irregular", "share of volunteers who saw a disturbance", "Spiral centre", 0)]
    for ax, (vote, axis, xlabel, centre, _) in zip(axes, panels):
        for c in SHORT:
            part = voted[voted["predicted"] == c]
            if len(part):
                ax.scatter(part[vote], part[axis], s=34, color=COLOUR[c], ec="white", lw=0.9, label=f"called {c}", zorder=3)
        rho = spearmanr(voted[vote], voted[axis])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"position: 0 = {centre}, 1 = Irregular centre", fontsize=9)
        ax.set_title(f"Spearman ρ = {rho.correlation:+.2f}  (p = {rho.pvalue:.1g})", fontsize=10, fontweight="normal")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[2].legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1), handletextpad=0.2, title="model's answer",
                   title_fontsize=8.5)
    fig.suptitle("Inside the model, an irregular galaxy sits where people saw spiral or smooth features, "
                 "not where they saw a disturbance", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, 0.9, "86 Irregular validation galaxies with Galaxy Zoo votes; position on the line between "
             "two class centres in the 640 final features (below 0 or above 1 = beyond a centre)", fontsize=9, color=MUTED)
    fig.subplots_adjust(top=0.8, wspace=0.3)
    save(fig, "h3_position_vs_votes.png")


# ====================================================================== H2
STRENGTHS = [0.0, 0.25, 0.5, 0.75, 1.0]


def h2():
    fade = pd.read_csv(RESULTS / "h2_fade.csv")
    fade["kept"] = fade["predicted"] == fade["true"]
    fig, ax = plt.subplots(figsize=(7, 4.3))
    series = [("Elliptical", None, COLOUR["Elliptical"], "-", "Ellipticals, same edit (control)")]
    series += [("Spiral", s, COLOUR["Spiral"], ls, name)
               for s, ls, name in [("Barred Spiral", "-", "Barred spirals"), ("Unbarred Tight Spiral", "--", "Tightly wound spirals"),
                                   ("Unbarred Loose Spiral", ":", "Loosely wound spirals")]]
    ends = []
    for true, subtype, colour, ls, label in series:
        part = fade[(fade["true"] == true) & ((fade["subtype"] == subtype) if subtype else True)]
        y = part.groupby("strength")["kept"].mean().reindex(STRENGTHS)
        ax.plot(STRENGTHS, y, color=colour, ls=ls, lw=2, marker="o", ms=6.5, **RING)
        ends.append([y.iloc[-1], f"{label} {y.iloc[-1]:.0%}  (n={part['idx'].nunique()})", colour, ls])
    ends.sort(key=lambda e: -e[0])                       # spread end labels so they never overlap
    for k in range(1, len(ends)):
        ends[k][0] = min(ends[k][0], ends[k - 1][0] - 0.045)
    for y_label, text, colour, ls in ends:
        ax.plot([1.04, 1.12], [y_label, y_label], color=colour, ls=ls, lw=2, clip_on=False)
        ax.text(1.14, y_label, text, va="center", fontsize=9, color=INK)
    ax.set_xticks(STRENGTHS, ["original", "25%", "50%", "75%", "100%"])
    ax.set_xlim(-0.05, 2.15)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_ylabel("still called their own class")
    ax.set_xlabel("share of the arms and bars faded out (100% = no arms left)")
    spiral_end = fade[(fade["true"] == "Spiral") & (fade["strength"] == 1)]["kept"].mean()
    ax.set_title(f"Without their arms, only {spiral_end:.0%} of spirals are still called Spiral", pad=22)
    subtitle(ax, "300 correctly classified validation spirals (100 per subtype) and 150 ellipticals with the same edit")
    save(fig, "h2_arm_removal.png")

    path = RESULTS / "h2b_without_arms.csv"
    if path.exists():
        follow = pd.read_csv(path)
        order = ["original", "original + grey", "no arms", "no arms + grey", "no arms + round"]
        share = follow.groupby("edit")["predicted"].apply(lambda s: (s == "Spiral").mean()).reindex(order)
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.barh(range(len(order)), share.values, color=COLOUR["Spiral"], height=0.42)
        for k, v in enumerate(share.values):
            ax.text(v + 0.015, k, f"{v:.0%}", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(len(order)), order)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.set_xlabel("share still called Spiral")
        ax.grid(axis="y", visible=False)
        ax.set_title("Once the arms are gone, mainly the flat disc keeps the answer Spiral", pad=34)
        subtitle(ax, "Same 300 spirals (n=300 per bar), one change at a time\n"
                 "grey = colour removed; round = made circular with same area, light profile and colour")
        save(fig, "h2_what_else_says_spiral.png")

    # path through feature space: PCA of the final features of all validation images
    paths = np.load(CACHE / "h2_paths.npz", allow_pickle=True)
    feats = np.load(CACHE / "val_features.npz")["head"]
    from sklearn.decomposition import PCA
    from common import validation_table
    table = validation_table()
    unit = lambda f: f / np.linalg.norm(f, axis=-1, keepdims=True)
    pca = PCA(2, random_state=0).fit(unit(feats))
    xy = pca.transform(unit(feats))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for c in SHORT:
        m = table["true"].values == c
        ax.scatter(xy[m, 0], xy[m, 1], s=3, color=COLOUR[c], alpha=0.18, lw=0)
        ax.text(np.median(xy[m, 0]), np.median(xy[m, 1]), c, fontsize=11, fontweight="bold", color=INK, ha="center",
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.5), zorder=5)
    spiral = paths["true"] == "Spiral"
    f = paths["features"][spiral]
    end_class = fade[(fade["true"] == "Spiral") & (fade["strength"] == 1)].set_index("idx").loc[paths["idx"][spiral], "predicted"].values
    rng = np.random.default_rng(0)
    shown = rng.choice(len(f), 60, replace=False)
    for k in shown:
        track = pca.transform(unit(f[k]))
        colour = COLOUR[end_class[k]] if end_class[k] in COLOUR else MUTED
        ax.plot(track[:, 0], track[:, 1], color=colour, lw=0.8, alpha=0.55)
        ax.scatter(track[-1, 0], track[-1, 1], s=24, color=colour, ec="white", lw=0.8, zorder=3)
        ax.scatter(track[0, 0], track[0, 1], s=9, color=INK, ec="white", lw=0.4, zorder=3)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=4, color=GREY, alpha=0.6, label="validation images, coloured by true class"),
               Line2D([], [], ls="", marker="o", ms=3, color=INK, label="spiral before the edit"),
               Line2D([], [], color=MUTED, lw=1, label="path while arms fade out (0 → 100%)")]
    for c in SHORT:
        if c in set(end_class[shown]):
            handles.append(Line2D([], [], ls="", marker="o", ms=5, color=COLOUR[c], mec="white",
                                  label=f"after the edit: called {c} (n={int((end_class[shown] == c).sum())})"))
    ax.legend(handles=handles, loc="lower right", fontsize=8.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel("first principal component of the final features (no units)")
    ax.set_ylabel("second principal component (no units)")
    ax.set_title("Removing the arms moves spirals towards the Elliptical group", pad=22)
    subtitle(ax, "60 random spirals: black dot = original, line = arms fading out, end dot coloured by the new answer")
    save(fig, "h2_feature_paths.png")

    # position of every spiral on the axis Spiral centre (0) -> Elliptical centre (1), same unit features as the map
    s_centre = unit(feats)[table["true"].values == "Spiral"].mean(0)
    e_centre = unit(feats)[table["true"].values == "Elliptical"].mean(0)
    axis = e_centre - s_centre
    pos = ((unit(f) - s_centre) @ axis) / (axis @ axis)          # galaxies x strengths
    out = pd.DataFrame({"idx": paths["idx"][spiral], "start": pos[:, 0], "end": pos[:, -1],
                        "end_answer": end_class})
    out.to_csv(RESULTS / "h2_feature_axis.csv", index=False)
    move = out["end"] - out["start"]
    print(f"H2 feature axis: {np.mean(move > 0):.0%} move towards Elliptical, median move {move.median():.2f}; "
          f"end position: flipped {out[out.end_answer != 'Spiral']['end'].median():.2f}, "
          f"still Spiral {out[out.end_answer == 'Spiral']['end'].median():.2f}")


# ====================================================================== H1
H1_GROUPS = ["Irregular → Spiral", "Irregular → Elliptical", "Irregular, correct", "Spiral, correct", "Elliptical, correct"]
H1_REGIONS = ["core", "body", "outskirts", "surroundings"]


def h1():
    cam = pd.read_csv(RESULTS / "h1_gradcam_regions.csv")
    ig = pd.read_csv(RESULTS / "h1_ig_regions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    methods = [("Grad-CAM (stage 3, 16 px cells)", cam[cam["target"] == "predicted"]),
               ("Integrated Gradients (pixels)", ig)]
    for ax, (name, data) in zip(axes, methods):
        for k, g in enumerate(H1_GROUPS):
            part = data[data["group"] == g]
            med = part[H1_REGIONS].median()
            colour = COLOUR["Irregular"] if g.startswith("Irregular") else (COLOUR["Spiral"] if g.startswith("Spiral") else COLOUR["Elliptical"])
            ls = {"Irregular → Spiral": "--", "Irregular → Elliptical": ":", }.get(g, "-")
            ax.plot(range(4), np.clip(med.values, 0.01, None), color=colour, ls=ls, lw=2, marker="o", ms=6.5, **RING,
                    label=g)
        ax.set_yscale("log")
        ax.axhline(1, color=INK, lw=0.8)
        ax.text(3.3, 1.12, "fair share", ha="right", va="bottom", fontsize=8.5, color=INK)
        ax.set_xlim(-0.35, 3.35)
        ax.set_xticks(range(4), ["core\n< 0.75 r50", "body\n0.75–2 r50", "outskirts\n2–4 r50", "surroundings\n> 4 r50"])
        ax.set_title(name, fontsize=11)
    axes[0].set_ylabel("attention density, log scale\n(share of attention ÷ share of area)")
    # one legend for both panels; n differs between the methods (Grad-CAM ran on all images)
    labels = []
    for g in H1_GROUPS:
        n_cam, n_ig = (methods[0][1]["group"] == g).sum(), (methods[1][1]["group"] == g).sum()
        labels.append(f"{g}  (n={n_cam:,})" if n_cam == n_ig else f"{g}  (n={n_cam:,} Grad-CAM, {n_ig} IG)")
    fig.legend(axes[0].get_lines()[:len(H1_GROUPS)], labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.02),
               title="true class → model's answer", handlelength=2.6, columnspacing=2)
    fig.suptitle("Neither method finds the model using the outskirts, where tidal tails are",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, 0.9, "Median attention density per ring for the predicted class (values below 0.01 drawn at 0.01); r50 = half-light radius",
             fontsize=9, color=MUTED)
    fig.subplots_adjust(top=0.8, wspace=0.2)
    save(fig, "h1_where_the_model_looks.png")

    # agreement between the two methods
    print("Grad-CAM vs IG agreement (Spearman on a 14x14 grid), median by group:")
    print(ig.groupby("group")["gradcam_agreement"].median().round(2))
    print("IG completeness error, median |error|:", ig["ig_error"].abs().median().round(3))

    h1_examples()
    h1_colour()


def overlay(ax, image, amap, title):
    import torch
    import torch.nn.functional as F
    m = np.clip(np.asarray(amap, np.float32), 0, None)
    if m.shape[0] != 224:
        m = F.interpolate(torch.from_numpy(m)[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
    else:   # pixel-level IG: smooth a little so the pattern is visible
        m = F.avg_pool2d(torch.from_numpy(m)[None, None], 7, stride=1, padding=3)[0, 0].numpy()
    m = m / (np.quantile(m, 0.995) + 1e-9)
    ax.imshow(image)
    ax.imshow(np.clip(m, 0, 1), cmap="magma", alpha=0.6)
    ax.set_title(title, fontsize=8.5)
    ax.axis("off")


def h1_examples():
    from PIL import Image
    from common import validation_images, validation_table
    maps = np.load(CACHE / "h1_maps.npz")
    table = validation_table()
    images = validation_images(table)
    cam_row = {idx: k for k, idx in enumerate(maps["cam_idx"])}
    ig_row = {idx: k for k, idx in enumerate(maps["ig_idx"])}
    wrong = table[(table["true"] == "Irregular") & ~table["correct"]]
    picks = pd.concat([wrong[wrong["predicted"] == "Spiral"].sample(3, random_state=1),
                       wrong[wrong["predicted"] == "Elliptical"].sample(2, random_state=1),
                       table[(table["true"] == "Irregular") & table["correct"]].sample(1, random_state=1)])
    fig, axes = plt.subplots(len(picks), 4, figsize=(9, 2.35 * len(picks)))
    for row_axes, (_, row) in zip(axes, picks.iterrows()):
        image = np.asarray(Image.fromarray(np.asarray(images[row["pos"]])).resize((224, 224)))
        row_axes[0].imshow(image)
        r = row["r50"] * 224 / 256
        for radius, ls in [(0.75 * r, ":"), (2 * r, "--"), (4 * r, "-")]:
            row_axes[0].add_patch(plt.Circle((111.5, 111.5), radius, fill=False, color="white", lw=0.8, ls=ls))
        label = "recognised" if row["correct"] else f"→ {row['predicted']} {row['confidence']:.0%}"
        row_axes[0].set_title(f"Irregular {label}", fontsize=8.5)
        row_axes[0].axis("off")
        overlay(row_axes[1], image, maps["cam_pred"][cam_row[row["idx"]]], f"Grad-CAM: {row['predicted']}")
        overlay(row_axes[2], image, maps["cam_irr"][cam_row[row["idx"]]], "Grad-CAM: Irregular")
        overlay(row_axes[3], image, maps["ig"][ig_row[row["idx"]]], f"Integrated Gradients: {row['predicted']}")
    fig.suptitle("Integrated Gradients stays on the galaxy; Grad-CAM often lights up the empty sky",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, 0.955, "First column: true class → model's answer and its confidence. Circles: core (0.75 r50), body (2 r50), "
             "outskirts (4 r50).\nMaps: evidence for the named class, scaled per map (colour bar). Late-layer cells see most of "
             "the image, so Grad-CAM positions are not pixel positions.", fontsize=9, color=MUTED, va="top")
    fig.subplots_adjust(top=0.91, hspace=0.25, wspace=0.04)
    fig.canvas.draw()
    right = axes[0, 3].get_position(), axes[-1, 3].get_position()
    height = right[0].y1 - right[1].y0
    cax = fig.add_axes([right[0].x1 + 0.1, right[1].y0 + height / 3, 0.015, height / 3])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(cmap="magma", norm=matplotlib.colors.Normalize(0, 1)), cax=cax)
    bar.set_ticks([0, 1], labels=["none", "strongest\nin this map"])
    bar.set_label("evidence for the named class", fontsize=9)
    save(fig, "h1_examples.png")


def h1_colour():
    colour_all = pd.read_csv(RESULTS / "h1_colour_all.csv")
    colour = pd.read_csv(RESULTS / "h1_colour.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    groups = H1_GROUPS
    counts = {}
    for k, g in enumerate(groups):
        part = colour_all[colour_all["group"] == g]["colour_effect_predicted"]
        colour_k = COLOUR["Irregular"] if g.startswith("Irregular") else (COLOUR["Spiral"] if g.startswith("Spiral") else COLOUR["Elliptical"])
        jitter = np.random.default_rng(k).uniform(-0.18, 0.18, len(part))
        ax.scatter(part, k + jitter, s=7, color=colour_k, alpha=0.35, lw=0)
        q1, med, q3 = part.quantile([0.25, 0.5, 0.75])
        ax.plot([q1, q3], [k, k], color=INK, lw=2)
        ax.scatter([med], [k], color=INK, s=40, ec="white", lw=1, zorder=3)
        ax.text(6.2, k, f"median {med:+.2f}", va="center", fontsize=8.5, color=INK)
        counts[g] = len(part)
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_yticks(range(len(groups)), [f"{g} (n={counts[g]})" for g in groups])
    ax.invert_yaxis()
    ax.set_xlim(-4, 7.6)
    ax.set_xlabel("logit of the predicted class: colour image minus grey image\n"
                  "> 0: colour supports the answer. Dot = median, black bar = middle 50%, faint dots = galaxies",
                  fontsize=9)
    ax.set_title("How much colour pushes the model's answer", fontsize=11)
    shares = colour.groupby("group")[["colour_share_core", "colour_share_body", "colour_share_outskirts",
                                      "colour_share_surroundings"]].median().reindex(groups[:3])
    regions = ["core", "body", "outskirts", "surroundings"]
    for k, g in enumerate(groups[:3]):
        left = 0
        for j, rgn in enumerate(regions):
            v = shares.loc[g, "colour_share_" + rgn]
            bx.barh(k, v, left=left, color=["#3b2a5c", "#7a5ca8", "#b9a3d6", "#e3d9ef"][j], height=0.55,
                    edgecolor="white", lw=2)
            if v > 0.12:
                bx.text(left + v / 2, k, f"{rgn}\n{v:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if j < 2 else INK)
            left += v
    bx.set_yticks(range(3), [f"{g} (n={int((colour['group'] == g).sum())})" for g in groups[:3]])
    bx.invert_yaxis()
    bx.set_xlim(0, 1)
    bx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    bx.set_xlabel("share of the colour attribution (|IG| from the grey image)\n"
                  "rings from dark to light: core, body, outskirts, surroundings (> 4 r50)\n"
                  "medians per ring, so rows need not add to 100%", fontsize=9)
    bx.grid(axis="y", visible=False)
    bx.set_title("Where in the galaxy colour acts (Irregular galaxies)", fontsize=11)
    fig.suptitle("Colour pushes missed irregulars towards Spiral, not towards Elliptical; it acts mostly in the body",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.subplots_adjust(top=0.82, wspace=0.75)
    save(fig, "h1_colour.png")


# ====================================================================== Hypothesis 1 checks (supplementary)
CHECK_GROUPS = ["Irregular, correct", "Irregular → Spiral", "Irregular → Elliptical", "Spiral, correct", "Elliptical, correct"]
FRACTIONS = [0, .01, .02, .05, .1, .2, .3, .5]
# methods are not classes, so they get no class colour: ink for Integrated Gradients, brown for Grad-CAM,
# grey for the random reference. Line style and direct labels carry the identity as well.
METHODS = [("IG (sky)", "Integrated Gradients", INK, "-", "o"),
           ("IG (three baselines)", "Integrated Gradients,\nthree baselines", INK, ":", None),
           ("Grad-CAM", "Grad-CAM", "#8c564b", "-", "s"),
           ("random", "random patches", "#9e9e9e", "--", "^")]


def checks():
    d = pd.read_csv(RESULTS / "h1_deletion.csv")
    cols = [c for c in d.columns if c.startswith("p_")]

    # 1. deletion test
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax.axvspan(0.2, 0.5, color="#f4f4f4", lw=0, zorder=0)
    ax.text(0.36, 0.97, "patchy images no longer look\nlike galaxies: random breaks too", ha="center", va="top",
            fontsize=8.5, color=MUTED)
    ends = {}
    for key, label, colour, ls, marker in METHODS:
        y = d[d["order"] == key][cols].mean().values
        ax.plot(FRACTIONS, y, color=colour, ls=ls, lw=2, marker=marker, ms=6 if marker else 0, **RING, zorder=3)
        ends[label] = y
    for label in ["Integrated Gradients", "Grad-CAM", "random patches"]:
        ax.text(0.515, ends[label][-1], label, fontsize=8.5, color=INK, va="center")
    ax.annotate("three baselines: same curve", (0.02, ends["Integrated Gradients,\nthree baselines"][2]), (0.06, 0.12),
                fontsize=8.5, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlim(-0.01, 0.5)
    ax.set_xticks(FRACTIONS[3:] + [0], [f"{x:.0%}" for x in FRACTIONS[3:] + [0]])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("share of 8 × 8 px patches replaced by sky, most important first")
    ax.set_ylabel("probability of the predicted class (mean)")
    subtitle(ax, f"all {d['idx'].nunique()} galaxies of the Hypothesis 1 sample")

    early = cols[:5]
    d["early"] = np.trapezoid(d[early].values, FRACTIONS[:5], axis=1) / 0.1
    table = d.pivot_table(index="group", columns="order", values="early").reindex(CHECK_GROUPS)
    n = d.drop_duplicates("idx")["group"].value_counts()
    for key, label, colour, ls, marker in METHODS:
        if key == "IG (three baselines)":
            continue
        bx.scatter(table[key], range(len(table)), s=60, color=colour, marker=marker, ec="white", lw=1.2, zorder=3,
                   label=label)
    for k, g in enumerate(table.index):
        bx.plot([table.loc[g].min(), table.loc[g].max()], [k, k], color="#dcdcdc", lw=1.2, zorder=1)
    bx.set_yticks(range(len(table)), [f"{g}  (n={n[g]})" for g in table.index])
    bx.invert_yaxis()
    bx.set_xlim(0, 1)
    bx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    bx.set_xlabel("mean probability while the first 10% are deleted\n(lower = the map found what the model uses)")
    bx.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.3)
    bx.grid(axis="y", visible=False)
    subtitle(bx, "per group: Grad-CAM is barely better than random for recognised irregulars")
    fig.suptitle("Deleting what Integrated Gradients marks breaks the prediction fastest",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.subplots_adjust(top=0.84, wspace=0.75)
    save(fig, "h1_check_deletion.png")

    # 2. other baselines
    sky = pd.read_csv(RESULTS / "h1_ig_regions.csv").assign(baseline="sky")
    b = pd.concat([sky[["idx", "group", "baseline", "core", "outskirts"]],
                   pd.read_csv(RESULTS / "h1_ig_baselines.csv")[["idx", "group", "baseline", "core", "outskirts"]]])
    med = b.groupby(["group", "baseline"])[["core", "outskirts"]].median()
    bases = [("sky", "sky (as in the report)", "o", INK), ("blurred", "blurred image", "s", "#8c564b"),
             ("noisy sky", "sky with noise", "^", "#9e9e9e"), ("three baselines", "average of the three", "D", MUTED)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, region, title in [(axes[0], "core", "core (< 0.75 r50)"), (axes[1], "outskirts", "outskirts (2–4 r50), where tails are")]:
        for j, (key, label, marker, colour) in enumerate(bases):
            y = np.arange(len(CHECK_GROUPS)) + (j - 1.5) * 0.12
            ax.scatter([med.loc[(g, key), region] for g in CHECK_GROUPS], y, s=46, marker=marker, color=colour,
                       ec="white", lw=1, zorder=3, label=label)
        if region == "outskirts":
            ax.axvline(1, color=INK, lw=0.9, ls="--")
            ax.text(1.02, -0.55, "fair share", fontsize=8.5, color=INK, va="bottom")
            ax.set_xlim(0, 1.6)
        else:
            ax.set_xlim(0, 85)
        ax.set_xlabel(f"attention density in the {title}\n(1 = share in proportion to area)")
        ax.grid(axis="y", visible=False)
    n = sky["group"].value_counts()
    axes[0].set_yticks(range(len(CHECK_GROUPS)), [f"{g}  (n={n[g]})" for g in CHECK_GROUPS])
    axes[0].invert_yaxis()
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Integrated Gradients\nbaseline")
    subtitle(axes[0], "median per group, 305 galaxies")
    fig.suptitle("With every baseline the core leads, and the outskirts stay below fair share in all but one case",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.subplots_adjust(top=0.84, wspace=0.08)
    save(fig, "h1_check_baselines.png")


# ====================================================================== input-output example (problem context)
def context():
    """One typical validation galaxy per class, plus one typical mistake, with the model's five probabilities.

    'Typical' = the correctly classified galaxy whose confidence is closest to the median confidence of
    its class, so the examples are not hand-picked best cases.
    """
    from common import validation_images, validation_table
    table = validation_table()
    images = validation_images(table)
    probs = [c for c in table.columns if c.startswith("p_")]
    picks = []
    for c in SHORT:
        part = table[(table["true"] == c) & table["correct"]]
        picks.append((part.iloc[(part["confidence"] - part["confidence"].median()).abs().argmin()], False))
    wrong = table[(table["true"] == "Irregular") & (table["predicted"] == "Spiral")]
    picks.append((wrong.iloc[(wrong["confidence"] - wrong["confidence"].median()).abs().argmin()], True))

    fig, axes = plt.subplots(2, len(picks), figsize=(2.15 * len(picks), 4.6), gridspec_kw=dict(height_ratios=[1, 0.62]))
    for k, (row, mistake) in enumerate(picks):
        ax, bx = axes[0, k], axes[1, k]
        ax.imshow(images[row["pos"]])
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(not mistake)
            side.set_color("#bdbdbd")
        if mistake:
            for side in ["top", "bottom", "left", "right"]:
                ax.spines[side].set_visible(True)
                ax.spines[side].set_color(INK)
                ax.spines[side].set_linewidth(2.5)
        ax.set_title(f"label: {row['true']}", fontsize=9.5, color=INK, loc="center")
        ax.grid(False)
        p = row[probs].values.astype(float)
        bx.barh(range(5), p, color=[COLOUR[c] if c == row["predicted"] else GREY for c in SHORT], height=0.62)
        bx.set_xlim(0, 1)
        bx.set_yticks(range(5), SHORT if k == 0 else [""] * 5, fontsize=8.5)
        bx.invert_yaxis()
        bx.set_xticks([0, 0.5, 1], ["0", "", "100%"], fontsize=8)
        bx.grid(axis="y", visible=False)
        top = p.argmax()
        if p[top] >= 0.6:      # label inside the bar
            bx.text(p[top] - 0.03, top, f"{p[top]:.0%}", va="center", ha="right", fontsize=8.5, color="white",
                    fontweight="bold")
        else:
            bx.text(p[top] + 0.03, top, f"{p[top]:.0%}", va="center", ha="left", fontsize=8.5, color=INK)
        bx.set_title(("wrong: " if mistake else "answer: ") + row["predicted"], fontsize=9.5, loc="center",
                     color=INK, fontweight="bold" if mistake else "normal")
    axes[1, 0].set_ylabel("model's probability", fontsize=8.5)
    fig.suptitle("Input: a 256 × 256 px colour image of one galaxy.  Output: a probability for each of the five classes",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.01, 0.905, "Typical validation galaxies (confidence closest to their class's median) and, on the right, a typical "
             "mistake (black frame): an Irregular galaxy called Spiral", fontsize=9, color=MUTED)
    fig.subplots_adjust(top=0.82, hspace=0.42, wspace=0.2)
    save(fig, "input_output_example.png")


def main():
    wanted = sys.argv[1:] or ["h1", "h2", "h3", "checks", "context"]
    needs = {"h1": "h1_ig_regions.csv", "h2": "h2_fade.csv", "h3": "h3_points.csv", "checks": "h1_deletion.csv",
             "context": "h3_points.csv"}
    for name in wanted:
        if (RESULTS / needs[name]).exists():
            globals()[name]()
        else:
            print(f"skipped {name}: {needs[name]} not found yet")


if __name__ == "__main__":
    main()
