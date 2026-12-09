"""Shared helpers for the AI-aided Phase II analyses (white-box).

- loads the AstroVision checkpoint with plain timm (same loader as Phase I)
- loads the 3,547 validation images (same seed-42 split as Phase I), cached as a .npy
- joins Phase I tables (predictions, input properties, volunteer votes)
- internal-model tools: per-stage features, Grad-CAM at any stage, Integrated Gradients
- region masks in units of the galaxy's half-light radius r50
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # phase_2_ai_aided/
REPO = ROOT.parent
PHASE1 = REPO / "phase_1_ai_aided" / "claude"
sys.path.insert(0, str(PHASE1 / "src"))
from model import CLASS_NAMES, GALAXY10_NAMES, MEAN, STD, load_model  # noqa: E402,F401

DATA = REPO / "data" / "Galaxy10_DECals.h5"
RESULTS, FIGURES, CACHE = ROOT / "results", ROOT / "figures", ROOT / "cache"
for d in (RESULTS, FIGURES, CACHE):
    d.mkdir(exist_ok=True)

SHORT = ["Spiral", "Elliptical", "Edge-on", "Irregular", "Merger"]
# Same class colours as the Phase I pages
CLASS_COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]
SPIRAL, ELLIPTICAL, EDGE_ON, IRREGULAR, MERGER = range(5)
SEED = 42

torch.set_num_threads(4)
_MEAN = torch.tensor(MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(STD).view(1, 3, 1, 1)


# ---------------------------------------------------------------- data
def validation_table():
    """One row per validation image (Phase I predictions + input properties + votes)."""
    pred = pd.read_csv(PHASE1 / "results" / "predictions.csv")
    pred = pred[pred["split"] == "val"].sort_values("idx").reset_index(drop=True)
    props = pd.read_csv(PHASE1 / "results" / "input_props.csv").drop(columns="redshift")
    votes = pd.read_csv(PHASE1 / "results" / "volunteer_votes.csv")
    votes = votes[votes["split"] == "val"][["idx"] + CLASS_NAMES + ["votes", "verdict"]]
    votes = votes.rename(columns={c: "vote_" + s for c, s in zip(CLASS_NAMES, SHORT)})
    table = pred.merge(props, on="idx", how="left").merge(votes, on="idx", how="left")
    table["pos"] = np.arange(len(table))             # row in the image cache
    table["true"] = np.array(SHORT)[table["label5"]]
    table["predicted"] = np.array(SHORT)[table["pred"]]
    table["subtype"] = np.array(GALAXY10_NAMES)[table["label10"]]
    table["correct"] = table["label5"] == table["pred"]
    return table


def validation_images(table=None):
    """uint8 array (3547, 256, 256, 3), in the order of validation_table()."""
    path = CACHE / "val_images.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    table = validation_table() if table is None else table
    with h5py.File(DATA, "r") as f:
        images = f["images"][np.sort(table["idx"].values)]
    np.save(path, images)
    return np.load(path, mmap_mode="r")


def sample(table, mask, n, seed=SEED):
    rows = table[mask]
    return rows if len(rows) <= n else rows.sample(n, random_state=seed)


# ---------------------------------------------------------------- model input
def to_tensor(images):
    """uint8 (B,256,256,3) -> float (B,3,224,224) in [0,1], same resize as the author's pipeline."""
    x = torch.stack([torch.from_numpy(np.array(Image.fromarray(np.asarray(im)).resize((224, 224), Image.BILINEAR)))
                     for im in images]).permute(0, 3, 1, 2).float() / 255.0
    return x


def normalise(x):
    return (x - _MEAN) / _STD


def predict(model, images, batch=64, features=False):
    """Softmax probabilities (and pooled 640-d features) for uint8 images."""
    probs, feats = [], []
    for b in range(0, len(images), batch):
        with torch.no_grad():
            logits, f = model(normalise(to_tensor(images[b:b + batch])), return_features=True)
        probs.append(torch.softmax(logits, 1).numpy())
        feats.append(f.numpy())
    probs = np.concatenate(probs)
    return (probs, np.concatenate(feats)) if features else probs


def logits_of(model, images, batch=64):
    out = []
    for b in range(0, len(images), batch):
        with torch.no_grad():
            out.append(model(normalise(to_tensor(images[b:b + batch]))).numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- internals
def _run_from(model, a, start):
    """Continue the forward pass from the output of stage `start-1`."""
    enc = model.encoder
    for stage in enc.stages[start:]:
        a = stage(a)
    a = enc.norm_pre(a)
    return model.head(enc.forward_head(a))


def stage_outputs(model, x):
    """List of the 4 stage feature maps for a normalised batch."""
    enc = model.encoder
    a = enc.stem(x)
    outs = []
    for stage in enc.stages:
        a = stage(a)
        outs.append(a)
    return outs


def stage_features(model, images, batch=64):
    """Global-average-pooled features of each stage: list of 4 arrays (N, C_s), plus pooled head features."""
    per_stage = [[] for _ in range(4)]
    head = []
    for b in range(0, len(images), batch):
        with torch.no_grad():
            x = normalise(to_tensor(images[b:b + batch]))
            outs = stage_outputs(model, x)
            for s, a in enumerate(outs):
                per_stage[s].append(a.mean((2, 3)).numpy())
            head.append(model.encoder.forward_head(model.encoder.norm_pre(outs[-1])).numpy())
    return [np.concatenate(p) for p in per_stage], np.concatenate(head)


def validation_features(model=None):
    """Cached per-stage pooled features and the 640-d head features of all validation images."""
    path = CACHE / "val_features.npz"
    if not path.exists():
        model = load_model() if model is None else model
        stages, head = stage_features(model, validation_images())
        np.savez(path, stage1=stages[0], stage2=stages[1], stage3=stages[2], stage4=stages[3], head=head)
    return dict(np.load(path))


# ---------------------------------------------------------------- arm removal (H2)
_YY256, _XX256 = np.mgrid[:256, :256] - 127.5


def galaxy_shape(image, r50, iterations=4):
    """Axis ratio q and major-axis direction from second moments of the galaxy's own light.

    Only pixels more than 3 sigma above the sky are used, inside an elliptical window that is
    refined a few times. A plain circular window lets sky noise and stars pull q towards 1
    (flat galaxies would come out too round).

    Neighbouring galaxies and stars are left out: sources are found at a high level, where touching
    objects are still separate, and every pixel belongs to the nearest one. Only the pixels of the
    central source are used. Without this, a close neighbour turned the galaxy into a long streak.
    """
    from scipy import ndimage
    x = np.asarray(image, np.float32)
    lum = (x - sky_colour(image).astype(np.float32)).mean(2)
    border = np.concatenate([lum[:10].ravel(), lum[-10:].ravel(), lum[:, :10].ravel(), lum[:, -10:].ravel()])
    sigma = 1.4826 * np.median(np.abs(border - np.median(border)))
    smoothed = ndimage.gaussian_filter(lum, 1.0)
    seeds, n = ndimage.label(smoothed > max(5 * sigma, 0.15 * smoothed[120:136, 120:136].max()))
    central = seeds[120:136, 120:136]
    central = central[central > 0]
    own = np.ones_like(lum, bool)
    if central.size and n > 1:
        _, (iy, ix) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
        own = seeds[iy, ix] == np.bincount(central).argmax()
    w_all = np.where((lum > 3 * sigma) & own, lum, 0)
    q, major = 1.0, np.array([1.0, 0.0])
    for _ in range(iterations):
        window = elliptical_radius(q, major) < 2.5 * r50 / np.sqrt(q)     # same area as a circle of 2.5 r50
        w = w_all * window
        if w.sum() <= 0:
            break
        xx, yy = _XX256, _YY256
        cxx, cyy, cxy = (w * xx * xx).sum() / w.sum(), (w * yy * yy).sum() / w.sum(), (w * xx * yy).sum() / w.sum()
        eig, vec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
        q = float(np.clip(np.sqrt(max(eig[0], 1e-6) / max(eig[1], 1e-6)), 0.2, 1.0))
        major = vec[:, 1]
    return q, major


def elliptical_radius(q, major):
    u = _XX256 * major[0] + _YY256 * major[1]          # along the major axis
    v = -_XX256 * major[1] + _YY256 * major[0]         # along the minor axis
    return np.hypot(u, v / q)


def smooth_model(image, r50):
    """Smooth version of a galaxy: per-channel median along ellipses that follow its own shape.

    Keeps the radial brightness profile, axis ratio, orientation and colour gradient,
    and removes everything that is not symmetric around the centre (arms, bars, clumps, tails).
    Returns (smooth image float32, elliptical radius map in px, residual luminance).
    """
    x = np.asarray(image, np.float32)
    sky = sky_colour(image).astype(np.float32)
    lum = (x - sky).mean(2)
    q, major = galaxy_shape(image, r50)
    re = elliptical_radius(q, major)
    bins = np.floor(re).astype(int)
    smooth = np.empty_like(x)
    top = bins.max() + 1
    for c in range(3):
        values = x[..., c].ravel()
        order = np.argsort(bins.ravel(), kind="stable")
        sorted_bins = bins.ravel()[order]
        starts = np.searchsorted(sorted_bins, np.arange(top))
        ends = np.searchsorted(sorted_bins, np.arange(top), side="right")
        profile = np.array([np.median(values[order[s:e]]) if e > s else np.nan for s, e in zip(starts, ends)])
        profile = pd.Series(profile).interpolate(limit_direction="both").values
        smooth[..., c] = profile[bins]
    residual = lum - (smooth - sky).mean(2)
    return smooth, re, residual


def remove_arms(image, r50, strength, smooth=None, re=None):
    """Blend the galaxy towards its smooth model: strength 0 = original, 1 = no arms.

    Only the galaxy is changed (elliptical radius < 3 r50, fading out until 4 r50).
    """
    if smooth is None:
        smooth, re, _ = smooth_model(image, r50)
    weight = strength * np.clip((4 * r50 - re) / r50, 0, 1)[..., None]
    # the median model is noise-free: add noise at the image's own sky noise level, so only the arms change
    border = np.concatenate([np.asarray(image)[:10].reshape(-1, 3), np.asarray(image)[-10:].reshape(-1, 3)]).astype(np.float32)
    sigma = 1.4826 * np.median(np.abs(border - np.median(border, 0)), 0)
    noise = np.random.default_rng(0).normal(0, 1, smooth.shape).astype(np.float32) * sigma
    out = np.asarray(image, np.float32) * (1 - weight) + (smooth + noise) * weight
    return out.clip(0, 255).round().astype(np.uint8)


def grad_cam(model, images, classes, stage=2, batch=32):
    """Grad-CAM at the output of `stage` (0..3) for one class per image.

    Returns (N, 224, 224) maps, ReLU'd and upsampled, not normalised.
    Stage 2 gives a 14x14 grid (16 px cells), stage 3 a 7x7 grid.
    """
    classes = np.array(classes, dtype=np.int64)
    maps = []
    for b in range(0, len(images), batch):
        x = normalise(to_tensor(images[b:b + batch]))
        with torch.no_grad():
            a = model.encoder.stem(x)
            for st in model.encoder.stages[:stage + 1]:
                a = st(a)
        a = a.detach().requires_grad_(True)
        logits = _run_from(model, a, stage + 1)
        cls = torch.from_numpy(classes[b:b + batch]).long()
        logits.gather(1, cls[:, None]).sum().backward()
        weights = a.grad.mean((2, 3), keepdim=True)
        cam = F.relu((weights * a).sum(1, keepdim=True))
        maps.append(F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[:, 0].detach().numpy())
    return np.concatenate(maps)


def integrated_gradients(model, image, cls, baseline, steps=16):
    """Integrated Gradients for one uint8 image against a uint8 baseline image.

    Returns (attribution (3,224,224) in input space, completeness error).
    Sum of attributions ~= logit(image) - logit(baseline) (completeness).
    """
    x = to_tensor(image[None])
    x0 = to_tensor(baseline[None])
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps      # midpoint rule
    path = (x0 + alphas.view(-1, 1, 1, 1) * (x - x0)).requires_grad_(True)
    logits = model(normalise(path))
    logits[:, cls].sum().backward()
    attribution = ((x - x0) * path.grad.mean(0, keepdim=True))[0].detach().numpy()
    with torch.no_grad():
        delta = (model(normalise(x))[0, cls] - model(normalise(x0))[0, cls]).item()
    return attribution, attribution.sum() - delta, delta


# ---------------------------------------------------------------- geometry
N224 = 224
_YY, _XX = np.mgrid[:N224, :N224]
DIST224 = np.hypot(_YY - (N224 - 1) / 2, _XX - (N224 - 1) / 2)
SCALE = N224 / 256                                     # r50 is measured on the 256 px image

# Regions in units of the half-light radius r50 (median r50 is 21.5 px on the 256 px image)
REGIONS = {"core": (0.0, 0.75), "body": (0.75, 2.0), "outskirts": (2.0, 4.0), "surroundings": (4.0, 99.0)}


def region_masks(r50):
    r = r50 * SCALE
    return {name: (DIST224 >= lo * r) & (DIST224 < hi * r) for name, (lo, hi) in REGIONS.items()}


def region_density(attribution_map, r50):
    """Share of positive attribution in each region divided by the region's share of the image.

    1 = the region gets attention in proportion to its area, >1 more, <1 less.
    """
    m = np.clip(attribution_map, 0, None)
    total = m.sum()
    out = {}
    for name, mask in region_masks(r50).items():
        area = mask.mean()
        out[name] = (m[mask].sum() / total) / area if total > 0 and area > 0 else np.nan
    return out


def region_share(attribution_map, r50):
    """Share of positive attribution in each region (sums to 1)."""
    m = np.clip(attribution_map, 0, None)
    total = m.sum()
    return {name: m[mask].sum() / total if total > 0 else np.nan for name, mask in region_masks(r50).items()}


def sky_colour(image):
    b = np.concatenate([image[:10].reshape(-1, 3), image[-10:].reshape(-1, 3),
                        image[:, :10].reshape(-1, 3), image[:, -10:].reshape(-1, 3)])
    return np.median(b, axis=0)


def sky_baseline(image):
    return np.broadcast_to(sky_colour(image).astype(np.uint8), image.shape).copy()


def grey(image):
    g = np.asarray(image, np.float32).mean(2, keepdims=True).round().astype(np.uint8)
    return np.repeat(g, 3, axis=2)
