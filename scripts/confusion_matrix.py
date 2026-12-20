"""Confusion matrix of a harmonized run over all the species (129-way classification).

Every `test` image is classified among all the species at once, by the nearest prototype,
each prototype being the mean embedding of the `train` images of its species. This is the
evaluation suggested by the professor: since the test species are training species, the
prototypes can be computed on the training images, and no species needs to be dropped.
It uses the metric the model was trained with (whitening for a Mahalanobis run).

Outputs, in `figures/confusion/<run_name without 'harmonized_'>/`:
- `metrics.json`: top-1 / top-5 species accuracy, genus accuracy, balanced accuracy;
- `confusion_matrix.csv`: counts, rows = true species, columns = predicted species;
- `confused_pairs.csv`: the off-diagonal cells, most frequent first;
- `confusion_full.png`: the whole matrix, species grouped by genus (appendix);
- `confusion_top.png`: the sub-matrix of the species of the most confused pairs (slide);
- `error_examples.png`: a few misclassified test images next to the nearest training image
  of the predicted species and of the true species.

The embeddings are cached next to the checkpoint (`train_embeddings.pt`, `test_embeddings.pt`,
shared with scripts/plot_embedding_map.py), so re-plotting is instant.

Examples:
    python scripts/confusion_matrix.py
    python scripts/confusion_matrix.py --config configs/harmonized/prwn_resnet12_cosine.yaml --label "PRWN (cosine)"
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from common.protocol import list_split  # noqa: E402
from plot_embedding_map import INK, INK_2, INK_3, SURFACE, classifier_space, split_embeddings  # noqa: E402
from src.utils.config import load_config  # noqa: E402

# Sequential scale: one hue, from the surface to a dark blue (magnitude = share of the row).
BLUES = LinearSegmentedColormap.from_list("blues", [SURFACE, "#cfe0f5", "#2a78d6", "#0d3b75"])
WRONG, RIGHT = "#e34948", "#1baf7a"


def show(name: str) -> str:
    """Species name as displayed: single spaces (some folder names contain a double space)."""
    return " ".join(name.split())


def distances(queries: torch.Tensor, references: torch.Tensor, metric: str) -> torch.Tensor:
    """Distance as the classifier sees it: squared Euclidean, or 1 - cosine for a cosine run."""
    return 1 - scores(queries, references, metric) if metric == "cosine" else -scores(queries, references, metric)


def scores(queries: torch.Tensor, prototypes: torch.Tensor, metric: str) -> torch.Tensor:
    """(n_queries, n_classes) similarity: higher is closer, as the classifier sees it."""
    if metric == "cosine":
        return F.normalize(queries, dim=1) @ F.normalize(prototypes, dim=1).T
    return -torch.cdist(queries, prototypes).pow(2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "harmonized" / "prwn_resnet12_sgd.yaml")
    p.add_argument("--label", default="PRWN + ResNet-12 (SGD)", help="model name in the titles")
    p.add_argument("--data-root", type=Path, help="overrides data_root")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), help="overrides device")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--top-pairs", type=int, default=8, help="pairs whose species form the slide sub-matrix")
    p.add_argument("--examples", type=int, default=3, help="misclassified images shown in error_examples.png")
    p.add_argument("--out-dir", type=Path, help="default: figures/confusion/<run_name without 'harmonized_'>/")
    args = p.parse_args()

    overrides = {}
    if args.data_root:
        overrides["data_root"] = str(args.data_root.resolve())
    if args.device:
        overrides["device"] = args.device
    config = load_config(args.config, overrides or None)
    device = config.resolve_device()

    train, train_species = split_embeddings(config, config.run_dir, device, args.batch_size, split="train")
    test, test_species = split_embeddings(config, config.run_dir, device, args.batch_size, split="test")
    train, metric = classifier_space(config, train)
    test, _ = classifier_space(config, test)

    # Species sorted by genus, then name: confusions inside a genus sit next to the diagonal.
    species = sorted(set(train_species) | set(test_species), key=lambda s: (s.split()[0], s))
    index = {s: i for i, s in enumerate(species)}
    y_train = torch.tensor([index[s] for s in train_species])
    y_test = np.array([index[s] for s in test_species])
    missing = [s for s in species if not (y_train == index[s]).any()]
    if missing:
        sys.exit(f"No training image for {missing}: no prototype can be built.")
    prototypes = torch.stack([train[y_train == k].mean(dim=0) for k in range(len(species))])

    s = scores(test, prototypes, metric)
    ranking = s.argsort(dim=1, descending=True).numpy()
    y_pred = ranking[:, 0]
    genus = np.array([name.split()[0] for name in species])

    n = len(species)
    matrix = np.zeros((n, n), dtype=int)
    np.add.at(matrix, (y_test, y_pred), 1)
    per_class = np.diag(matrix) / np.maximum(matrix.sum(axis=1), 1)
    tested = matrix.sum(axis=1) > 0
    metrics = {
        "run": config.run_name, "metric": metric, "n_species": n, "n_test_images": len(y_test),
        "top1": float(100 * (y_pred == y_test).mean()),
        "top5": float(100 * (ranking[:, :5] == y_test[:, None]).any(axis=1).mean()),
        "genus": float(100 * (genus[y_pred] == genus[y_test]).mean()),
        "balanced": float(100 * per_class[tested].mean()),
    }

    out_dir = args.out_dir or ROOT / "figures" / "confusion" / config.run_name.removeprefix("harmonized_")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    with open(out_dir / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true \\ predicted"] + species)
        for name, row in zip(species, matrix):
            writer.writerow([name] + row.tolist())

    totals = matrix.sum(axis=1)
    pairs = [(matrix[i, j], i, j) for i in range(n) for j in range(n) if i != j and matrix[i, j] > 0]
    pairs.sort(key=lambda t: (-t[0], -t[0] / totals[t[1]], species[t[1]]))
    with open(out_dir / "confused_pairs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_species", "predicted_species", "count", "n_test_true", "share_of_true_pct", "same_genus"])
        for count, i, j in pairs:
            writer.writerow([species[i], species[j], count, totals[i], f"{100 * count / totals[i]:.1f}",
                             genus[i] == genus[j]])

    subtitle = (f"{len(y_test)} test images classified among all {n} species (prototypes: mean of the train "
                f"images, {metric} metric). Top-1 {metrics['top1']:.1f}%, top-5 {metrics['top5']:.1f}%, "
                f"genus {metrics['genus']:.1f}%.")
    plot_full(matrix, species, genus, f"{args.label}: confusion matrix over the {n} species", subtitle,
              out_dir / "confusion_full.png")
    plot_top(matrix, species, pairs, args.top_pairs, f"{args.label}: most confused species", subtitle,
             out_dir / "confusion_top.png")
    plot_examples(config, species, pairs, y_test, y_pred, train, test, train_species, prototypes, metric,
                  args.examples,
                  out_dir / "error_examples.png")

    print(f"{config.run_name}: {n}-way over all species, {len(y_test)} test images")
    for key in ("top1", "top5", "genus", "balanced"):
        print(f"  {key:<9} {metrics[key]:6.2f} %")
    print("Most confused pairs (true -> predicted, count / test images of the true species):")
    for count, i, j in pairs[:10]:
        print(f"  {species[i]} -> {species[j]}: {count}/{totals[i]}")
    print(f"Written to {out_dir}")


def row_shares(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)


def style(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(which="both", length=0)


def plot_full(matrix, species, genus, title, subtitle, out):
    """Whole matrix, rows normalized; a square-root scale keeps single errors visible."""
    n = len(species)
    fig, ax = plt.subplots(figsize=(22, 21))
    image = ax.imshow(row_shares(matrix), cmap=BLUES, norm=PowerNorm(0.5, vmin=0, vmax=1), interpolation="nearest")
    names = [show(name) for name in species]
    ax.set_xticks(range(n), names, rotation=90, fontsize=6.5, color=INK_2)
    ax.set_yticks(range(n), names, fontsize=6.5, color=INK_2)
    # Genus blocks: thin lines between genera, genus name on top.
    bounds = [0] + [k for k in range(1, n) if genus[k] != genus[k - 1]] + [n]
    for b in bounds[1:-1]:
        ax.axhline(b - 0.5, color=INK_3, linewidth=0.4)
        ax.axvline(b - 0.5, color=INK_3, linewidth=0.4)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a >= 3:
            ax.text((a + b - 1) / 2, -1.2, genus[a], ha="center", va="bottom", fontsize=8, style="italic",
                    color=INK, rotation=90 if b - a < 6 else 0)
    ax.set_xlabel("Predicted species", color=INK_2)
    ax.set_ylabel("True species", color=INK_2)
    style(ax)
    bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01)
    bar.set_label("Share of the true species' test images (square-root scale)", color=INK_2, fontsize=8)
    bar.outline.set_visible(False)
    # Genus names sit just above the matrix; subtitle and title go above them.
    ax.text(0, 1.05, subtitle + " Lines separate genera.", transform=ax.transAxes, fontsize=10, color=INK_2,
            va="bottom")
    ax.text(0, 1.065, title, transform=ax.transAxes, fontsize=16, fontweight="bold", color=INK, va="bottom")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")  # vector version for the appendix
    plt.close(fig)


def plot_top(matrix, species, pairs, top_pairs, title, subtitle, out):
    """Sub-matrix of the species involved in the most confused pairs, with counts in the cells."""
    keep = []
    for _, i, j in pairs[:top_pairs]:
        for k in (i, j):
            if k not in keep:
                keep.append(k)
    if not keep:
        return
    keep.sort()  # genus order, as in the full matrix
    sub = matrix[np.ix_(keep, keep)]
    shares = sub / np.maximum(matrix[keep].sum(axis=1, keepdims=True), 1)  # share of ALL the row's images
    m = len(keep)
    size = max(7, 0.8 * m + 4)
    fig, ax = plt.subplots(figsize=(size + 1.5, size))
    ax.imshow(shares, cmap=BLUES, norm=PowerNorm(0.5, vmin=0, vmax=1), interpolation="nearest")
    for r in range(m):
        for c in range(m):
            if sub[r, c]:
                dark = shares[r, c] > 0.45
                ax.text(c, r, str(sub[r, c]), ha="center", va="center", fontsize=13,
                        color=SURFACE if dark else INK, fontweight="bold" if r != c else "normal")
    names = [show(species[k]) for k in keep]
    totals = matrix[keep].sum(axis=1)
    ax.set_xticks(range(m), names, rotation=45, ha="right", fontsize=12, color=INK_2, style="italic")
    ax.set_yticks(range(m), [f"{name} ({t})" for name, t in zip(names, totals)], fontsize=12,
                  color=INK_2, style="italic")
    ax.set_xticks(np.arange(-0.5, m), minor=True)
    ax.set_yticks(np.arange(-0.5, m), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.set_xlabel("Predicted species", color=INK_2, fontsize=12)
    ax.set_ylabel("True species (number of test images)", color=INK_2, fontsize=12)
    style(ax)
    ax.set_title(title, pad=52, loc="left", fontsize=16, fontweight="bold")
    ax.text(0, 1.02, f"Species of the {min(top_pairs, len(pairs))} most frequent confusions. Cells: number "
            f"of test images (rows do not sum\nto the total: errors towards other species are not shown).",
            transform=ax.transAxes, fontsize=11, color=INK_2, va="bottom")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_examples(config, species, pairs, y_test, y_pred, train, test, train_species, prototypes, metric,
                  n_examples, out):
    """Misclassified test images (one per true species, from the most confused pairs), each next to
    the nearest train image of the predicted and of the true species."""
    test_paths = list_split(config.data_root, "test")
    train_paths = list_split(config.data_root, "train")
    y_train = np.array([species.index(s) for s in train_species])
    rows, used = [], set()
    for _, i, j in pairs:
        if i in used:  # one example per true species, so that the examples differ
            continue
        wrong = np.flatnonzero((y_test == i) & (y_pred == j))
        if len(wrong):
            used.add(i)
            rows.append((wrong[0], i, j))
        if len(rows) == n_examples:
            break
    if not rows:
        return

    def nearest_train(q, k):
        candidates = np.flatnonzero(y_train == k)
        d = distances(test[q : q + 1], train[candidates], metric)[0]
        return candidates[int(d.argmin())], float(d.min())

    unit = "squared Euclidean distance" if metric != "cosine" else "cosine distance (1 - cos)"
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 3.4 * len(rows)), squeeze=False)
    headers = ["Test image", "Predicted species (nearest train image)", "True species (nearest train image)"]
    for r, (q, i, j) in enumerate(rows):
        d_proto = distances(test[q : q + 1], prototypes[[j, i]], metric)[0]
        near_j, d_j = nearest_train(q, j)
        near_i, d_i = nearest_train(q, i)
        cells = [(test_paths[q], f"true: {show(species[i])}\nto prototypes: predicted {d_proto[0]:.3g}, "
                  f"true {d_proto[1]:.3g}", INK),
                 (train_paths[near_j], f"{show(species[j])}\nto the test image: {d_j:.3g}", WRONG),
                 (train_paths[near_i], f"{show(species[i])}\nto the test image: {d_i:.3g}", RIGHT)]
        for c, (path, caption, color) in enumerate(cells):
            ax = axes[r, c]
            with Image.open(path) as image:
                ax.imshow(image.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(color)
                spine.set_linewidth(2.5 if c else 0.5)
            ax.set_xlabel(caption, fontsize=9, style="italic", color=INK)
            if r == 0:
                ax.set_title(headers[c], fontsize=9.5, color=INK_2, loc="center", fontweight="normal")
    fig.suptitle(f"Classification errors of the 129-way classifier ({unit}s; the prediction is the "
                 "nearest prototype)", x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
