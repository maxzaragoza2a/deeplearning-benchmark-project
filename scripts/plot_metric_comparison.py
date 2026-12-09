"""Euclidean (SGD), cosine and Mahalanobis PRWN + ResNet-12 side by side, on the 1000 shared episodes.

One figure, two panels (5-way 1-shot and 5-shot). Each row is one way of comparing
embeddings with prototypes:
- SGD, Euclidean: the main result (harmonized_prwn_resnet12_sgd);
- SGD + Mahalanobis at test only: same embeddings, whitened with the train within-species
  covariance (shrinkage 0.9, the setting chosen on valid by scripts/eval_mahalanobis.py);
- cosine, learned scale (harmonized_prwn_resnet12_cosine);
- Mahalanobis during training (harmonized_prwn_resnet12_mahalanobis, whitening W of its checkpoint).
Dot = mean accuracy, bar = 95% CI over the episodes. On the right, the paired difference
with the Euclidean run (same episodes, episode by episode); a star marks a CI that excludes 0.

Reads the cached test (and SGD train) embeddings of scripts/plot_embedding_map.py, in results/.
Output: figures/insights/metric_comparison.png and metric_comparison.csv.

Example:
    python scripts/plot_metric_comparison.py
"""

import argparse
import csv
import sys
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from common.protocol import episode_accuracies, load_episodes  # noqa: E402
from plot_embedding_map import GRID, INK, INK_2, INK_3, PALETTE  # noqa: E402
from src.models.whitening import shrinkage_whitening, within_class_covariance  # noqa: E402

SHRINKAGE = 0.9  # best test-only setting on valid (results/harmonized_prwn_resnet12_sgd/mahalanobis.json)


def test_rows(cached_paths: list[str], episodes: dict) -> torch.Tensor:
    """Row of each image of the shared episode file in the cached embeddings."""
    position = {unicodedata.normalize("NFC", p): k for k, p in enumerate(cached_paths)}
    split = episodes["protocol"]["split"]
    return torch.tensor([position[unicodedata.normalize("NFC", f"{split}/{image['path']}")]
                         for image in episodes["images"]])


def cached(results: Path, run: str, split: str = "test") -> dict:
    path = results / run / f"{split}_embeddings.pt"
    if not path.exists():
        sys.exit(f"Missing {path}: run scripts/plot_embedding_map.py on this run first.")
    return torch.load(path)


def variants(results: Path, episodes: dict) -> dict[str, dict[int, np.ndarray]]:
    """{name: {n_shot: per-episode accuracy}} for the four ways of comparing embeddings."""
    def scores(z: torch.Tensor, metric: str = "euclidean") -> dict[int, np.ndarray]:
        return {k: episode_accuracies(z.float(), episodes, k, metric=metric) for k in episodes["protocol"]["shots"]}

    out = {}
    sgd = cached(results, "harmonized_prwn_resnet12_sgd")
    train = cached(results, "harmonized_prwn_resnet12_sgd", "train")
    rows = test_rows(sgd["paths"], episodes)
    out["SGD, Euclidean (main)"] = scores(sgd["embeddings"][rows])
    w = shrinkage_whitening(within_class_covariance(train["embeddings"], train["species"]), SHRINKAGE)
    out["SGD + Mahalanobis at test only"] = scores((sgd["embeddings"].double() @ w.T)[rows])

    cos = cached(results, "harmonized_prwn_resnet12_cosine")
    out["Cosine, learned scale"] = scores(cos["embeddings"][test_rows(cos["paths"], episodes)], "cosine")

    maha = cached(results, "harmonized_prwn_resnet12_mahalanobis")
    state = torch.load(results / "harmonized_prwn_resnet12_mahalanobis" / "best_model.pt", map_location="cpu")
    whitened = maha["embeddings"].double() @ state["whitening"].double().T
    out["Mahalanobis in training"] = scores(whitened[test_rows(maha["paths"], episodes)])
    return out


def ci95(values: np.ndarray) -> float:
    return 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def draw(acc: dict, reference: str, out: Path, span: float = 6.0) -> list[dict]:
    names = list(acc)
    shots = sorted(next(iter(acc.values())))
    slots = (0, 1, 2, 6)  # blue, orange, green, violet: skips the low-contrast yellow
    colors = {name: PALETTE[s] for s, name in zip(slots, names)}  # fixed per method, same in both panels
    y = np.arange(len(names))[::-1]
    table = []

    fig, axes = plt.subplots(1, len(shots), figsize=(11, 3.6), sharey=True)
    for ax, k in zip(axes, shots):
        means = {n: 100 * acc[n][k].mean() for n in names}
        cis = {n: 100 * ci95(acc[n][k]) for n in names}
        center = (min(m - cis[n] for n, m in means.items()) + max(m + cis[n] for n, m in means.items())) / 2
        lo, hi = center - span / 2, center + span / 2  # same span in both panels: gaps compare across panels
        ax.axvline(means[reference], color=INK_3, linewidth=1, linestyle="--", zorder=1)
        for n, yy in zip(names, y):
            m, c = means[n], cis[n]
            ax.plot([m - c, m + c], [yy, yy], color=colors[n], linewidth=2, solid_capstyle="round", zorder=2)
            ax.scatter([m], [yy], s=70, color=colors[n], edgecolor="#fcfcfb", linewidth=2, zorder=3)
            ax.text(m, yy + 0.22, f"{m:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK,
                    bbox=dict(boxstyle="square,pad=0.1", facecolor="#fcfcfb", edgecolor="none"), zorder=4)
            if n == reference:
                label, weight = "reference", "normal"
            else:
                d = acc[n][k] - acc[reference][k]
                dm, dc = 100 * d.mean(), 100 * ci95(d)
                significant = abs(dm) > dc
                label, weight = f"{dm:+.2f} ± {dc:.2f}{' *' if significant else ''}", "bold" if significant else "normal"
            ax.text(hi + 0.15, yy, label, ha="left", va="center", fontsize=8.5, color=INK_2, weight=weight)
            row = {"method": n, "shots": k, "accuracy": round(m, 2), "ci95": round(c, 2)}
            if n != reference:
                row.update(paired_diff=round(dm, 2), paired_ci95=round(dc, 2))
            table.append(row)
        ax.set_xlim(lo, hi)
        ax.set_title(f"5-way {k}-shot", fontsize=10, color=INK, loc="left")
        ax.text(1.0, 1.02, "vs SGD Euclidean", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8, color=INK_3)
        ax.set_xlabel("Accuracy on the 1000 shared test episodes (%)")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=9, color=INK)
    axes[0].set_ylim(-0.6, len(names) - 0.3)
    fig.suptitle("PRWN + ResNet-12: which metric between embeddings and prototypes?", x=0.01, ha="left",
                 fontsize=11, color=INK, y=1.04)
    fig.text(0.01, 0.955, "Dot = mean accuracy, bar = 95% CI. Right of each panel: paired difference with "
             "SGD Euclidean on the same episodes (points, 95% CI); * and bold = CI excludes 0. One seed per run.",
             fontsize=8.5, color=INK_2, ha="left")
    fig.subplots_adjust(wspace=0.55)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out-dir", type=Path, default=ROOT / "figures" / "insights")
    args = p.parse_args()

    episodes = load_episodes()
    acc = variants(args.results, episodes)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = draw(acc, "SGD, Euclidean (main)", args.out_dir / "metric_comparison.png")
    with open(args.out_dir / "metric_comparison.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "shots", "accuracy", "ci95", "paired_diff", "paired_ci95"])
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(row)
    print(f"Written to {args.out_dir / 'metric_comparison.png'}")


if __name__ == "__main__":
    main()
