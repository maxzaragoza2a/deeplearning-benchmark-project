"""Test-time Mahalanobis distances on a trained harmonized model (no retraining).

Mahalanobis = Euclidean distance after whitening: z = Lambda^(-1/2) U^T x, with
Sigma = U Lambda U^T a covariance estimated on the `train` embeddings. With 640-d
embeddings and 1 support image per class, a per-class covariance is impossible, so the
covariance is shared and regularized, in the two ways of the reference sheets:

- shrinkage: Sigma_a = (1 - a) Sigma + a tr(Sigma)/d I (full rank), a in ALPHAS;
- truncation (Joseph, Galeano & Lillo, d_FM^K): keep the K leading eigen-directions of
  Sigma and whiten them, K in KS;
- FPC ablation (Ferraty & Vieu): the same K directions without the division by
  sqrt(lambda). The gap FPC -> d_FM^K is what the whitening itself brings.

Each one is tried with two covariances estimated on `train`: "within" (each image centered
on its species' mean, the shared covariance of LDA / FM_C) and "total" (plain PCA). Every
setting is scored on 500 fixed `valid` episodes (5-way 1-shot, 1 query); the best setting of
each family is then evaluated once on the 1000 shared test episodes, Euclidean on z.

Outputs in results/<run>/: mahalanobis_valid.csv (every setting) and mahalanobis.json (the
selected settings and their test scores), and figures/insights/<run>/mahalanobis_valid.png.

Examples:
    python scripts/eval_mahalanobis.py
    python scripts/eval_mahalanobis.py --config configs/harmonized/prwn_resnet12.yaml --label "PRWN + ResNet-12 (AdamW)"
"""

import argparse
import csv
import json
import math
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

from common.protocol import episode_accuracies, load_episodes, summarize  # noqa: E402
from plot_embedding_map import INK_2, INK_3, PALETTE, split_embeddings  # noqa: E402
from src.data.episodes import EpisodeSampler  # noqa: E402
from src.utils.config import load_config  # noqa: E402

ALPHAS = [0.001, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9]
KS = [4, 8, 16, 32, 64, 128, 256, 512]
N_VAL_EPISODES = 500


def covariance(x: torch.Tensor, species: list[str], kind: str) -> torch.Tensor:
    """Shared covariance (d, d) of the train embeddings: within-species or total."""
    x = x.double()
    if kind == "total":
        centered = x - x.mean(dim=0, keepdim=True)
    else:
        labels = np.array(species)
        centered = x.clone()
        for name in np.unique(labels):
            rows = torch.from_numpy(np.flatnonzero(labels == name))
            centered[rows] -= x[rows].mean(dim=0, keepdim=True)
    return centered.T @ centered / (len(x) - 1)


def transforms_for(sigma: torch.Tensor) -> dict[tuple[str, float], torch.Tensor]:
    """{(family, parameter): W} so that the distance of the family is ||W x - W y||."""
    eigenvalues, eigenvectors = torch.linalg.eigh(sigma)  # ascending
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues, eigenvectors = eigenvalues[order].clamp_min(1e-12), eigenvectors[:, order]
    d = sigma.shape[0]
    mean_variance = eigenvalues.sum() / d
    out = {}
    for alpha in ALPHAS:  # Sigma_a has the same eigenvectors, eigenvalues (1-a) l + a tr/d
        shrunk = (1 - alpha) * eigenvalues + alpha * mean_variance
        out[("shrinkage", alpha)] = (eigenvectors / shrunk.sqrt()).T
    for k in KS:
        if k <= d:
            out[("truncated", k)] = (eigenvectors[:, :k] / eigenvalues[:k].sqrt()).T
            out[("fpc", k)] = eigenvectors[:, :k].T
    return out


def valid_episodes(species: list[str], seed: int) -> list:
    """The validation episodes of the training script: 5-way 1-shot 1-query, fixed seed."""
    labels = np.array([sorted(set(species)).index(s) for s in species])
    pools = {int(c): np.flatnonzero(labels == c) for c in np.unique(labels)}
    sampler = EpisodeSampler(pools, {}, 5, 1, 1, n_unlabeled=0)
    rng = np.random.default_rng(seed)
    return [sampler.sample(rng) for _ in range(N_VAL_EPISODES)]


def valid_accuracy(z: torch.Tensor, episodes: list) -> dict:
    scores = []
    for episode in episodes:
        prototypes = z[episode.support].mean(dim=1)
        predicted = torch.cdist(z[episode.query], prototypes).argmin(dim=1)
        scores.append((predicted == torch.arange(len(prototypes))).float().mean().item())
    scores = np.array(scores)
    return {"accuracy": float(100 * scores.mean()),
            "ci95": float(100 * 1.96 * scores.std(ddof=1) / math.sqrt(len(scores)))}


def test_rows(cached_paths: list[str], episodes: dict) -> torch.Tensor:
    """Row of each image of the shared episode file in the cached test embeddings."""
    position = {unicodedata.normalize("NFC", p): k for k, p in enumerate(cached_paths)}
    split = episodes["protocol"]["split"]
    return torch.tensor([position[unicodedata.normalize("NFC", f"{split}/{image['path']}")]
                         for image in episodes["images"]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "harmonized" / "prwn_resnet12_sgd.yaml")
    p.add_argument("--label", default="PRWN + ResNet-12 (SGD)", help="model name in the figure title")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), help="overrides device")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    config = load_config(args.config, {"device": args.device} if args.device else None)
    device = config.resolve_device()
    train, train_species = split_embeddings(config, config.run_dir, device, args.batch_size, "train")
    valid, valid_species = split_embeddings(config, config.run_dir, device, args.batch_size, "valid")
    test, _ = split_embeddings(config, config.run_dir, device, args.batch_size, "test")
    episodes = load_episodes()
    test_z_rows = test_rows(torch.load(config.run_dir / "test_embeddings.pt")["paths"], episodes)
    val_eps = valid_episodes(valid_species, config.seed)

    # --- Every setting on valid ---
    rows = [{"covariance": "-", "family": "euclidean", "parameter": "-",
             **valid_accuracy(valid.double(), val_eps)}]
    transforms = {}
    for kind in ("within", "total"):
        for (family, parameter), w in transforms_for(covariance(train, train_species, kind)).items():
            transforms[(kind, family, parameter)] = w
            rows.append({"covariance": kind, "family": family, "parameter": parameter,
                         **valid_accuracy(valid.double() @ w.T, val_eps)})
    euclid_val = rows[0]["accuracy"]
    print(f"Valid 1-shot, Euclidean: {euclid_val:.2f} %")

    # --- Best setting of each family (on valid), then the shared test once ---
    summary = {"euclidean": {"valid": rows[0]}}
    selected = {"euclidean": None}
    for family in ("shrinkage", "truncated", "fpc"):
        best = max((r for r in rows if r["family"] == family), key=lambda r: r["accuracy"])
        selected[family] = (best["covariance"], family, best["parameter"])
        summary[family] = {"valid": best}
    test_embeddings = test.double()
    for family, key in selected.items():
        z = test_embeddings if key is None else test_embeddings @ transforms[key].T
        z = z[test_z_rows].float()
        summary[family]["test"] = {f"{k}shot": summarize(episode_accuracies(z, episodes, k))
                                   for k in episodes["protocol"]["shots"]}

    with open(config.run_dir / "mahalanobis_valid.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(config.run_dir / "mahalanobis.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"\n{'family':<11} {'covariance':<10} {'param':>7} {'valid 1-shot':>13} {'test 1-shot':>15} {'test 5-shot':>15}")
    for family, entry in summary.items():
        v, t = entry["valid"], entry["test"]
        print(f"{family:<11} {v['covariance']:<10} {str(v['parameter']):>7} {v['accuracy']:>12.2f}% "
              f"{t['1shot']['accuracy']:>8.2f}+/-{t['1shot']['ci95']:.2f} {t['5shot']['accuracy']:>8.2f}+/-{t['5shot']['ci95']:.2f}")

    draw(rows, euclid_val, args.label,
         ROOT / "figures" / "insights" / config.run_name.removeprefix("harmonized_") / "mahalanobis_valid.png")
    print(f"\nWritten to {config.run_dir} and figures/insights/")


def draw(rows: list[dict], euclid: float, label: str, out: Path) -> None:
    """Valid accuracy of every setting: truncation vs K (left), shrinkage vs alpha (right)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    series = [("truncated", "within", "d_FM^K, within-species covariance", PALETTE[0], "o"),
              ("truncated", "total", "d_FM^K, total covariance", PALETTE[1], "s"),
              ("fpc", "total", "FPC (no whitening), total", PALETTE[2], "^")]
    for family, kind, name, color, marker in series:
        pts = sorted((r["parameter"], r["accuracy"]) for r in rows if r["family"] == family and r["covariance"] == kind)
        left.plot([k for k, _ in pts], [a for _, a in pts], color=color, marker=marker, markersize=6, label=name)
    left.set_xscale("log", base=2)
    left.set_xticks(KS)
    left.set_xticklabels([str(k) for k in KS])
    left.set_xlabel("K, number of principal directions kept")
    for kind, color, marker in (("within", PALETTE[0], "o"), ("total", PALETTE[1], "s")):
        pts = sorted((r["parameter"], r["accuracy"]) for r in rows if r["family"] == "shrinkage" and r["covariance"] == kind)
        right.plot([a for a, _ in pts], [acc for _, acc in pts], color=color, marker=marker, markersize=6,
                   label=f"{kind} covariance")
    right.set_xscale("log")
    right.set_xlabel("Shrinkage a toward the identity (1 = Euclidean)")
    for ax in (left, right):
        ax.axhline(euclid, color=INK_3, linestyle="--", linewidth=1.2)
        ax.text(ax.get_xlim()[0], euclid, " Euclidean", va="bottom", fontsize=7.5, color=INK_3)
        ax.set_ylabel("Valid accuracy, 5-way 1-shot (%)")
        ax.grid(color="#e6e5e1", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="lower right", labelcolor=INK_2, fontsize=7.5)
    left.set_title("Truncated Mahalanobis d_FM^K vs K", loc="left")
    right.set_title("Shrinkage Mahalanobis vs a", loc="left")
    fig.suptitle(f"{label}: Mahalanobis distances at test time, chosen on valid (500 episodes)",
                 x=0.06, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
