# PRWN runs under the shared protocol

Light outputs of the PRWN runs (metrics, training curves, logs; no checkpoints).
All runs follow `common/README.md`: `ds_FSL_224x204` read as is, ImageNet normalization,
no augmentation, original `train` / `valid` / `test` folders, model selection on `valid`,
test once on the 1000 shared episodes of `common/test_episodes.json`.

Backbone: ResNet-12 (same as NCA) trained from scratch. Training episodes: 5-way 1-shot,
1 query per class, 20,000 steps; the random walk goes through the query embeddings.

## Results (test, 5-way, mean +/- 95% CI over 1000 episodes)

| Run | Optimizer | Metric (train and test) | 1-shot | 5-shot | 1-shot + CL2N | 5-shot + CL2N | Best valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`harmonized_prwn_resnet12_sgd`** (main result) | SGD lr 0.003, momentum 0.9, Nesterov, wd 5e-4, cosine | squared Euclidean | **84.32 +/- 0.99** | **92.82 +/- 0.73** | 84.16 +/- 1.01 | 92.82 +/- 0.72 | 87.20 (step 12,000) |
| `harmonized_prwn_resnet12_cosine` | same SGD | cosine, learned scale (10 -> 25.8) | 86.32 +/- 1.00 | 92.22 +/- 0.77 | 83.36 +/- 1.03 | 90.34 +/- 0.83 | 88.16 (step 15,500) |
| `harmonized_prwn_resnet12_mahalanobis` | same SGD | Mahalanobis (within-species covariance, shrinkage 0.9, refit every 500 steps) | 85.02 +/- 0.97 | 92.94 +/- 0.74 | 84.90 +/- 0.99 | 92.90 +/- 0.74 | 88.56 (step 9,500) |
| `harmonized_prwn_resnet12` (variant) | AdamW lr 1e-3, wd 1e-4, cosine | squared Euclidean | 81.22 +/- 1.05 | 89.58 +/- 0.87 | 79.50 +/- 1.10 | 88.56 +/- 0.90 | 86.00 (step 8,500) |

Same embeddings, other metric at test time only:

| Model | Test metric | 1-shot | 5-shot |
| --- | --- | --- | --- |
| SGD (Euclidean-trained) | Mahalanobis, shrinkage 0.9, chosen on `valid` (`scripts/eval_mahalanobis.py`, `mahalanobis.json`) | 85.64 +/- 0.99 | **94.02 +/- 0.67** |
| Cosine-trained | squared Euclidean | 82.34 +/- 1.02 | 89.24 +/- 0.87 |
| Mahalanobis-trained | squared Euclidean, no whitening | 80.42 +/- 1.09 | 89.22 +/- 0.88 |

Reference on the same episodes, with no training at all: raw pixels averaged into an
8x8 grid give 68.3 +/- 1.3 % (1-shot) and 80.5 +/- 1.1 % (5-shot).

## Paired comparisons (same 1000 episodes)

Every model is tested on the same episodes, so the difference is computed episode by
episode: mean difference in points, 95% CI = 1.96 sd / sqrt(1000), then the number of
episodes where A wins / B wins (ties left out). `*` = the CI excludes 0.

| A - B | 1-shot | 5-shot |
| --- | --- | --- |
| cosine - SGD Euclidean | **+2.00 +/- 0.93 \*** (241 / 153) | -0.60 +/- 0.75 (131 / 160) |
| Mahalanobis-trained - SGD Euclidean | +0.70 +/- 0.82 (197 / 162) | +0.12 +/- 0.62 (102 / 101) |
| SGD + Mahalanobis at test - SGD Euclidean | **+1.32 +/- 0.62 \*** (145 / 84) | **+1.20 +/- 0.48 \*** (96 / 41) |
| Mahalanobis-trained - SGD + Mahalanobis at test | -0.62 +/- 0.76 (138 / 165) | **-1.08 +/- 0.58 \*** (70 / 116) |
| cosine - SGD + Mahalanobis at test | +0.68 +/- 0.90 (205 / 173) | **-1.80 +/- 0.67 \*** (89 / 168) |
| cosine - Mahalanobis-trained | **+1.30 +/- 0.88 \*** (218 / 162) | **-0.72 +/- 0.70 \*** (105 / 145) |

What it says:

- The cosine metric helps 1-shot (+2.0 points, significant) but not 5-shot.
- Whitening the Euclidean model at test time helps both settings (+1.3 / +1.2), at no
  training cost.
- Training with the Mahalanobis metric adds nothing over the Euclidean model (+0.7 / +0.1,
  not significant) and is worse than whitening at test time in 5-shot (-1.1). The network
  relies on the whitening: without it, its own embeddings lose 4.6 points in 1-shot.
- With the plain Euclidean distance, the cosine and Mahalanobis-trained models score
  below the main model (82.34 and 80.42 vs 84.32 in 1-shot): their gains belong to the
  metric they were trained with, not to better embeddings in general.
- Best of each setting: cosine in 1-shot (86.32), SGD + Mahalanobis at test in 5-shot
  (94.02); they do not differ significantly in 1-shot (+0.68 +/- 0.90).

Nearest test neighbour of each test image, in the space the classifier uses (from
`scripts/plot_embedding_map.py`): same species / same genus 68.0 / 92.1 % (SGD Euclidean),
66.8 / 91.3 % (cosine), 70.0 / 93.7 % (Mahalanobis-trained, whitened).

## How the SGD learning rate was chosen: `sweep_optimizer/`

`scripts/sweep_optimizer.py`: 4,000-step runs, same episodes, ranked on `valid` only (the
test was never run for these). `summary.csv` holds the ranking:

| Candidate | Best valid (%) |
| --- | --- |
| AdamW 1e-3 | 85.08 |
| SGD 0.003 | 84.20 |
| SGD 0.0003 | 84.16 |
| SGD 0.001 | 83.96 |
| SGD 0.01 | 83.28 |
| SGD 0.1, cosine | 79.36 |
| SGD 0.1, x0.1 at 70% (exact NCA settings) | 77.92 |
| SGD 0.03 | 75.92 |

SGD 0.0003-0.003 tie (~84 %, within the CI); 0.003 was kept as the best and the only one
still improving at the end. The NCA learning rate (0.1, tuned for batches of 128 images) is
too high for 10-image episodes.

## Learning rate of the cosine and Mahalanobis runs: `sweep_cosine/`

Same 4,000-step sweep with the cosine metric (`--sweep-name sweep_cosine`), SGD only:
0.003 85.56 %, 0.001 84.60 %, 0.01 83.28 %, 0.03 83.28 % on `valid`. 0.003 was kept, as for
the Euclidean run. No sweep was run for Mahalanobis: it reuses 0.003, best for both other
metrics.

## Caveats

- One seed per run: the gaps between metrics hold for these runs, not for every seed.
  The test-time metric of a model was chosen on `valid` (Mahalanobis) or set before
  training (cosine); the test was read once per model.
- The SGD recipe also changes the weight decay (5e-4 vs 1e-4): the gain
  is that of the whole recipe, not of SGD alone.
- The SGD run was accidentally launched twice at the same time (same config, same seed).
  Both runs reached their best validation (87.20 %) at step 12,000; the files here come
  from the second one, whose step-12,000 checkpoint is the one both runs tested. The two
  validation curves differ by 1-3 points at some steps: GPU non-determinism, a useful
  reminder that validation gaps below ~1.5 points are noise.
