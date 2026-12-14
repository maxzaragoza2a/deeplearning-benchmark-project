"""Tests of the shared protocol (common/) and of the harmonized pipeline.

None of them needs the dataset: images are synthetic, the episode file is read as committed.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from common.protocol import (
    EPISODES_1SHOT_FILE, EPISODES_FILE, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, TRANSFORM, cl2n, episode_accuracies,
    load_episodes, load_image,
)
from src.data.dataset import DatasetIndex, load_images
from src.models.conv4 import ImagePreprocessor
from src.models.resnet12 import ResNet12


@pytest.fixture(scope="module")
def episodes():
    return load_episodes(EPISODES_FILE)


def random_image(size=IMAGE_SIZE, seed=0) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(pixels)


# --------------------------------------------------------------------------- episode file

def test_episode_file_matches_the_group_protocol(episodes):
    protocol = episodes["protocol"]
    assert protocol["n_way"] == 5 and protocol["shots"] == [1, 5] and protocol["n_query"] == 1
    assert protocol["n_episodes"] == len(episodes["episodes"]) == 1000
    assert protocol["image_size"] == list(IMAGE_SIZE)


def test_every_episode_is_well_formed(episodes):
    per_class = episodes["protocol"]["min_images_per_class"]
    n_images = len(episodes["images"])
    for episode in episodes["episodes"]:
        assert len(set(episode["classes"])) == 5
        flat = [i for picks in episode["images"] for i in picks]
        assert len(flat) == len(set(flat)) == 5 * per_class  # no image twice in an episode
        assert all(0 <= i < n_images for i in flat)
        for name, picks in zip(episode["classes"], episode["images"]):
            assert all(episodes["images"][i]["path"].startswith(name + "/") for i in picks)


def test_1shot_episode_file_matches_the_group_protocol():
    episodes = load_episodes(EPISODES_1SHOT_FILE)
    protocol = episodes["protocol"]
    assert protocol["n_way"] == 5 and protocol["shots"] == [1] and protocol["n_query"] == 1
    assert protocol["min_images_per_class"] == 2 and protocol["distinct_images"] is True
    assert protocol["n_episodes"] == len(episodes["episodes"]) == 1000
    assert len({image["path"].split("/")[0] for image in episodes["images"]}) == 107
    n_images = len(episodes["images"])
    for episode in episodes["episodes"]:
        assert len(set(episode["classes"])) == 5
        flat = [i for picks in episode["images"] for i in picks]
        assert len(flat) == len(set(flat)) == 10 and all(0 <= i < n_images for i in flat)
        for name, (support, query) in zip(episode["classes"], episode["images"]):
            assert episodes["images"][support]["path"].startswith(name + "/")
            assert episodes["images"][query]["path"].startswith(name + "/")
            md5s = (episodes["images"][support]["md5"], episodes["images"][query]["md5"])
            assert None in md5s or md5s[0] != md5s[1]  # the query is never a copy of its support


def test_episode_accuracies_with_the_1shot_file():
    episodes = load_episodes(EPISODES_1SHOT_FILE)
    n_images = len(episodes["images"])
    # One distinct direction per class: nearest prototype is always right.
    names = sorted({image["path"].split("/")[0] for image in episodes["images"]})
    label = [names.index(image["path"].split("/")[0]) for image in episodes["images"]]
    embeddings = torch.nn.functional.one_hot(torch.tensor(label), len(names)).float()
    assert embeddings.shape[0] == n_images
    assert episode_accuracies(embeddings, episodes, n_shot=1).mean() == 1.0


# --------------------------------------------------------------------------- preprocessing

def test_transform_is_totensor_then_imagenet_normalize():
    image = random_image()
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    expected = (pixels - torch.tensor(IMAGENET_MEAN).view(3, 1, 1)) / torch.tensor(IMAGENET_STD).view(3, 1, 1)
    output = TRANSFORM(image)
    assert output.shape == (3, IMAGE_SIZE[1], IMAGE_SIZE[0])
    assert torch.allclose(output, expected, atol=1e-6)


def test_training_preprocessing_equals_the_shared_transform():
    # The training script normalizes uint8 tensors on the GPU: it must match TRANSFORM exactly.
    image = random_image(seed=1)
    preprocess = ImagePreprocessor(torch.tensor(IMAGENET_MEAN), torch.tensor(IMAGENET_STD), hflip=False).eval()
    uint8 = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0)
    assert torch.allclose(preprocess(uint8)[0], TRANSFORM(image), atol=1e-6)


def test_wrong_image_size_is_refused(tmp_path):
    path = tmp_path / "wrong.jpg"
    random_image(size=(224, 224)).save(path)
    with pytest.raises(ValueError, match="expected 224x204"):
        load_image(path)
    index = DatasetIndex([path], np.zeros(1, dtype=np.int64), ["a"], [])
    with pytest.raises(ValueError, match="expected 224x204"):
        load_images(index, IMAGE_SIZE, letterbox=False)


def test_images_at_the_right_size_are_loaded_untouched(tmp_path):
    path = tmp_path / "right.png"  # lossless, to compare pixels exactly
    image = random_image(seed=2)
    image.save(path)
    index = DatasetIndex([path], np.zeros(1, dtype=np.int64), ["a"], [])
    loaded = load_images(index, IMAGE_SIZE, letterbox=False)
    assert torch.equal(loaded[0], torch.from_numpy(np.array(image)).permute(2, 0, 1))


# --------------------------------------------------------------------------- evaluation

def test_separable_embeddings_give_perfect_accuracy(episodes):
    # One direction per class: every query is closest to its own prototype.
    classes = sorted({image["path"].split("/")[0] for image in episodes["images"]})
    label = {name: i for i, name in enumerate(classes)}
    embeddings = torch.eye(len(classes))[[label[image["path"].split("/")[0]] for image in episodes["images"]]]
    for n_shot in (1, 5):
        assert episode_accuracies(embeddings, episodes, n_shot).mean() == 1.0


def test_random_embeddings_give_chance_accuracy(episodes):
    embeddings = torch.randn(len(episodes["images"]), 32, generator=torch.Generator().manual_seed(0))
    assert abs(episode_accuracies(embeddings, episodes, 1).mean() - 0.2) < 0.03


def test_cl2n_centers_then_gives_unit_norm():
    embeddings = torch.randn(10, 8) + 5
    mean = embeddings.mean(dim=0, keepdim=True)
    out = cl2n(embeddings, mean)
    assert torch.allclose(out.norm(dim=1), torch.ones(10), atol=1e-6)
    assert torch.allclose(out, (embeddings - mean) / (embeddings - mean).norm(dim=1, keepdim=True), atol=1e-6)


# --------------------------------------------------------------------------- backbone

def test_resnet12_gives_640_dimensions_at_the_dataset_size():
    model = ResNet12().eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, IMAGE_SIZE[1], IMAGE_SIZE[0])).shape == (2, 640)
    assert model.out_dim == 640


# --------------------------------------------------------------------------- optimizers

def test_optimizer_and_schedule_follow_the_config():
    from types import SimpleNamespace

    from scripts.train_harmonized import build_optimizer, build_scheduler

    cfg = SimpleNamespace(optimizer="sgd", lr=0.1, weight_decay=5e-4, momentum=0.9, nesterov=True,
                          lr_schedule="step", lr_milestone=0.7, lr_gamma=0.1, n_steps=10)
    optimizer = build_optimizer([torch.nn.Parameter(torch.zeros(1))], cfg)
    group = optimizer.param_groups[0]
    assert isinstance(optimizer, torch.optim.SGD)
    assert group["momentum"] == 0.9 and group["nesterov"] and group["weight_decay"] == 5e-4
    scheduler = build_scheduler(optimizer, cfg)
    lrs = []
    for _ in range(10):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert lrs[:7] == [0.1] * 7 and all(abs(lr - 0.01) < 1e-12 for lr in lrs[7:])  # x0.1 at 70%

    cfg.optimizer, cfg.lr_schedule = "adamw", "cosine"
    assert isinstance(build_optimizer([torch.nn.Parameter(torch.zeros(1))], cfg), torch.optim.AdamW)


def test_set_overrides_are_nested_and_typed():
    from scripts.train_harmonized import parse_sets

    assert parse_sets(["train.lr=0.01", "train.nesterov=true", "run_name=a/b"]) == {
        "train": {"lr": 0.01, "nesterov": True}, "run_name": "a/b",
    }
    with pytest.raises(ValueError):
        parse_sets(["train.lr"])


# --------------------------------------------------------------------------- cosine metric

def test_cosine_logits_ignore_the_norm_and_scale_with_the_temperature():
    from src.models.prwn import prototype_logits

    points, prototypes = torch.randn(6, 16), torch.randn(5, 16)
    base = prototype_logits(points, prototypes, 1.0, "cosine")
    assert base.abs().max() <= 1 + 1e-6  # cosine values
    assert torch.allclose(prototype_logits(3 * points, 0.5 * prototypes, 1.0, "cosine"), base, atol=1e-5)
    assert torch.allclose(prototype_logits(points, prototypes, 10.0, "cosine"), 10 * base, atol=1e-5)
    # Euclidean stays the default and unchanged.
    assert torch.allclose(prototype_logits(points, prototypes, 2.0),
                          -2.0 * torch.cdist(points, prototypes).pow(2), atol=1e-3)


def test_prwn_loss_backpropagates_into_a_learned_temperature():
    from src.models.prwn import prwn_loss

    log_scale = torch.nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
    support = torch.randn(5, 1, 8, requires_grad=True)
    query = torch.randn(5, 1, 8, requires_grad=True)
    loss, stats = prwn_loss(support, query, query.reshape(-1, 8), 0.5, 3, 0.7, 0.1, 1.0,
                            log_scale.exp(), "cosine")
    loss.backward()
    assert np.isfinite(stats["loss"]) and log_scale.grad is not None and support.grad is not None


def test_cosine_protocol_ignores_a_global_rescaling(episodes):
    embeddings = torch.randn(len(episodes["images"]), 32, generator=torch.Generator().manual_seed(1))
    plain = episode_accuracies(embeddings, episodes, 1, metric="cosine")
    assert np.allclose(episode_accuracies(embeddings * 3.0, episodes, 1, metric="cosine"), plain)
    # Separable embeddings: perfect with cosine too.
    classes = sorted({image["path"].split("/")[0] for image in episodes["images"]})
    onehot = torch.eye(len(classes))[[classes.index(image["path"].split("/")[0]) for image in episodes["images"]]]
    assert episode_accuracies(onehot, episodes, 5, metric="cosine").mean() == 1.0


def test_learned_temperature_has_no_weight_decay():
    from types import SimpleNamespace

    from scripts.train_harmonized import build_optimizer

    cfg = SimpleNamespace(optimizer="sgd", lr=0.003, weight_decay=5e-4, momentum=0.9, nesterov=True)
    scale = torch.nn.Parameter(torch.tensor(2.3))
    optimizer = build_optimizer([torch.nn.Parameter(torch.zeros(3))], cfg, no_decay=[scale])
    assert optimizer.param_groups[0]["weight_decay"] == 5e-4
    assert optimizer.param_groups[1]["weight_decay"] == 0.0 and optimizer.param_groups[1]["params"] == [scale]


# --------------------------------------------------------------------------- Mahalanobis

def test_whitening_gives_the_shrinkage_mahalanobis_distance():
    from src.models.whitening import shrinkage_whitening, within_class_covariance

    gen = torch.Generator().manual_seed(0)
    x = torch.randn(60, 6, generator=gen, dtype=torch.float64) @ torch.randn(6, 6, generator=gen, dtype=torch.float64)
    labels = np.repeat(np.arange(6), 10)
    sigma = within_class_covariance(x, labels)
    alpha = 0.3
    d = sigma.shape[0]
    mean_var = torch.trace(sigma) / d
    shrunk = (1 - alpha) * sigma + alpha * mean_var * torch.eye(d, dtype=torch.float64)
    w = shrinkage_whitening(sigma, alpha)
    diff = x[0] - x[1]
    expected = mean_var * diff @ torch.linalg.inv(shrunk) @ diff  # Mahalanobis, mean variance kept
    assert torch.allclose((w @ diff).pow(2).sum(), expected, rtol=1e-8)


def test_full_shrinkage_is_exactly_euclidean():
    from src.models.whitening import shrinkage_whitening, within_class_covariance

    x = torch.randn(40, 5, generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 3
    w = shrinkage_whitening(within_class_covariance(x, np.repeat(np.arange(4), 10)), 1.0)
    assert torch.allclose(torch.cdist(x @ w.T, x @ w.T), torch.cdist(x, x), atol=1e-6)
    with pytest.raises(ValueError):
        shrinkage_whitening(torch.eye(3), 0.0)
