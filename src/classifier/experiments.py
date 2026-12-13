"""Deterministic CPU training and evaluation helpers."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from src.classifier import LeafClassifier


def image_tensor(path, size):
    with Image.open(path) as image:
        pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
    return F.interpolate(pixels[None].float() / 255, size=(size, size),
                         mode="bilinear", align_corners=False)[0]


def partition(rows, size):
    return (torch.stack([image_tensor(row["path"], size) for row in rows]),
            torch.tensor([int(row["label"]) for row in rows]))


def synthetic_partition(folder, classes, size, real_labels, ratio, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for index, name in enumerate(classes):
        candidates = sorted((Path(folder) / name).glob("*.png"))
        count = round(int((real_labels == index).sum()) * ratio)
        if count < 1 or len(candidates) < count:
            raise ValueError(f"{name} : {count} images requises, {len(candidates)} disponibles.")
        rows.extend({"path": candidates[i], "label": index}
                    for i in rng.permutation(len(candidates))[:count])
    return partition(rows, size), [str(row["path"]) for row in rows]


def train_model(train, val, classes, config, seed, output, augment=False, synth=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = LeafClassifier(classes, config["image_size"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    train_x, train_y = train
    real_count = len(train_y)
    if synth is not None:
        train_x = torch.cat((train_x, synth[0]))
        train_y = torch.cat((train_y, synth[1]))
    val_x, val_y = val
    history, best, weights = [], -1, None
    for epoch in range(config["epochs"]):
        model.train()
        order = torch.randperm(len(train_y), generator=rng)[:real_count]
        losses = []
        for idx in order.split(config["batch_size"]):
            images = train_x[idx]
            if augment:
                flip = torch.rand(len(idx), 1, 1, 1, generator=rng) < 0.5
                brightness = 0.85 + 0.3 * torch.rand(len(idx), 1, 1, 1, generator=rng)
                images = (torch.where(flip, images.flip(-1), images) * brightness).clamp(0, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), train_y[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("Perte du classificateur non finie.")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        predictions = predict(model, val_x)
        accuracy = (predictions == val_y).float().mean().item()
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)),
                        "val_accuracy": accuracy})
        if accuracy > best:
            best = accuracy
            weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    with Path(output).open("xb") as stream:
        torch.save({"architecture": "leaf_cnn_v1", "classes": list(classes),
                    "image_size": config["image_size"], "state_dict": weights,
                    "seed": seed, "history": history}, stream)
    return history


def predict(model, images):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch).argmax(1) for batch in images.split(64)])


def scores(matrix):
    true_positive = np.diagonal(matrix, axis1=-2, axis2=-1)
    predicted, actual = matrix.sum(axis=-2), matrix.sum(axis=-1)
    precision = true_positive / np.maximum(predicted, 1)
    recall = true_positive / np.maximum(actual, 1)
    f1 = 2 * true_positive / np.maximum(predicted + actual, 1)
    return np.stack((true_positive.sum(axis=-1) / matrix.sum(axis=(-2, -1)),
                     precision.mean(-1), recall.mean(-1), f1.mean(-1)), axis=-1)


def summarize_predictions(target, predictions, groups, class_count, draws, seed=42):
    # Resample group IDs with the same draws across seeds and conditions.
    _, group_ids = np.unique(groups, return_inverse=True)
    predictions = np.asarray(predictions)
    group_count = int(group_ids.max()) + 1
    counts = np.zeros((len(predictions), group_count, class_count, class_count), dtype=np.int64)
    for i, pred in enumerate(predictions):
        np.add.at(counts[i], (group_ids, target, pred), 1)
    confusion = counts.sum(axis=1)
    point = scores(confusion)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        weights = np.bincount(rng.integers(group_count, size=group_count), minlength=group_count)
        boot.append(scores(np.einsum("sgij,g->sij", counts, weights)).mean(axis=0))
    interval = np.quantile(boot, [0.025, 0.975], axis=0)
    std = point.std(axis=0, ddof=1) if len(point) > 1 else np.zeros(point.shape[1])
    tp = np.diagonal(confusion, axis1=-2, axis2=-1)
    predicted = confusion.sum(axis=-2)
    actual = confusion.sum(axis=-1)
    per_class = {
        "precision": (tp / np.maximum(predicted, 1)).mean(axis=0).tolist(),
        "recall": (tp / np.maximum(actual, 1)).mean(axis=0).tolist(),
        "f1": (2 * tp / np.maximum(predicted + actual, 1)).mean(axis=0).tolist(),
        "support": actual[0].tolist(),
    }
    return {"mean": point.mean(axis=0).tolist(), "std": std.tolist(),
            "ci95_low": interval[0].tolist(), "ci95_high": interval[1].tolist(),
            "per_seed": point.tolist(), "confusion_per_seed": confusion.tolist(),
            "per_class_seed_mean": per_class}
