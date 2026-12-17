"""Train one probe, select the checkpoint on validation data, evaluate on test."""
import copy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from .models import make_probe
from .reporting import save_results
from .keys import relationship, weighted_accuracy


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(features, targets, config, device, shuffle=False):
    params = config["probe"]
    offset = int(params.get("label_offset", 0))
    classes = int(params["num_classes"])
    labels = targets.long() - offset
    if labels.numel() == 0:
        raise ValueError("Cannot train or evaluate on an empty split.")
    if labels.min().item() < 0 or labels.max().item() >= classes:
        raise ValueError(
            f"Target range {targets.min().item()}–{targets.max().item()} exceeds "
            f"configured class range {offset}–{offset + classes - 1}."
        )
    return DataLoader(
        TensorDataset(features, labels),
        batch_size=int(params["batch_size"]), shuffle=shuffle,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(int(config["seed"])),
    )


def run_epoch(probe, loader, device, criterion, title, optimizer=None, collect=False):
    training = optimizer is not None
    probe.train(training)
    total_loss, correct, total = 0.0, 0, 0
    predictions, targets = [], []
    progress = tqdm(loader, desc=title, leave=False)

    for features, labels in progress:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = probe(features)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        pred = logits.argmax(dim=1)
        count = labels.numel()
        total_loss += loss.item() * count
        correct += (pred == labels).sum().item()
        total += count
        progress.set_postfix(loss=f"{total_loss / total:.4f}", acc=f"{correct / total:.2%}")
        if collect:
            predictions.append(pred.detach().cpu())
            targets.append(labels.detach().cpu())
    result = {"loss": total_loss / total, "accuracy": correct / total}
    if collect:
        result.update(predictions=torch.cat(predictions).numpy(), labels=torch.cat(targets).numpy())
    return result


def train_probe(mode, splits, config, device, output_dir, run_metadata):
    params = config["probe"]
    epochs = int(params["epochs"])
    if epochs < 1:
        raise ValueError("probe.epochs must be positive")
    set_seed(int(config["seed"]))
    probe = make_probe(mode, config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        probe.parameters(), lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    standardizer = None
    if bool(params.get("standardize", True)):
        train_features = splits["train"][0]
        mean = train_features.mean(dim=0)
        scale = train_features.std(dim=0, unbiased=False)
        scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
        standardizer = {"mean": mean.cpu(), "scale": scale.cpu()}
        splits = {name: ((features - mean) / scale, labels)
                  for name, (features, labels) in splits.items()}
    symmetric = bool(config["metrics"]["allow_descending_fifths"])
    loaders = {
        name: make_loader(features, labels, config, device, shuffle=name == "train")
        for name, (features, labels) in splits.items()
    }
    history = []
    best = (-1.0, -1.0, -float("inf"))
    best_state = None
    best_epoch = None

    for epoch in range(1, epochs + 1):
        train = run_epoch(probe, loaders["train"], device, criterion,
                          f"{mode} {epoch}/{epochs} train", optimizer=optimizer)
        valid = run_epoch(probe, loaders["valid"], device, criterion,
                          f"{mode} {epoch}/{epochs} valid", collect=True)
        valid_weighted = weighted_accuracy(valid["labels"], valid["predictions"], symmetric)
        row = {"epoch": epoch, "train_loss": train["loss"], "train_accuracy": train["accuracy"],
               "valid_loss": valid["loss"], "valid_accuracy": valid["accuracy"],
               "valid_weighted_key_accuracy": valid_weighted}
        history.append(row)
        print(f"[{mode}] {epoch:02d}/{epochs} | train loss {train['loss']:.4f}, "
              f"acc {train['accuracy']:.2%} | valid loss {valid['loss']:.4f}, "
              f"acc {valid['accuracy']:.2%}, weighted {valid_weighted:.2%}")

        score = (valid_weighted, valid["accuracy"], -valid["loss"])
        if score > best:
            best = score
            best_state = {key: value.detach().cpu().clone()
                          for key, value in probe.state_dict().items()}
            best_epoch = epoch

    # The test split is not used for checkpoint selection.
    probe.load_state_dict(best_state)
    results = run_epoch(probe, loaders["test"], device, criterion,
                        f"{mode} test", collect=True)
    metadata = {
        **copy.deepcopy(run_metadata),
        "feature_mode": mode,
        "input_dim": probe.probe[0].in_features,
        "hidden_dim": int(params["hidden_dim"]),
        "dropout": float(params.get("dropout", 0.2)),
        "num_classes": int(params["num_classes"]),
        "label_offset": int(params.get("label_offset", 0)),
        "best_epoch": best_epoch,
        "best_valid_accuracy": best[1],
        "best_valid_weighted_key_accuracy": best[0],
        "best_valid_loss": -best[2],
        "allow_descending_fifths": symmetric,
        "standardize": standardizer is not None,
        "split_sizes": {name: len(ds.dataset) for name, ds in loaders.items()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "probe_state_dict": best_state,
        "feature_standardizer": standardizer,
        "metadata": metadata,
    }, output_dir / "probe_best.pt")
    metrics = save_results(output_dir, history, results, metadata,
                           int(params.get("label_offset", 0)), int(params["num_classes"]))
    import csv
    names = metadata["class_names"]
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["track", "true_key", "predicted_key", "correct", "relation", "weighted_score"])
        for track, truth, pred in zip(metadata["test_tracks"], results["labels"], results["predictions"]):
            relation, score = relationship(truth, pred, symmetric)
            writer.writerow([track, names[int(truth)], names[int(pred)], int(truth == pred), relation, score])
    print(f"[{mode}] test accuracy: {metrics['test_accuracy']:.2%}, "
          f"weighted key score: {metrics['test_weighted_key_accuracy']:.2%} | Saved to {output_dir}")
    return metrics
