"""Search-only neural primitives. Frozen architectures are imported, never edited."""
from __future__ import annotations
import math
import torch
from torch.nn import functional as F
from structure_models import make_model as _make_model

ARCHITECTURES = ("pixel_mlp_wide", "local_cnn", "unet_early")


def make_model(architecture, seed):
    if architecture not in ARCHITECTURES:
        raise ValueError("unregistered search architecture")
    return _make_model(architecture, seed)


def active_loss(logits, targets, recipe):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    kind = recipe["loss"]
    if kind == "focal":
        return ((1 - torch.exp(-bce)).pow(recipe.get("gamma", 2)) * bce).mean()
    if kind == "weighted_bce":
        weights = torch.where(targets == 0, float(recipe["negative_weight"]), 1.)
        return (weights * bce).sum() / weights.sum()
    if kind != "bce":
        raise ValueError("unknown loss")
    return bce.mean()


def learning_rate(recipe, cycle_epoch, settings):
    """One-based cycle epoch; continuation restarts this declared 64-epoch cycle."""
    peak = recipe["peak_lr"]
    if not 1 <= cycle_epoch <= settings["epochs"]:
        raise ValueError("cycle epoch out of range")
    if recipe["schedule"] == "constant":
        return peak
    if recipe["schedule"] != "warmup_cosine":
        raise ValueError("unknown schedule")
    warmup = settings["warmup_epochs"]
    if cycle_epoch <= warmup:
        return peak * cycle_epoch / warmup
    # epoch warmup+1 starts at peak, final epoch reaches min_lr exactly.
    progress = (cycle_epoch - warmup - 1) / (settings["epochs"] - warmup - 1)
    return settings["min_lr"] + (peak - settings["min_lr"]) * (1 + math.cos(math.pi * progress)) / 2


def supervised_logits(model, architecture, x, indices):
    core = x[:, :, 32:96, 32:96].flatten(2)
    if architecture == "pixel_mlp_wide":
        points = core.gather(2, indices[:, None, :].expand(-1, 5, -1))
        return model(points.unsqueeze(2))[:, 0, 0, :]
    return model(x)[:, 0, 32:96, 32:96].flatten(1).gather(1, indices)


def checked_step(model, optimizer, logits, targets, recipe):
    loss = active_loss(logits, targets, recipe)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError("nonfinite training gradient")
    optimizer.step()
    return float(loss.detach())
