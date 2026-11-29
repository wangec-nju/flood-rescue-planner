"""Frozen structure-study model definitions. All neural outputs are raw logits.

Inputs are four optical DN channels followed by SAR DN, divided by 255.
No normalization layers, dropout, augmentation or class reweighting are used.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

MODEL_NAMES = ("lgb_small", "lgb_large", "pixel_mlp_small", "pixel_mlp_wide",
               "local_cnn", "unet_early", "unet_splitstem")
NN_NAMES = MODEL_NAMES[2:]


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())


class TinyUNet(nn.Module):
    """Two max-pool levels, bilinear upsampling and concatenated encoder skips."""
    def __init__(self, dual: bool = False, seed: int = 20261128):
        super().__init__()
        self.dual = dual
        if dual:
            self.optical = block(4, 4)
            self.sar = block(1, 4)
        else:
            self.stem = block(5, 8)
        # Paired ablation: stem connectivity must not shift downstream RNG draws.
        torch.manual_seed(seed + 1000003)
        self.down1 = block(8, 16)
        self.down2 = block(16, 32)
        self.up1 = block(32 + 16, 16)
        self.up0 = block(16 + 8, 8)
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = torch.cat((self.optical(x[:, :4]), self.sar(x[:, 4:5])), 1) if self.dual else self.stem(x)
        s1 = self.down1(F.max_pool2d(s0, 2))
        z = self.down2(F.max_pool2d(s1, 2))
        z = self.up1(torch.cat((F.interpolate(z, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1), 1))
        z = self.up0(torch.cat((F.interpolate(z, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0), 1))
        return self.head(z)


def make_model(name: str, seed: int, threads: int = 4):
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model: {name}")
    if name.startswith("lgb_"):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=100,
                              num_leaves=15 if name == "lgb_small" else 63,
                              learning_rate=0.05, min_child_samples=100,
                              max_depth=-1, random_state=seed, n_jobs=threads,
                              deterministic=True, force_col_wise=True, verbosity=-1)
    torch.manual_seed(seed)
    if name.startswith("pixel_mlp_"):
        width = 52 if name == "pixel_mlp_small" else 176
        return nn.Sequential(nn.Conv2d(5, width, 1), nn.ReLU(),
                             nn.Conv2d(width, width, 1), nn.ReLU(),
                             nn.Conv2d(width, 1, 1))
    if name == "local_cnn":
        return nn.Sequential(block(5, 16), nn.Conv2d(16, 1, 1))
    return TinyUNet(dual=name == "unet_splitstem", seed=seed)


def model_description(name: str, seed: int = 20261128) -> dict:
    model = make_model(name, seed)
    neural = name in NN_NAMES
    rf = {"pixel_mlp_small": "1x1", "pixel_mlp_wide": "1x1", "local_cnn": "5x5",
          "unet_early": "phase-dependent, at most 52x52; two 2x2 max pools and bilinear decoder",
          "unet_splitstem": "same as unet_early", "lgb_small": "1 pixel", "lgb_large": "1 pixel"}[name]
    return {"name": name, "trainable_parameters": sum(p.numel() for p in model.parameters()) if neural else None,
            "receptive_field": rf, "output": "logits" if neural else "positive-class probability",
            "tree_configuration": model.get_params() if not neural else None}
