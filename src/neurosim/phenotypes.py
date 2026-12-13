"""Phenotype parameterizations and reproducibility utilities."""

from __future__ import annotations

import random
from dataclasses import dataclass, fields

import numpy as np
import torch


@dataclass(frozen=True)
class PhenotypeConfig:
    """Biologically grounded neurocomputational phenotype parameters."""

    name: str
    label: str
    color: str
    reward_sensitivity: float
    punishment_sensitivity: float
    lr_pos_scale: float
    lr_neg_scale: float
    discount_factor: float
    policy_gain: float
    synaptic_noise: float
    inhibitory_gain: float
    wm_leak: float
    pruning_rate: float
    salience_noise: float
    risk_aversion: float
    threat_bias: float
    weight_decay_scale: float


PHENOTYPES: dict[str, PhenotypeConfig] = {
    "control": PhenotypeConfig(
        name="control",
        label="Healthy Control",
        color="#2B5C8F",
        reward_sensitivity=1.00,
        punishment_sensitivity=1.00,
        lr_pos_scale=1.00,
        lr_neg_scale=1.00,
        discount_factor=0.95,
        policy_gain=1.00,
        synaptic_noise=0.02,
        inhibitory_gain=1.00,
        wm_leak=0.00,
        pruning_rate=0.00,
        salience_noise=0.00,
        risk_aversion=0.00,
        threat_bias=1.00,
        weight_decay_scale=1.00,
    ),
    "depression": PhenotypeConfig(
        name="depression",
        label="MDD (Depression)",
        color="#6C5B7B",
        reward_sensitivity=0.55,
        punishment_sensitivity=1.45,
        lr_pos_scale=0.60,
        lr_neg_scale=1.35,
        discount_factor=0.88,
        policy_gain=0.75,
        synaptic_noise=0.04,
        inhibitory_gain=1.15,
        wm_leak=0.06,
        pruning_rate=0.08,
        salience_noise=0.02,
        risk_aversion=0.25,
        threat_bias=1.20,
        weight_decay_scale=2.20,
    ),
    "adhd": PhenotypeConfig(
        name="adhd",
        label="ADHD",
        color="#E07A5F",
        reward_sensitivity=1.05,
        punishment_sensitivity=0.75,
        lr_pos_scale=1.10,
        lr_neg_scale=0.80,
        discount_factor=0.72,
        policy_gain=0.50,
        synaptic_noise=0.09,
        inhibitory_gain=0.55,
        wm_leak=0.25,
        pruning_rate=0.05,
        salience_noise=0.08,
        risk_aversion=0.00,
        threat_bias=1.00,
        weight_decay_scale=1.00,
    ),
    "anxiety": PhenotypeConfig(
        name="anxiety",
        label="GAD (Anxiety)",
        color="#D4A017",
        reward_sensitivity=0.90,
        punishment_sensitivity=2.00,
        lr_pos_scale=0.85,
        lr_neg_scale=1.55,
        discount_factor=0.93,
        policy_gain=0.85,
        synaptic_noise=0.05,
        inhibitory_gain=1.30,
        wm_leak=0.04,
        pruning_rate=0.00,
        salience_noise=0.03,
        risk_aversion=0.65,
        threat_bias=1.65,
        weight_decay_scale=1.10,
    ),
    "schizophrenia": PhenotypeConfig(
        name="schizophrenia",
        label="Schizophrenia",
        color="#C0392B",
        reward_sensitivity=0.85,
        punishment_sensitivity=1.10,
        lr_pos_scale=1.15,
        lr_neg_scale=1.15,
        discount_factor=0.84,
        policy_gain=0.58,
        synaptic_noise=0.16,
        inhibitory_gain=0.45,
        wm_leak=0.20,
        pruning_rate=0.35,
        salience_noise=0.35,
        risk_aversion=0.15,
        threat_bias=1.25,
        weight_decay_scale=1.50,
    ),
}

PHENOTYPE_ORDER: tuple[str, ...] = (
    "control",
    "depression",
    "adhd",
    "anxiety",
    "schizophrenia",
)

DISORDER_NAMES: tuple[str, ...] = (
    "depression",
    "adhd",
    "anxiety",
    "schizophrenia",
)

NUMERIC_PARAM_FIELDS: tuple[str, ...] = (
    "reward_sensitivity",
    "punishment_sensitivity",
    "lr_pos_scale",
    "lr_neg_scale",
    "discount_factor",
    "policy_gain",
    "synaptic_noise",
    "inhibitory_gain",
    "wm_leak",
    "pruning_rate",
    "salience_noise",
    "risk_aversion",
    "threat_bias",
    "weight_decay_scale",
)

_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "reward_sensitivity": (0.15, 2.00),
    "punishment_sensitivity": (0.20, 3.00),
    "lr_pos_scale": (0.15, 2.00),
    "lr_neg_scale": (0.20, 2.50),
    "discount_factor": (0.45, 0.99),
    "policy_gain": (0.20, 2.00),
    "synaptic_noise": (0.00, 0.35),
    "inhibitory_gain": (0.15, 2.00),
    "wm_leak": (0.00, 0.55),
    "pruning_rate": (0.00, 0.70),
    "salience_noise": (0.00, 0.65),
    "risk_aversion": (0.00, 1.50),
    "threat_bias": (0.50, 2.50),
    "weight_decay_scale": (0.50, 4.00),
}


def interpolate_phenotype(disorder_name: str, severity: float) -> PhenotypeConfig:
    """Interpolate smoothly from Healthy Control (0.0) to disorder_name (1.0) and beyond."""
    if disorder_name not in PHENOTYPES:
        raise ValueError(f"Unknown phenotype '{disorder_name}'.")
    if severity < 0.0:
        raise ValueError("severity must be >= 0.0")

    base = PHENOTYPES["control"]
    target = PHENOTYPES[disorder_name]

    values: dict[str, object] = {
        "name": f"{disorder_name}_s{severity:.2f}",
        "label": f"{target.label} (s={severity:.2f})",
        "color": target.color,
    }
    for f in fields(PhenotypeConfig):
        if f.name in ("name", "label", "color"):
            continue
        v0 = float(getattr(base, f.name))
        v1 = float(getattr(target, f.name))
        val = v0 + severity * (v1 - v0)
        lo, hi = _PARAM_BOUNDS[f.name]
        values[f.name] = float(np.clip(val, lo, hi))

    return PhenotypeConfig(**values)  # type: ignore[arg-type]


def set_global_seed(seed: int) -> np.random.Generator:
    """Seed Python, NumPy, and PyTorch deterministically and return a Generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)
