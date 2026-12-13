"""ANN weight-distribution, spectral geometry, and counterfactual perturbation analyses."""

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.stats import kurtosis, skew

from neurosim.networks import EIWorkingMemoryRNN
from neurosim.phenotypes import set_global_seed
from neurosim.tasks.stroop_wm import evaluate_nback_rnn


def _participation_ratio(states: np.ndarray) -> float:
    """Effective dimensionality of hidden representations: (sum lambda_i)^2 / sum(lambda_i^2)."""
    centered = states - np.mean(states, axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.clip(eigvals, 0.0, None)
    s1 = float(np.sum(eigvals))
    s2 = float(np.sum(eigvals ** 2))
    if s2 <= 1e-12:
        return 1.0
    return float((s1 ** 2) / s2)


def analyze_rnn_weights_and_states(
    model: EIWorkingMemoryRNN,
    hidden_by_load: dict[int, np.ndarray],
) -> tuple[dict[str, float], np.ndarray]:
    """Compute weight-distribution statistics, spectral radius, and state geometry."""
    with torch.no_grad():
        w_eff = model.w_rec.effective_weight().detach().cpu().numpy()
        signs = model.w_rec.signs.detach().cpu().numpy()

    flat_w = w_eff.flatten()
    nonzero_w = flat_w[np.abs(flat_w) > 1e-4]
    if len(nonzero_w) < 4:
        nonzero_w = flat_w

    w_exc = w_eff[:, signs > 0]
    w_inh = w_eff[:, signs < 0]
    ei_norm_ratio = float(
        np.linalg.norm(w_exc, ord="fro") / (np.linalg.norm(w_inh, ord="fro") + 1e-8)
    )

    eigvals = np.linalg.eigvals(w_eff)
    spectral_radius = float(np.max(np.abs(eigvals)))

    pr_1 = _participation_ratio(hidden_by_load[1])
    pr_2 = _participation_ratio(hidden_by_load[2])
    pr_3 = _participation_ratio(hidden_by_load[3])

    # Hidden-state signal-to-noise ratio across loads (between-load centroid var / within-load var)
    means = [np.mean(hidden_by_load[n], axis=0) for n in (1, 2, 3)]
    global_mean = np.mean(means, axis=0)
    between_var = float(np.mean([np.sum((m - global_mean) ** 2) for m in means]))
    within_var = float(
        np.mean([np.mean(np.sum((hidden_by_load[n] - means[idx]) ** 2, axis=1)) for idx, n in enumerate((1, 2, 3))])
    )
    hidden_snr = float(between_var / (within_var + 1e-8))

    metrics = {
        "weight_mean": float(np.mean(flat_w)),
        "weight_std": float(np.std(flat_w)),
        "weight_kurtosis": float(kurtosis(nonzero_w, fisher=True)),
        "weight_skewness": float(skew(nonzero_w)),
        "weight_sparsity": float(np.mean(np.abs(flat_w) < 1e-3)),
        "ei_norm_ratio": ei_norm_ratio,
        "spectral_radius": spectral_radius,
        "participation_ratio_1back": pr_1,
        "participation_ratio_2back": pr_2,
        "participation_ratio_3back": pr_3,
        "hidden_snr": hidden_snr,
    }
    return metrics, flat_w


def run_counterfactual_weight_perturbations(
    healthy_models: list[EIWorkingMemoryRNN],
    seed_offset: int = 9000,
) -> list[dict[str, object]]:
    """Apply post-hoc weight-only perturbations to trained healthy control RNNs."""
    perturbation_grid: list[tuple[str, str, list[float]]] = [
        ("Synaptic Pruning", "pruning_rate", [0.0, 0.15, 0.30, 0.45, 0.60]),
        ("Inhibitory Deficit", "inhibitory_gain", [1.0, 0.75, 0.50, 0.30, 0.15]),
        ("Excitatory Attenuation", "excitatory_gain", [1.0, 0.85, 0.70, 0.55, 0.40]),
        ("Weight Corruption", "weight_noise_std", [0.0, 0.04, 0.08, 0.14, 0.22]),
    ]

    records: list[dict[str, object]] = []
    for m_idx, base_model in enumerate(healthy_models):
        for p_label, p_kind, levels in perturbation_grid:
            for level in levels:
                rng = set_global_seed(seed_offset + m_idx * 100)
                perturbed = copy.deepcopy(base_model)
                w_noise = 0.0
                if p_kind == "pruning_rate":
                    perturbed.apply_pruning(level)
                elif p_kind == "inhibitory_gain":
                    perturbed.set_inhibitory_gain(level)
                elif p_kind == "excitatory_gain":
                    perturbed.set_excitatory_gain(level)
                elif p_kind == "weight_noise_std":
                    w_noise = float(level)

                nback_metrics, _ = evaluate_nback_rnn(
                    perturbed, rng=rng, batch_size=96, weight_noise_std=w_noise
                )
                records.append(
                    {
                        "model_seed_idx": m_idx,
                        "perturbation": p_label,
                        "param_kind": p_kind,
                        "level": float(level),
                        "nback_1_acc": nback_metrics["nback_1_acc"],
                        "nback_2_acc": nback_metrics["nback_2_acc"],
                        "nback_3_acc": nback_metrics["nback_3_acc"],
                    }
                )
    return records
