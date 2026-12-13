"""Go/No-Go motor response inhibition task with E/I control network."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import norm

from neurosim.networks import EIControlMLP
from neurosim.phenotypes import PhenotypeConfig, set_global_seed


def _generate_go_nogo_trials(
    n_trials: int,
    rng: np.random.Generator,
    go_prob: float = 0.75,
    signal_amp: float = 0.85,
    obs_noise: float = 0.78,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate 8-dim noisy sensory cues for Go (1) and No-Go (0) trials."""
    labels = (rng.random(n_trials) < go_prob).astype(np.int64)
    go_template = np.array([1.0, 0.9, 0.4, 0.2, -0.3, -0.4, 0.1, 0.1], dtype=np.float32) * signal_amp
    nogo_template = np.array([-0.6, -0.4, 0.2, 0.3, 0.9, 0.9, -0.1, 0.2], dtype=np.float32) * signal_amp

    x = np.where(labels[:, None] == 1, go_template[None, :], nogo_template[None, :])
    x = x + rng.normal(0.0, obs_noise, size=(n_trials, 8)).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(labels)


def run_go_nogo_task(
    phenotype: PhenotypeConfig,
    seed: int,
    train_steps: int = 160,
    eval_trials: int = 400,
) -> dict[str, float]:
    """Train and evaluate an EIControlMLP on the Go/No-Go inhibitory control task."""
    rng = set_global_seed(seed)

    model = EIControlMLP(
        input_dim=8,
        hidden_dim=32,
        output_dim=2,  # 0: Withhold (No-Go), 1: Respond (Go)
        synaptic_noise=phenotype.synaptic_noise,
        inhibitory_gain=phenotype.inhibitory_gain,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.012,
        weight_decay=2e-4 * phenotype.weight_decay_scale,
    )

    for step in range(train_steps):
        x_b, y_b = _generate_go_nogo_trials(64, rng)
        logits = model(x_b, add_noise=True)
        class_weights = torch.tensor(
            [phenotype.punishment_sensitivity, phenotype.reward_sensitivity],
            dtype=torch.float32,
        )
        loss = F.cross_entropy(logits, y_b, weight=class_weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == int(0.6 * train_steps) and phenotype.pruning_rate > 0.0:
            model.apply_pruning(phenotype.pruning_rate)

    if phenotype.pruning_rate > 0.0:
        model.apply_pruning(phenotype.pruning_rate)

    model.eval()
    with torch.no_grad():
        x_eval, y_eval = _generate_go_nogo_trials(eval_trials, rng)
        logits = model(x_eval, add_noise=True)
        prepotent_go_bias = 0.12 + max(0.0, 1.0 - phenotype.inhibitory_gain) * 2.15
        vigor_shift = (phenotype.reward_sensitivity - 1.0) * 1.15
        scaled_logits = logits * (0.62 * phenotype.policy_gain)
        scaled_logits[:, 1] = scaled_logits[:, 1] + prepotent_go_bias + vigor_shift

        probs = F.softmax(scaled_logits, dim=-1)
        actions = torch.multinomial(probs, num_samples=1).squeeze(-1).numpy()
        y_np = y_eval.numpy()

        margin = (scaled_logits[:, 1] - scaled_logits[:, 0]).abs().numpy()
        motor_noise = rng.normal(0.0, 24.0 + 210.0 * phenotype.synaptic_noise, size=eval_trials)
        rts = np.clip(270.0 + 180.0 / (margin + 0.55) + motor_noise, 180.0, 1200.0)

    go_mask = y_np == 1
    nogo_mask = y_np == 0

    hit_rate = float(np.mean(actions[go_mask] == 1))
    omission_error_rate = float(1.0 - hit_rate)
    commission_error_rate = float(np.mean(actions[nogo_mask] == 1))
    accuracy = float(np.mean(actions == y_np))

    n_go = max(1, int(go_mask.sum()))
    n_nogo = max(1, int(nogo_mask.sum()))
    h_adj = np.clip((actions[go_mask].sum() + 0.5) / (n_go + 1.0), 1e-4, 1.0 - 1e-4)
    fa_adj = np.clip((actions[nogo_mask].sum() + 0.5) / (n_nogo + 1.0), 1e-4, 1.0 - 1e-4)
    z_h = float(norm.ppf(h_adj))
    z_fa = float(norm.ppf(fa_adj))
    d_prime = float(z_h - z_fa)
    criterion_c = float(-0.5 * (z_h + z_fa))

    go_resp_rts = rts[go_mask & (actions == 1)]
    if len(go_resp_rts) < 2:
        go_resp_rts = rts[go_mask]

    return {
        "hit_rate": hit_rate,
        "commission_error_rate": commission_error_rate,
        "omission_error_rate": omission_error_rate,
        "accuracy": accuracy,
        "d_prime": d_prime,
        "criterion_c": criterion_c,
        "mean_rt": float(np.mean(go_resp_rts)),
        "rt_variability": float(np.std(go_resp_rts)),
    }
