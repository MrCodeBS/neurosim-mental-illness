"""Intertemporal delay discounting task with neural valuation and hyperbolic fit."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import curve_fit

from neurosim.phenotypes import PhenotypeConfig, set_global_seed

DELAYS = np.array([1.0, 3.0, 7.0, 15.0, 30.0], dtype=np.float32)
LARGE_REWARD = 10.0


class _TemporalValueNet(nn.Module):
    """Neural valuation network encoding reward magnitude and delay horizon."""

    def __init__(self, synaptic_noise: float = 0.02) -> None:
        super().__init__()
        self.synaptic_noise = float(synaptic_noise)
        self.fc1 = nn.Linear(2, 24)
        self.fc2 = nn.Linear(24, 1)

    def forward(self, x: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        if add_noise and self.synaptic_noise > 0.0:
            h = h + torch.randn_like(h) * (0.4 * self.synaptic_noise)
        return self.fc2(h).squeeze(-1)


def _hyperbolic_fn(d: np.ndarray, k: float) -> np.ndarray:
    return LARGE_REWARD / (1.0 + k * d)


def run_delay_discounting_task(
    phenotype: PhenotypeConfig,
    seed: int,
    train_steps: int = 220,
) -> dict[str, object]:
    """Train a neural temporal-valuation network and estimate hyperbolic discounting k."""
    rng = set_global_seed(seed)

    net = _TemporalValueNet(synaptic_noise=phenotype.synaptic_noise)
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=0.02,
        weight_decay=1e-4 * phenotype.weight_decay_scale,
    )

    # Effective per-unit-delay discount factor
    gamma_eff = float(np.clip(phenotype.discount_factor, 0.50, 0.99))

    # Train net to predict subjective discounted value V(r, d)
    # Map delay steps smoothly onto neural discounting horizon (d / 4.0)
    for _ in range(train_steps):
        r_batch = rng.uniform(0.5, 10.5, size=64).astype(np.float32)
        d_batch = rng.choice(np.array([0.0, 1.0, 3.0, 7.0, 15.0, 30.0], dtype=np.float32), size=64)

        eff_d = d_batch / 4.0
        # Subjective value combines reward sensitivity, exponential neural discount,
        # and uncertainty/risk penalty over waiting duration
        target_np = (
            phenotype.reward_sensitivity * r_batch * (gamma_eff ** eff_d)
            - phenotype.risk_aversion * 0.25 * np.sqrt(d_batch)
        ).astype(np.float32)

        inp = torch.from_numpy(
            np.stack([r_batch / 10.0, d_batch / 30.0], axis=1)
        )
        pred = net(inp, add_noise=True)
        loss = F.mse_loss(pred, torch.from_numpy(target_np))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    net.eval()
    ss_grid = np.linspace(0.5, 9.8, 40, dtype=np.float32)
    indifference_points = []
    ll_choices_all = []

    beta_choice = 2.4 * phenotype.policy_gain

    with torch.no_grad():
        for d_val in DELAYS:
            ll_inp = torch.tensor([[LARGE_REWARD / 10.0, d_val / 30.0]], dtype=torch.float32)
            # Average multiple noisy forward passes per option to reflect choice consistency
            v_ll = float(torch.mean(net(ll_inp.repeat(12, 1), add_noise=True)).item())

            p_ll_curve = []
            for r_ss in ss_grid:
                ss_inp = torch.tensor([[r_ss / 10.0, 0.0]], dtype=torch.float32)
                v_ss = float(torch.mean(net(ss_inp.repeat(12, 1), add_noise=True)).item())
                diff = beta_choice * (v_ll - v_ss)
                p_ll = float(1.0 / (1.0 + np.exp(-np.clip(diff, -20.0, 20.0))))
                p_ll_curve.append(p_ll)
                ll_choices_all.append(1.0 if rng.random() < p_ll else 0.0)

            p_arr = np.array(p_ll_curve)
            # Indifference point: immediate reward where P(LL) crosses 0.5
            idx = int(np.argmin(np.abs(p_arr - 0.5)))
            ip = float(ss_grid[idx])
            indifference_points.append(ip)

    ip_arr = np.array(indifference_points, dtype=np.float64)
    # Normalized Area Under the Curve (Myerson et al., 2001)
    norm_delays = DELAYS / float(DELAYS[-1])
    norm_ips = np.clip(ip_arr / LARGE_REWARD, 0.0, 1.0)
    # Prepend (0, 1.0) for full normalized AUC
    x_auc = np.concatenate([[0.0], norm_delays])
    y_auc = np.concatenate([[1.0], norm_ips])
    auc = float(np.trapezoid(y_auc, x_auc))

    try:
        popt, _ = curve_fit(
            _hyperbolic_fn,
            DELAYS.astype(np.float64),
            ip_arr,
            p0=[0.08],
            bounds=([1e-4], [5.0]),
            maxfev=2000,
        )
        k_val = float(popt[0])
    except Exception:
        k_val = 0.08

    return {
        "auc": auc,
        "hyperbolic_k": k_val,
        "log_k": float(np.log10(max(k_val, 1e-4))),
        "impulsive_choice_ratio": float(1.0 - np.mean(ll_choices_all)),
        "indifference_points": ip_arr,
    }
