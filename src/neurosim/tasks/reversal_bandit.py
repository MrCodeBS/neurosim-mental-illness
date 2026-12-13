"""Probabilistic reversal learning 2-armed bandit with neural Q-value network."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosim.phenotypes import PhenotypeConfig, set_global_seed


class _BanditQNet(nn.Module):
    """Compact neural Q-value approximator with synaptic noise."""

    def __init__(self, synaptic_noise: float = 0.02) -> None:
        super().__init__()
        self.synaptic_noise = float(synaptic_noise)
        self.fc1 = nn.Linear(3, 16)
        self.fc2 = nn.Linear(16, 2)

    def forward(self, context: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
        h = torch.tanh(self.fc1(context))
        if add_noise and self.synaptic_noise > 0.0:
            h = h + torch.randn_like(h) * self.synaptic_noise
        return self.fc2(h)


def run_reversal_bandit_task(
    phenotype: PhenotypeConfig,
    seed: int,
    n_trials: int = 240,
    block_len: int = 60,
) -> dict[str, object]:
    """Simulate a 2-armed probabilistic reversal bandit (80%/20%) with asymmetric RPE."""
    rng = set_global_seed(seed)

    q_net = _BanditQNet(synaptic_noise=phenotype.synaptic_noise)
    base_lr = 0.055
    optimizer = torch.optim.SGD(
        q_net.parameters(),
        lr=base_lr,
        weight_decay=5e-4 * phenotype.weight_decay_scale,
    )

    prev_action = -1
    prev_reward = 0.0
    action_counts = np.zeros(2, dtype=np.float32)

    optimal_choices = np.zeros(n_trials, dtype=np.float32)
    rewards = np.zeros(n_trials, dtype=np.float32)
    entropies = np.zeros(n_trials, dtype=np.float32)

    win_stay_opportunities = 0
    win_stay_count = 0
    lose_shift_opportunities = 0
    lose_shift_count = 0

    post_rev_correct = []
    perseverative_errors = 0
    perseverative_opportunities = 0
    trials_to_criterion_list: list[int] = []

    current_block_streak = 0
    criterion_reached_in_block = False
    beta_eff = 2.6 * phenotype.policy_gain

    for t in range(n_trials):
        block_idx = t // block_len
        trial_in_block = t % block_len
        if trial_in_block == 0:
            current_block_streak = 0
            criterion_reached_in_block = False

        optimal_arm = block_idx % 2
        probs_arm = [0.80, 0.20] if optimal_arm == 0 else [0.20, 0.80]

        ctx = torch.tensor(
            [[
                1.0,
                0.15 if prev_action == 0 else (-0.15 if prev_action == 1 else 0.0),
                0.10 * prev_reward,
            ]],
            dtype=torch.float32,
        )

        with torch.no_grad():
            q_vals = q_net(ctx, add_noise=True).squeeze(0).numpy()

        uncertainty = 1.0 / np.sqrt(action_counts + 1.0)
        effective_q = q_vals - phenotype.risk_aversion * 0.45 * uncertainty
        logits = beta_eff * effective_q
        logits = logits - np.max(logits)
        exp_l = np.exp(logits)
        pi = exp_l / np.sum(exp_l)

        entropies[t] = float(-np.sum(pi * np.log(np.clip(pi, 1e-8, 1.0))))
        action = int(rng.choice(2, p=pi))
        is_optimal = float(action == optimal_arm)
        optimal_choices[t] = is_optimal

        win = rng.random() < probs_arm[action]
        obj_reward = 1.0 if win else -1.0
        rewards[t] = obj_reward

        if t > 0:
            if prev_reward > 0:
                win_stay_opportunities += 1
                if action == prev_action:
                    win_stay_count += 1
            else:
                lose_shift_opportunities += 1
                if action != prev_action:
                    lose_shift_count += 1

        if block_idx >= 1 and trial_in_block < 15:
            post_rev_correct.append(is_optimal)
            if action != optimal_arm:
                perseverative_errors += 1
            perseverative_opportunities += 1

        if is_optimal > 0.5:
            current_block_streak += 1
            if not criterion_reached_in_block and current_block_streak >= 5:
                trials_to_criterion_list.append(trial_in_block + 1)
                criterion_reached_in_block = True
        else:
            current_block_streak = 0

        if obj_reward > 0:
            subj_r = obj_reward * phenotype.reward_sensitivity
        else:
            subj_r = obj_reward * phenotype.punishment_sensitivity

        salience_jit = float(rng.normal(0.0, phenotype.salience_noise * 1.4))
        subj_target = subj_r + salience_jit

        q_pred_all = q_net(ctx, add_noise=True)
        q_pred = q_pred_all[0, action]
        rpe = float(subj_target - q_pred.item())
        lr_scale = phenotype.lr_pos_scale if rpe >= 0.0 else phenotype.lr_neg_scale
        if block_idx >= 1 and trial_in_block < 15 and rpe < 0.0:
            lr_scale *= float(np.clip(phenotype.inhibitory_gain, 0.35, 1.35))
        for g in optimizer.param_groups:
            g["lr"] = base_lr * lr_scale
        loss = F.mse_loss(q_pred, torch.tensor(subj_target, dtype=torch.float32))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        action_counts[action] += 1.0
        prev_action = action
        prev_reward = obj_reward

    n_blocks = n_trials // block_len
    while len(trials_to_criterion_list) < n_blocks:
        trials_to_criterion_list.append(block_len)

    return {
        "cumulative_reward": float(np.sum(rewards)),
        "optimal_choice_rate": float(np.mean(optimal_choices)),
        "post_reversal_accuracy": float(np.mean(post_rev_correct)) if post_rev_correct else 0.0,
        "trials_to_criterion": float(np.mean(trials_to_criterion_list)),
        "win_stay_rate": float(win_stay_count / max(1, win_stay_opportunities)),
        "lose_shift_rate": float(lose_shift_count / max(1, lose_shift_opportunities)),
        "perseverative_error_rate": float(
            perseverative_errors / max(1, perseverative_opportunities)
        ),
        "policy_entropy": float(np.mean(entropies)),
        "optimal_choice_curve": optimal_choices,
    }
