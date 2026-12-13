"""Study 3: Iowa Gambling Task (IGT), Wisconsin Card Sorting Test (WCST), and RNN Scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosim.networks import EIWorkingMemoryRNN
from neurosim.phenotypes import PHENOTYPE_ORDER, PHENOTYPES, PhenotypeConfig, set_global_seed
from neurosim.tasks.stroop_wm import N_SYMBOLS, generate_nback_batch
from neurosim.weight_analysis import analyze_rnn_weights_and_states


class _IGTQNet(nn.Module):
    def __init__(self, synaptic_noise: float = 0.02) -> None:
        super().__init__()
        self.synaptic_noise = float(synaptic_noise)
        self.fc1 = nn.Linear(2, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, ctx: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
        h = torch.tanh(self.fc1(ctx))
        if add_noise and self.synaptic_noise > 0.0:
            h = h + torch.randn_like(h) * self.synaptic_noise
        return self.fc2(h)


def run_igt_task(
    phenotype: PhenotypeConfig,
    seed: int,
    n_trials: int = 100,
) -> dict[str, float]:
    """Simulate the 4-deck Iowa Gambling Task (Decks A, B disadvantageous; C, D advantageous)."""
    rng = set_global_seed(seed)
    q_net = _IGTQNet(synaptic_noise=phenotype.synaptic_noise)
    base_lr = 0.085
    optimizer = torch.optim.SGD(
        q_net.parameters(),
        lr=base_lr,
        weight_decay=4e-4 * phenotype.weight_decay_scale,
    )

    # Classic Bechara et al. (1994) contingency table (scaled /100)
    # 0=A (Bad, freq loss), 1=B (Bad, rare large loss), 2=C (Good, freq small loss), 3=D (Good, rare small loss)
    gains = (1.0, 1.0, 0.5, 0.5)
    loss_probs = (0.50, 0.10, 0.50, 0.10)
    loss_mags = (2.5, 12.5, 0.5, 2.5)

    # Track per-deck outcome variance proxy for uncertainty/risk aversion
    deck_counts = np.zeros(4, dtype=np.float32)
    deck_loss_ema = np.zeros(4, dtype=np.float32)
    choices = np.zeros(n_trials, dtype=np.int64)
    net_earnings = 0.0
    beta_eff = 2.4 * phenotype.policy_gain

    for t in range(n_trials):
        ctx = torch.tensor([[1.0, float(t) / n_trials * 0.1]], dtype=torch.float32)
        with torch.no_grad():
            q_vals = q_net(ctx, add_noise=True).squeeze(0).numpy()

        # Steep discounting (adhd) weights immediate gain more heavily than rare large loss;
        # risk_aversion penalizes decks with high observed loss spikes
        immediate_bias = (1.0 - phenotype.discount_factor) * 1.45 * np.array([1.0, 1.0, 0.5, 0.5])
        eff_q = q_vals + immediate_bias - phenotype.risk_aversion * 0.35 * deck_loss_ema

        logits = beta_eff * eff_q
        logits = logits - np.max(logits)
        pi = np.exp(logits) / np.sum(np.exp(logits))
        deck = int(rng.choice(4, p=pi))
        choices[t] = deck

        gain = gains[deck]
        loss = loss_mags[deck] if (rng.random() < loss_probs[deck]) else 0.0
        net = gain - loss
        net_earnings += net

        # Update loss EMA (discounted by gamma on long-horizon awareness)
        deck_loss_ema[deck] = 0.80 * deck_loss_ema[deck] + 0.20 * loss

        # Subjective outcome: delayed catastrophic losses attenuated when discount_factor is steep
        eff_loss = loss * (0.45 + 0.55 * (phenotype.discount_factor ** 2))
        subj_net = gain * phenotype.reward_sensitivity - eff_loss * phenotype.punishment_sensitivity
        subj_net += float(rng.normal(0.0, phenotype.salience_noise * 1.2))

        q_pred_all = q_net(ctx, add_noise=True)
        q_pred = q_pred_all[0, deck]
        rpe = float(subj_net - q_pred.item())
        lr_scale = phenotype.lr_pos_scale if rpe >= 0.0 else phenotype.lr_neg_scale
        for g in optimizer.param_groups:
            g["lr"] = base_lr * lr_scale

        loss_fn = F.mse_loss(q_pred, torch.tensor(subj_net, dtype=torch.float32))
        optimizer.zero_grad()
        loss_fn.backward()
        optimizer.step()
        deck_counts[deck] += 1.0

    good_all = int(np.sum((choices == 2) | (choices == 3)))
    bad_all = n_trials - good_all
    late_choices = choices[60:]
    good_late = int(np.sum((late_choices == 2) | (late_choices == 3)))
    bad_late = len(late_choices) - good_late

    return {
        "igt_net_score": float(good_all - bad_all),
        "igt_advantageous_rate": float(good_all / n_trials),
        "igt_deck_b_rate": float(np.mean(choices == 1)),
        "igt_late_net_score": float(good_late - bad_late),
        "igt_total_earnings": float(net_earnings),
    }


def run_wcst_task(
    phenotype: PhenotypeConfig,
    seed: int,
    n_trials: int = 64,
    streak_to_shift: int = 8,
) -> dict[str, float]:
    """Simulate the Wisconsin Card Sorting Test (3 sorting rules, shift after 8 correct)."""
    rng = set_global_seed(seed)

    # Neural rule-salience vector over 3 dimensions: 0=Color, 1=Shape, 2=Number
    rule_weights = np.zeros(3, dtype=np.float64)
    active_rule = int(rng.integers(0, 3))
    prev_rule: int | None = None
    streak = 0
    categories = 0
    perseverative_errors = 0
    set_loss_errors = 0
    correct_count = 0

    beta_eff = 3.4 * phenotype.policy_gain
    lr_up = 0.55 * phenotype.lr_pos_scale
    lr_down = 1.95 * (float(np.clip(phenotype.inhibitory_gain, 0.25, 1.25)) ** 1.8)
    leak = float(np.clip(0.02 + 0.44 * phenotype.wm_leak, 0.02, 0.55))

    post_shift_flag = False

    for _ in range(n_trials):
        # Leaky working-memory retention of current rule salience
        rule_weights = (1.0 - leak) * rule_weights
        noisy_w = rule_weights + rng.normal(0.0, phenotype.synaptic_noise * 0.9, size=3)

        logits = beta_eff * noisy_w
        logits = logits - np.max(logits)
        pi = np.exp(logits) / np.sum(np.exp(logits))
        chosen_rule = int(rng.choice(3, p=pi))

        is_correct = chosen_rule == active_rule
        if is_correct:
            correct_count += 1
            streak += 1
            post_shift_flag = False
            # Positive feedback reinforces chosen rule
            r_subj = 1.0 * phenotype.reward_sensitivity + rng.normal(0.0, phenotype.salience_noise * 0.7)
            rule_weights[chosen_rule] = np.clip(rule_weights[chosen_rule] + lr_up * r_subj, -1.5, 1.5)
        else:
            # Standard clinical perseverative error: persisting in previously reinforced rule after shift
            if prev_rule is not None and chosen_rule == prev_rule and post_shift_flag:
                perseverative_errors += 1
            # Set-loss error: abandoning established rule mid-streak (streak >= 3)
            if streak >= 3:
                set_loss_errors += 1
            streak = 0

            # Informational negative feedback suppresses incorrect rule (impaired when inhibitory_gain is low)
            err_signal = 1.0 + rng.normal(0.0, phenotype.salience_noise * 0.7)
            rule_weights[chosen_rule] = np.clip(rule_weights[chosen_rule] - lr_down * err_signal, -1.5, 1.5)

        if streak >= streak_to_shift:
            categories += 1
            prev_rule = active_rule
            other_rules = [r for r in (0, 1, 2) if r != active_rule]
            active_rule = int(rng.choice(other_rules))
            streak = 0
            post_shift_flag = True

    return {
        "wcst_categories": float(categories),
        "wcst_perseverative_errors": float(perseverative_errors),
        "wcst_set_loss_errors": float(set_loss_errors),
        "wcst_accuracy": float(correct_count / n_trials),
    }


def _generate_4load_nback_batch(
    batch_size: int,
    n_back: int,
    rng: np.random.Generator,
    seq_len: int = 12,
    target_prob: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    seqs = rng.integers(0, N_SYMBOLS, size=(batch_size, seq_len))
    targets = np.zeros((batch_size, seq_len), dtype=np.int64)
    for b in range(batch_size):
        for t in range(n_back, seq_len):
            if rng.random() < target_prob:
                seqs[b, t] = seqs[b, t - n_back]
                targets[b, t] = 1
            else:
                if seqs[b, t] == seqs[b, t - n_back]:
                    seqs[b, t] = (seqs[b, t] + rng.integers(1, N_SYMBOLS)) % N_SYMBOLS
                targets[b, t] = 0

    x = np.zeros((batch_size, seq_len, N_SYMBOLS + 4), dtype=np.float32)
    for b in range(batch_size):
        for t in range(seq_len):
            x[b, t, seqs[b, t]] = 1.0
            x[b, t, N_SYMBOLS + (n_back - 1)] = 1.0
    x[:, :, :N_SYMBOLS] += rng.normal(0.0, 0.06, size=(batch_size, seq_len, N_SYMBOLS)).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(targets)


def run_scaling_study(
    hidden_dims: tuple[int, ...] = (32, 64, 128),
    n_seeds: int = 8,
    fast_mode: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run IGT + WCST across phenotypes AND E/I RNN capacity scaling up to 4-back."""
    # Part A: IGT & WCST across all 5 phenotypes
    bench_rows: list[dict[str, object]] = []
    for p_name in PHENOTYPE_ORDER:
        cfg = PHENOTYPES[p_name]
        for s in range(n_seeds):
            seed = 41000 + s * 31
            igt = run_igt_task(cfg, seed=seed)
            wcst = run_wcst_task(cfg, seed=seed + 500)
            bench_rows.append({"phenotype": p_name, "seed": seed, **igt, **wcst})

    # Part B: Architecture scaling across hidden_dims & 1..4-back
    train_steps = 170 if fast_mode else 260
    scale_rows: list[dict[str, object]] = []
    for h_dim in hidden_dims:
        for p_name in PHENOTYPE_ORDER:
            cfg = PHENOTYPES[p_name]
            for s in range(max(3, n_seeds // 2) if fast_mode else n_seeds):
                seed = 45000 + s * 29
                rng = set_global_seed(seed)
                model = EIWorkingMemoryRNN(
                    input_dim=N_SYMBOLS + 4,
                    hidden_dim=h_dim,
                    output_dim=2,
                    synaptic_noise=cfg.synaptic_noise,
                    inhibitory_gain=cfg.inhibitory_gain,
                    wm_leak=cfg.wm_leak,
                )
                opt = torch.optim.Adam(model.parameters(), lr=0.011, weight_decay=5e-5 * cfg.weight_decay_scale)
                for step in range(train_steps):
                    if step < int(0.18 * train_steps):
                        loads = (1, 2)
                    elif step < int(0.45 * train_steps):
                        loads = (1, 2, 3)
                    else:
                        loads = (1, 2, 3, 4)
                    loss = torch.tensor(0.0)
                    for n in loads:
                        xb, yb = _generate_4load_nback_batch(20, n, rng)
                        logits, _ = model(xb, add_noise=True)
                        loss = loss + F.cross_entropy(logits[:, n:, :].reshape(-1, 2), yb[:, n:].reshape(-1))
                    loss = loss / len(loads)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if step == int(0.65 * train_steps) and cfg.pruning_rate > 0.0:
                        model.apply_pruning(cfg.pruning_rate)
                if cfg.pruning_rate > 0.0:
                    model.apply_pruning(cfg.pruning_rate)

                model.eval()
                accs: dict[int, float] = {}
                hidden_by_load: dict[int, np.ndarray] = {}
                with torch.no_grad():
                    for n in (1, 2, 3, 4):
                        xe, ye = _generate_4load_nback_batch(96, n, rng)
                        logits, st = model(xe, add_noise=True)
                        preds = torch.argmax(logits[:, n:, :], dim=-1)
                        accs[n] = float((preds == ye[:, n:]).float().mean().item())
                        if n in (1, 2, 3):
                            hidden_by_load[n] = st[:, n:, :].reshape(-1, h_dim).cpu().numpy()

                w_stats, _ = analyze_rnn_weights_and_states(model, hidden_by_load)
                scale_rows.append(
                    {
                        "hidden_dim": h_dim,
                        "phenotype": p_name,
                        "seed": seed,
                        "nback_1_acc": accs[1],
                        "nback_2_acc": accs[2],
                        "nback_3_acc": accs[3],
                        "nback_4_acc": accs[4],
                        "spectral_radius": w_stats["spectral_radius"],
                        "participation_ratio_2back": w_stats["participation_ratio_2back"],
                    }
                )

    return pd.DataFrame(bench_rows), pd.DataFrame(scale_rows)
