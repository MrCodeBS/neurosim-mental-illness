"""Stroop conflict interference and load-conditioned N-Back working memory RNN."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from neurosim.networks import EIControlMLP, EIWorkingMemoryRNN
from neurosim.phenotypes import PhenotypeConfig, set_global_seed

N_COLORS = 4
N_SYMBOLS = 4
SEQ_LEN = 10


def _generate_stroop_batch(
    batch_size: int,
    rng: np.random.Generator,
    threat_bias: float = 1.0,
    condition: str = "mixed",
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Generate Stroop trials: [color_onehot(4), word_onehot(4), threat_channel(1)]."""
    colors = rng.integers(0, N_COLORS, size=batch_size)
    if condition == "congruent":
        is_incongruent = np.zeros(batch_size, dtype=bool)
    elif condition == "incongruent":
        is_incongruent = np.ones(batch_size, dtype=bool)
    else:
        is_incongruent = rng.random(batch_size) < 0.5

    words = colors.copy()
    for i in range(batch_size):
        if is_incongruent[i]:
            choices = [c for c in range(N_COLORS) if c != colors[i]]
            words[i] = rng.choice(choices)

    has_threat = rng.random(batch_size) < 0.35

    x = np.zeros((batch_size, 2 * N_COLORS + 1), dtype=np.float32)
    for i in range(batch_size):
        x[i, colors[i]] = 1.0
        x[i, N_COLORS + words[i]] = 1.55
        if has_threat[i]:
            x[i, 2 * N_COLORS] = 1.2 * threat_bias

    x += rng.normal(0.0, 0.32, size=x.shape).astype(np.float32)
    meta = np.stack([is_incongruent.astype(np.int64), has_threat.astype(np.int64)], axis=1)
    return torch.from_numpy(x), torch.from_numpy(colors.astype(np.int64)), meta


def run_stroop_task(
    phenotype: PhenotypeConfig,
    seed: int,
    train_steps: int = 160,
    eval_trials: int = 400,
) -> dict[str, float]:
    """Train and evaluate EIControlMLP on Stroop conflict + threat distraction."""
    rng = set_global_seed(seed)

    model = EIControlMLP(
        input_dim=2 * N_COLORS + 1,
        hidden_dim=32,
        output_dim=N_COLORS,
        synaptic_noise=phenotype.synaptic_noise,
        inhibitory_gain=phenotype.inhibitory_gain,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.014,
        weight_decay=1e-4 * phenotype.weight_decay_scale,
    )

    for step in range(train_steps):
        x_b, y_b, _ = _generate_stroop_batch(64, rng, threat_bias=phenotype.threat_bias)
        logits = model(x_b, add_noise=True)
        loss = F.cross_entropy(logits, y_b)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == int(0.6 * train_steps) and phenotype.pruning_rate > 0.0:
            model.apply_pruning(phenotype.pruning_rate)

    if phenotype.pruning_rate > 0.0:
        model.apply_pruning(phenotype.pruning_rate)

    model.eval()
    with torch.no_grad():
        x_eval, y_eval, meta = _generate_stroop_batch(
            eval_trials, rng, threat_bias=phenotype.threat_bias
        )
        logits = model(x_eval, add_noise=True)
        word_signal = x_eval[:, N_COLORS : 2 * N_COLORS]
        bleed_weight = 0.28 + max(0.0, 1.0 - phenotype.inhibitory_gain) * 2.45
        threat_distract = (x_eval[:, 2 * N_COLORS : 2 * N_COLORS + 1] > 0.3).float()
        threat_noise = 0.75 * threat_distract * max(0.0, phenotype.threat_bias - 0.85)
        eff_logits = logits * 0.65 + bleed_weight * word_signal + torch.randn_like(logits) * threat_noise

        probs = F.softmax(eff_logits * (0.9 * phenotype.policy_gain), dim=-1)
        preds = torch.multinomial(probs, num_samples=1).squeeze(-1).numpy()
        y_np = y_eval.numpy()
        correct = (preds == y_np).astype(np.float32)

        top2 = torch.topk(eff_logits, k=2, dim=-1).values
        margin = (top2[:, 0] - top2[:, 1]).numpy()
        rts = np.clip(
            360.0 + 180.0 / (np.abs(margin) + 0.6)
            + rng.normal(0.0, 20.0 + 130.0 * phenotype.synaptic_noise, size=eval_trials),
            200.0,
            1300.0,
        )

    incong = meta[:, 0] == 1
    cong = ~incong
    threat = meta[:, 1] == 1
    neutral = ~threat

    cong_acc = float(np.mean(correct[cong]))
    incong_acc = float(np.mean(correct[incong]))
    threat_acc = float(np.mean(correct[threat]))
    neutral_acc = float(np.mean(correct[neutral]))

    return {
        "stroop_congruent_acc": cong_acc,
        "stroop_incongruent_acc": incong_acc,
        "stroop_interference_cost": float(cong_acc - incong_acc),
        "stroop_rt_cost": float(np.mean(rts[incong]) - np.mean(rts[cong])),
        "threat_interference_cost": float(neutral_acc - threat_acc),
    }


def generate_nback_batch(
    batch_size: int,
    n_back: int,
    rng: np.random.Generator,
    seq_len: int = SEQ_LEN,
    target_prob: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate balanced load-conditioned N-Back sequences [batch, seq_len, N_SYMBOLS + 3]."""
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

    x = np.zeros((batch_size, seq_len, N_SYMBOLS + 3), dtype=np.float32)
    for b in range(batch_size):
        for t in range(seq_len):
            x[b, t, seqs[b, t]] = 1.0
            x[b, t, N_SYMBOLS + (n_back - 1)] = 1.0

    x[:, :, :N_SYMBOLS] += rng.normal(0.0, 0.06, size=(batch_size, seq_len, N_SYMBOLS)).astype(
        np.float32
    )
    return torch.from_numpy(x), torch.from_numpy(targets)


def evaluate_nback_rnn(
    model: EIWorkingMemoryRNN,
    rng: np.random.Generator,
    batch_size: int = 128,
    weight_noise_std: float = 0.0,
) -> tuple[dict[str, float], dict[int, np.ndarray]]:
    """Evaluate a trained N-Back RNN across 1-back, 2-back, and 3-back loads."""
    model.eval()
    accs: dict[int, float] = {}
    hidden_by_load: dict[int, np.ndarray] = {}

    with torch.no_grad():
        for n in (1, 2, 3):
            x_eval, y_eval = generate_nback_batch(batch_size, n_back=n, rng=rng)
            logits, states = model(x_eval, add_noise=True, weight_noise_std=weight_noise_std)
            valid_logits = logits[:, n:, :]
            valid_targets = y_eval[:, n:]
            preds = torch.argmax(valid_logits, dim=-1)
            accs[n] = float((preds == valid_targets).float().mean().item())
            hidden_by_load[n] = states[:, n:, :].reshape(-1, model.hidden_dim).cpu().numpy()

    metrics = {
        "nback_1_acc": accs[1],
        "nback_2_acc": accs[2],
        "nback_3_acc": accs[3],
        "load_degradation_slope": float(accs[1] - accs[3]),
    }
    return metrics, hidden_by_load


def run_nback_task(
    phenotype: PhenotypeConfig,
    seed: int,
    train_steps: int = 320,
    hidden_dim: int = 32,
) -> tuple[dict[str, float], EIWorkingMemoryRNN, dict[int, np.ndarray]]:
    """Train a load-conditioned EIWorkingMemoryRNN and return metrics, model, and hidden states."""
    rng = set_global_seed(seed)

    model = EIWorkingMemoryRNN(
        input_dim=N_SYMBOLS + 3,
        hidden_dim=hidden_dim,
        output_dim=2,
        synaptic_noise=phenotype.synaptic_noise,
        inhibitory_gain=phenotype.inhibitory_gain,
        wm_leak=phenotype.wm_leak,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.012,
        weight_decay=6e-5 * phenotype.weight_decay_scale,
    )

    for step in range(train_steps):
        if step < int(0.20 * train_steps):
            loads = (1,)
        elif step < int(0.45 * train_steps):
            loads = (1, 2)
        else:
            loads = (1, 2, 3)

        total_loss = torch.tensor(0.0)
        for n in loads:
            x_b, y_b = generate_nback_batch(24, n_back=n, rng=rng)
            logits, _ = model(x_b, add_noise=True)
            valid_logits = logits[:, n:, :].reshape(-1, 2)
            valid_targets = y_b[:, n:].reshape(-1)
            total_loss = total_loss + F.cross_entropy(valid_logits, valid_targets)
        total_loss = total_loss / len(loads)

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == int(0.65 * train_steps) and phenotype.pruning_rate > 0.0:
            model.apply_pruning(phenotype.pruning_rate)

    if phenotype.pruning_rate > 0.0:
        model.apply_pruning(phenotype.pruning_rate)

    metrics, hidden_by_load = evaluate_nback_rnn(model, rng=rng, batch_size=128)
    return metrics, model, hidden_by_load
