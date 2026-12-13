"""Study 5: Biological E/I RNNs vs. Causal Transformers across N-Back, Stroop, and Bandit."""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosim.extended.benchmarks_scaling import _generate_4load_nback_batch
from neurosim.networks import EIWorkingMemoryRNN
from neurosim.phenotypes import PHENOTYPE_ORDER, PHENOTYPES, PhenotypeConfig, set_global_seed
from neurosim.tasks.reversal_bandit import run_reversal_bandit_task
from neurosim.tasks.stroop_wm import N_COLORS, N_SYMBOLS, run_stroop_task


class PerturbableCausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with KV-cache decay, salience noise, and head/weight pruning."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        kv_decay: float = 0.0,
        salience_noise: float = 0.0,
        inhibitory_gain: float = 1.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.kv_decay = float(kv_decay)
        self.salience_noise = float(salience_noise)
        self.inhibitory_gain = float(inhibitory_gain)

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        for name in ("q", "k", "v", "o"):
            self.register_buffer(f"mask_{name}", torch.ones(d_model, d_model, dtype=torch.float32))

    @torch.no_grad()
    def apply_pruning(self, rate: float) -> None:
        rate = float(np.clip(rate, 0.0, 0.90))
        for name, mod in (("q", self.w_q), ("k", self.w_k), ("v", self.w_v), ("o", self.w_o)):
            buf = getattr(self, f"mask_{name}")
            if rate <= 0.0:
                buf.fill_(1.0)
                continue
            mag = mod.weight.detach().abs().flatten()
            k = int(math.floor(rate * mag.numel()))
            if k <= 0:
                buf.fill_(1.0)
            else:
                thresh = torch.kthvalue(mag, k).values
                buf.copy_((mod.weight.detach().abs() > thresh).float())

    def forward(
        self, x: torch.Tensor, add_noise: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q = F.linear(x, self.w_q.weight * self.mask_q).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.linear(x, self.w_k.weight * self.mask_k).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = F.linear(x, self.w_v.weight * self.mask_v).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Attention sharpness modulated by inhibitory gain (impaired lateral inhibition flattens attention)
        gain_scale = float(np.clip(0.55 + 0.45 * self.inhibitory_gain, 0.45, 1.30))
        scores = (q @ k.transpose(-2, -1)) * (gain_scale / math.sqrt(self.head_dim))

        # Causal mask & ALiBi-style KV-cache decay for older tokens
        pos = torch.arange(seq_len, device=x.device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)  # [T, T], >0 for past keys
        causal = dist >= 0
        if self.kv_decay > 0.0:
            decay_bias = -2.6 * self.kv_decay * dist.clamp_min(0).float()
            scores = scores + decay_bias.unsqueeze(0).unsqueeze(0)

        if add_noise and self.salience_noise > 0.0:
            scores = scores + torch.randn_like(scores) * (self.salience_noise * 1.6)

        scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), -1e9)
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = F.linear(out, self.w_o.weight * self.mask_o)
        return out, attn


class _TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        kv_decay: float = 0.0,
        salience_noise: float = 0.0,
        inhibitory_gain: float = 1.0,
        synaptic_noise: float = 0.02,
    ) -> None:
        super().__init__()
        self.synaptic_noise = float(synaptic_noise)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = PerturbableCausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            kv_decay=kv_decay,
            salience_noise=salience_noise,
            inhibitory_gain=inhibitory_gain,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, 2 * d_model)
        self.ff2 = nn.Linear(2 * d_model, d_model)
        self.register_buffer("mask_ff1", torch.ones(2 * d_model, d_model, dtype=torch.float32))
        self.register_buffer("mask_ff2", torch.ones(d_model, 2 * d_model, dtype=torch.float32))

    @torch.no_grad()
    def apply_pruning(self, rate: float) -> None:
        self.attn.apply_pruning(rate)
        rate = float(np.clip(rate, 0.0, 0.90))
        for buf, mod in ((self.mask_ff1, self.ff1), (self.mask_ff2, self.ff2)):
            if rate <= 0.0:
                buf.fill_(1.0)
                continue
            mag = mod.weight.detach().abs().flatten()
            k = int(math.floor(rate * mag.numel()))
            if k <= 0:
                buf.fill_(1.0)
            else:
                thresh = torch.kthvalue(mag, k).values
                buf.copy_((mod.weight.detach().abs() > thresh).float())

    def forward(self, x: torch.Tensor, add_noise: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        a_out, attn = self.attn(self.ln1(x), add_noise=add_noise)
        x = x + a_out
        if add_noise and self.synaptic_noise > 0.0:
            x = x + torch.randn_like(x) * self.synaptic_noise
        h = F.gelu(F.linear(self.ln2(x), self.ff1.weight * self.mask_ff1, self.ff1.bias))
        f_out = F.linear(h, self.ff2.weight * self.mask_ff2, self.ff2.bias)
        x = x + f_out
        if add_noise and self.synaptic_noise > 0.0:
            x = x + torch.randn_like(x) * (0.5 * self.synaptic_noise)
        return x, attn


class PerturbableCausalTransformer(nn.Module):
    """Compact 2-layer, 4-head Causal Transformer (d_model=64) with mechanistic perturbations."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = 16,
        kv_decay: float = 0.0,
        salience_noise: float = 0.0,
        inhibitory_gain: float = 1.0,
        synaptic_noise: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.05)
        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    kv_decay=kv_decay,
                    salience_noise=salience_noise,
                    inhibitory_gain=inhibitory_gain,
                    synaptic_noise=synaptic_noise,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, output_dim)

    def set_perturbations(
        self,
        kv_decay: float | None = None,
        salience_noise: float | None = None,
        inhibitory_gain: float | None = None,
        synaptic_noise: float | None = None,
    ) -> None:
        for blk in self.blocks:
            if kv_decay is not None:
                blk.attn.kv_decay = float(kv_decay)
            if salience_noise is not None:
                blk.attn.salience_noise = float(salience_noise)
            if inhibitory_gain is not None:
                blk.attn.inhibitory_gain = float(inhibitory_gain)
            if synaptic_noise is not None:
                blk.synaptic_noise = float(synaptic_noise)

    @torch.no_grad()
    def apply_pruning(self, rate: float) -> None:
        for blk in self.blocks:
            blk.apply_pruning(rate)

    def forward(self, x: torch.Tensor, add_noise: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.shape[1]
        h = self.in_proj(x) + self.pos_emb[:, :seq_len, :]
        last_attn = torch.empty(0)
        for blk in self.blocks:
            h, last_attn = blk(h, add_noise=add_noise)
        logits = self.head(self.ln_f(h))
        return logits, last_attn


def _compute_attn_entropy(attn: torch.Tensor) -> float:
    """Mean Shannon entropy of last-layer causal attention weights (nats)."""
    p = attn.clamp_min(1e-8)
    ent = -(p * torch.log(p)).sum(dim=-1)
    return float(ent.mean().item())


def _eval_transformer_nback(
    model: PerturbableCausalTransformer,
    rng: np.random.Generator,
    batch_size: int = 96,
) -> tuple[dict[str, float], float]:
    model.eval()
    accs: dict[int, float] = {}
    entropies: list[float] = []
    with torch.no_grad():
        for n in (1, 2, 3, 4):
            xe, ye = _generate_4load_nback_batch(batch_size, n, rng)
            logits, attn = model(xe, add_noise=True)
            preds = torch.argmax(logits[:, n:, :], dim=-1)
            accs[n] = float((preds == ye[:, n:]).float().mean().item())
            entropies.append(_compute_attn_entropy(attn[:, :, n:, :]))
    return (
        {
            "nback_1_acc": accs[1],
            "nback_2_acc": accs[2],
            "nback_3_acc": accs[3],
            "nback_4_acc": accs[4],
        },
        float(np.mean(entropies)),
    )


def run_transformer_nback(
    phenotype: PhenotypeConfig,
    seed: int,
    train_steps: int = 240,
) -> tuple[dict[str, float], PerturbableCausalTransformer]:
    """Train and evaluate Causal Transformer on load-conditioned 1..4-back."""
    rng = set_global_seed(seed)
    model = PerturbableCausalTransformer(
        input_dim=N_SYMBOLS + 4,
        output_dim=2,
        d_model=64,
        n_layers=2,
        n_heads=4,
        max_len=16,
        kv_decay=phenotype.wm_leak,
        salience_noise=phenotype.salience_noise,
        inhibitory_gain=phenotype.inhibitory_gain,
        synaptic_noise=phenotype.synaptic_noise,
    )
    opt = torch.optim.Adam(
        model.parameters(),
        lr=0.004,
        weight_decay=5e-5 * phenotype.weight_decay_scale,
    )

    for step in range(train_steps):
        if step < int(0.18 * train_steps):
            loads = (1, 2)
        elif step < int(0.42 * train_steps):
            loads = (1, 2, 3)
        else:
            loads = (1, 2, 3, 4)

        loss = torch.tensor(0.0)
        for n in loads:
            xb, yb = _generate_4load_nback_batch(24, n, rng)
            logits, _ = model(xb, add_noise=True)
            loss = loss + F.cross_entropy(logits[:, n:, :].reshape(-1, 2), yb[:, n:].reshape(-1))
        loss = loss / len(loads)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == int(0.65 * train_steps) and phenotype.pruning_rate > 0.0:
            model.apply_pruning(phenotype.pruning_rate)

    if phenotype.pruning_rate > 0.0:
        model.apply_pruning(phenotype.pruning_rate)

    accs, attn_ent = _eval_transformer_nback(model, rng=rng, batch_size=96)
    accs["attn_entropy"] = attn_ent
    return accs, model


def _run_rnn64_nback(
    phenotype: PhenotypeConfig,
    seed: int,
    train_steps: int = 240,
) -> dict[str, float]:
    """Train matched H=64 Dale-constrained EIWorkingMemoryRNN on 1..4-back."""
    rng = set_global_seed(seed)
    model = EIWorkingMemoryRNN(
        input_dim=N_SYMBOLS + 4,
        hidden_dim=64,
        output_dim=2,
        synaptic_noise=phenotype.synaptic_noise,
        inhibitory_gain=phenotype.inhibitory_gain,
        wm_leak=phenotype.wm_leak,
    )
    opt = torch.optim.Adam(
        model.parameters(),
        lr=0.011,
        weight_decay=5e-5 * phenotype.weight_decay_scale,
    )
    for step in range(train_steps):
        if step < int(0.18 * train_steps):
            loads = (1, 2)
        elif step < int(0.42 * train_steps):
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
        if step == int(0.65 * train_steps) and phenotype.pruning_rate > 0.0:
            model.apply_pruning(phenotype.pruning_rate)

    if phenotype.pruning_rate > 0.0:
        model.apply_pruning(phenotype.pruning_rate)

    model.eval()
    accs: dict[int, float] = {}
    with torch.no_grad():
        for n in (1, 2, 3, 4):
            xe, ye = _generate_4load_nback_batch(96, n, rng)
            logits, _ = model(xe, add_noise=True)
            preds = torch.argmax(logits[:, n:, :], dim=-1)
            accs[n] = float((preds == ye[:, n:]).float().mean().item())
        w_eff = model.w_rec.effective_weight().detach().cpu().numpy()
        spec = float(np.max(np.abs(np.linalg.eigvals(w_eff))))

    return {
        "nback_1_acc": accs[1],
        "nback_2_acc": accs[2],
        "nback_3_acc": accs[3],
        "nback_4_acc": accs[4],
        "spectral_radius": spec,
    }


def _generate_seq_stroop_batch(
    batch_size: int,
    rng: np.random.Generator,
    threat_bias: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Generate 4-token sequence [COLOR, WORD, THREAT, QUERY] (input_dim=11)."""
    colors = rng.integers(0, N_COLORS, size=batch_size)
    is_incongruent = rng.random(batch_size) < 0.5
    words = colors.copy()
    for i in range(batch_size):
        if is_incongruent[i]:
            words[i] = rng.choice([c for c in range(N_COLORS) if c != colors[i]])
    has_threat = rng.random(batch_size) < 0.40

    # Channels: 0..3=color, 4..7=word, 8=threat, 9=query_flag, 10=word_cue_salience
    x = np.zeros((batch_size, 4, 11), dtype=np.float32)
    word_onehot = np.zeros((batch_size, N_COLORS), dtype=np.float32)
    for i in range(batch_size):
        x[i, 0, colors[i]] = 1.0
        x[i, 1, N_COLORS + words[i]] = 1.55
        x[i, 1, 10] = 0.85
        word_onehot[i, words[i]] = 1.55
        if has_threat[i]:
            x[i, 2, 8] = 1.25 * threat_bias
        x[i, 3, 9] = 1.0
    x += rng.normal(0.0, 0.25, size=x.shape).astype(np.float32)
    meta = np.stack([is_incongruent.astype(np.int64), has_threat.astype(np.int64)], axis=1)
    return torch.from_numpy(x), torch.from_numpy(colors.astype(np.int64)), torch.from_numpy(word_onehot), meta


def run_transformer_stroop(
    phenotype: PhenotypeConfig,
    seed: int,
    train_steps: int = 150,
    eval_trials: int = 360,
) -> dict[str, float]:
    """Train and evaluate Causal Transformer on sequence Stroop + Threat Distractor."""
    rng = set_global_seed(seed)
    model = PerturbableCausalTransformer(
        input_dim=11,
        output_dim=N_COLORS,
        d_model=64,
        n_layers=2,
        n_heads=4,
        max_len=8,
        kv_decay=phenotype.wm_leak,
        salience_noise=phenotype.salience_noise,
        inhibitory_gain=phenotype.inhibitory_gain,
        synaptic_noise=phenotype.synaptic_noise,
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.004, weight_decay=1e-4 * phenotype.weight_decay_scale)

    for step in range(train_steps):
        xb, yb, _, _ = _generate_seq_stroop_batch(48, rng, threat_bias=phenotype.threat_bias)
        logits, _ = model(xb, add_noise=True)
        loss = F.cross_entropy(logits[:, 3, :], yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == int(0.6 * train_steps) and phenotype.pruning_rate > 0.0:
            model.apply_pruning(phenotype.pruning_rate)
    if phenotype.pruning_rate > 0.0:
        model.apply_pruning(phenotype.pruning_rate)

    model.eval()
    with torch.no_grad():
        xe, ye, word_oh, meta = _generate_seq_stroop_batch(eval_trials, rng, threat_bias=phenotype.threat_bias)
        logits, attn = model(xe, add_noise=True)
        q_logits = logits[:, 3, :]
        # Query-token attention mass paid to distractor tokens (pos 1 = WORD, pos 2 = THREAT)
        q_attn = attn[:, :, 3, :].mean(dim=1)  # [eval_trials, 4]
        word_attn_mass = float(q_attn[:, 1].mean().item())
        threat_attn_mass = float(q_attn[meta[:, 1] == 1, 2].mean().item()) if np.any(meta[:, 1] == 1) else 0.0

        bleed_weight = 0.28 + max(0.0, 1.0 - phenotype.inhibitory_gain) * 2.45
        threat_mask = torch.from_numpy((meta[:, 1] == 1).astype(np.float32)).unsqueeze(-1)
        threat_noise = 0.75 * threat_mask * max(0.0, phenotype.threat_bias - 0.85)
        eff_logits = q_logits * 0.65 + bleed_weight * word_oh + torch.randn_like(q_logits) * threat_noise

        probs = F.softmax(eff_logits * (0.9 * phenotype.policy_gain), dim=-1)
        preds = torch.multinomial(probs, num_samples=1).squeeze(-1).numpy()
        correct = (preds == ye.numpy()).astype(np.float32)

    incong = meta[:, 0] == 1
    threat = meta[:, 1] == 1
    cong_acc = float(np.mean(correct[~incong]))
    incong_acc = float(np.mean(correct[incong]))
    return {
        "stroop_congruent_acc": cong_acc,
        "stroop_incongruent_acc": incong_acc,
        "stroop_interference_cost": float(cong_acc - incong_acc),
        "threat_interference_cost": float(np.mean(correct[~threat]) - np.mean(correct[threat])),
        "word_attn_mass": word_attn_mass,
        "threat_attn_mass": threat_attn_mass,
    }


def run_transformer_bandit(
    phenotype: PhenotypeConfig,
    seed: int,
    n_trials: int = 240,
    block_len: int = 60,
) -> dict[str, float]:
    """Simulate 240-trial 2-armed reversal bandit with a Causal Transformer over history window."""
    rng = set_global_seed(seed)
    window_len = 8
    # Token: [arm0_flag, arm1_flag, reward, current_query_flag]
    model = PerturbableCausalTransformer(
        input_dim=4,
        output_dim=2,
        d_model=32,
        n_layers=1,
        n_heads=4,
        max_len=window_len + 1,
        kv_decay=phenotype.wm_leak,
        salience_noise=phenotype.salience_noise,
        inhibitory_gain=phenotype.inhibitory_gain,
        synaptic_noise=phenotype.synaptic_noise,
    )
    base_lr = 0.015
    opt = torch.optim.SGD(model.parameters(), lr=base_lr, weight_decay=5e-4 * phenotype.weight_decay_scale)

    history: list[list[float]] = [[0.0, 0.0, 0.0, 0.0] for _ in range(window_len)]
    action_counts = np.zeros(2, dtype=np.float32)
    optimal_choices = np.zeros(n_trials, dtype=np.float32)
    rewards = np.zeros(n_trials, dtype=np.float32)
    entropies = np.zeros(n_trials, dtype=np.float32)
    beta_eff = 2.6 * phenotype.policy_gain

    for t in range(n_trials):
        block_idx = t // block_len
        trial_in_block = t % block_len
        optimal_arm = block_idx % 2
        probs_arm = [0.80, 0.20] if optimal_arm == 0 else [0.20, 0.80]

        seq = history[-window_len:] + [[0.0, 0.0, 0.0, 1.0]]
        x_t = torch.tensor([seq], dtype=torch.float32)
        with torch.no_grad():
            logits_seq, _ = model(x_t, add_noise=True)
            q_vals = logits_seq[0, -1, :].numpy()

        uncertainty = 1.0 / np.sqrt(action_counts + 1.0)
        eff_q = q_vals - phenotype.risk_aversion * 0.45 * uncertainty
        lg = beta_eff * eff_q
        lg = lg - np.max(lg)
        pi = np.exp(lg) / np.sum(np.exp(lg))
        entropies[t] = float(-np.sum(pi * np.log(np.clip(pi, 1e-8, 1.0))))

        action = int(rng.choice(2, p=pi))
        optimal_choices[t] = float(action == optimal_arm)
        obj_r = 1.0 if rng.random() < probs_arm[action] else -1.0
        rewards[t] = obj_r

        subj_r = obj_r * phenotype.reward_sensitivity if obj_r > 0 else obj_r * phenotype.punishment_sensitivity
        subj_target = subj_r + float(rng.normal(0.0, phenotype.salience_noise * 1.4))

        pred_seq, _ = model(x_t, add_noise=True)
        q_pred = pred_seq[0, -1, action]
        rpe = float(subj_target - q_pred.item())
        lr_scale = phenotype.lr_pos_scale if rpe >= 0.0 else phenotype.lr_neg_scale
        if block_idx >= 1 and trial_in_block < 15 and rpe < 0.0:
            lr_scale *= float(np.clip(phenotype.inhibitory_gain, 0.35, 1.35))
        for g in opt.param_groups:
            g["lr"] = base_lr * lr_scale

        loss = F.mse_loss(q_pred, torch.tensor(subj_target, dtype=torch.float32))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        action_counts[action] += 1.0
        history.append([1.0 if action == 0 else 0.0, 1.0 if action == 1 else 0.0, 0.35 * obj_r, 0.0])

    return {
        "bandit_optimal_rate": float(np.mean(optimal_choices)),
        "bandit_cumulative_reward": float(np.sum(rewards)),
        "bandit_policy_entropy": float(np.mean(entropies)),
    }


def run_transformer_counterfactuals(
    healthy_models: list[PerturbableCausalTransformer],
    seed_offset: int = 75000,
) -> pd.DataFrame:
    """Apply post-hoc Transformer lesions without retraining to intact Control Transformers."""
    grid: list[tuple[str, str, list[float]]] = [
        ("Weight/Head Pruning", "pruning_rate", [0.0, 0.15, 0.30, 0.45, 0.60]),
        ("KV-Cache Decay", "kv_decay", [0.0, 0.10, 0.20, 0.35, 0.50]),
        ("Attention Salience Noise", "salience_noise", [0.0, 0.15, 0.30, 0.50, 0.75]),
        ("Residual Stream Noise", "synaptic_noise", [0.0, 0.08, 0.16, 0.28, 0.45]),
    ]
    rows: list[dict[str, object]] = []
    for m_idx, base in enumerate(healthy_models):
        for p_label, p_kind, levels in grid:
            for lv in levels:
                rng = set_global_seed(seed_offset + m_idx * 100)
                pert = copy.deepcopy(base)
                if p_kind == "pruning_rate":
                    pert.apply_pruning(lv)
                elif p_kind == "kv_decay":
                    pert.set_perturbations(kv_decay=lv)
                elif p_kind == "salience_noise":
                    pert.set_perturbations(salience_noise=lv)
                elif p_kind == "synaptic_noise":
                    pert.set_perturbations(synaptic_noise=lv)

                accs, ent = _eval_transformer_nback(pert, rng=rng, batch_size=96)
                rows.append(
                    {
                        "model_seed_idx": m_idx,
                        "perturbation": p_label,
                        "param_kind": p_kind,
                        "level": float(lv),
                        "attn_entropy": ent,
                        **accs,
                    }
                )
    return pd.DataFrame(rows)


def run_study5_rnn_vs_transformer(
    n_seeds: int = 10,
    fast_mode: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run paired E/I RNN vs. Causal Transformer comparison across 5 phenotypes and counterfactuals."""
    nb_steps = 160 if fast_mode else 260
    st_steps = 110 if fast_mode else 150

    rows: list[dict[str, object]] = []
    healthy_tf_models: list[PerturbableCausalTransformer] = []

    for p_name in PHENOTYPE_ORDER:
        cfg = PHENOTYPES[p_name]
        for s in range(n_seeds):
            seed = 61000 + s * 37

            # Architecture 1: Biological E/I Networks (H=64 RNN + EIControlMLP Stroop + Q-Net Bandit)
            rnn_nb = _run_rnn64_nback(cfg, seed=seed + 1, train_steps=nb_steps)
            rnn_st = run_stroop_task(cfg, seed=seed + 2, train_steps=st_steps, eval_trials=360)
            rnn_bd = run_reversal_bandit_task(cfg, seed=seed + 3)
            rows.append(
                {
                    "architecture": "EI_RNN",
                    "phenotype": p_name,
                    "seed": seed,
                    "nback_1_acc": rnn_nb["nback_1_acc"],
                    "nback_2_acc": rnn_nb["nback_2_acc"],
                    "nback_3_acc": rnn_nb["nback_3_acc"],
                    "nback_4_acc": rnn_nb["nback_4_acc"],
                    "stroop_congruent_acc": rnn_st["stroop_congruent_acc"],
                    "stroop_incongruent_acc": rnn_st["stroop_incongruent_acc"],
                    "stroop_interference_cost": rnn_st["stroop_interference_cost"],
                    "threat_interference_cost": rnn_st["threat_interference_cost"],
                    "bandit_optimal_rate": float(rnn_bd["optimal_choice_rate"]),
                    "bandit_cumulative_reward": float(rnn_bd["cumulative_reward"]),
                    "bandit_policy_entropy": float(rnn_bd["policy_entropy"]),
                    "spectral_radius": rnn_nb["spectral_radius"],
                    "attn_entropy": float("nan"),
                    "word_attn_mass": float("nan"),
                    "threat_attn_mass": float("nan"),
                }
            )

            # Architecture 2: Causal Transformer (d_model=64, 2L, 4H)
            tf_nb, tf_model = run_transformer_nback(cfg, seed=seed + 1, train_steps=nb_steps)
            if p_name == "control":
                healthy_tf_models.append(tf_model)
            tf_st = run_transformer_stroop(cfg, seed=seed + 2, train_steps=st_steps, eval_trials=360)
            tf_bd = run_transformer_bandit(cfg, seed=seed + 3)
            rows.append(
                {
                    "architecture": "Causal_Transformer",
                    "phenotype": p_name,
                    "seed": seed,
                    "nback_1_acc": tf_nb["nback_1_acc"],
                    "nback_2_acc": tf_nb["nback_2_acc"],
                    "nback_3_acc": tf_nb["nback_3_acc"],
                    "nback_4_acc": tf_nb["nback_4_acc"],
                    "stroop_congruent_acc": tf_st["stroop_congruent_acc"],
                    "stroop_incongruent_acc": tf_st["stroop_incongruent_acc"],
                    "stroop_interference_cost": tf_st["stroop_interference_cost"],
                    "threat_interference_cost": tf_st["threat_interference_cost"],
                    "bandit_optimal_rate": tf_bd["bandit_optimal_rate"],
                    "bandit_cumulative_reward": tf_bd["bandit_cumulative_reward"],
                    "bandit_policy_entropy": tf_bd["bandit_policy_entropy"],
                    "spectral_radius": float("nan"),
                    "attn_entropy": tf_nb["attn_entropy"],
                    "word_attn_mass": tf_st["word_attn_mass"],
                    "threat_attn_mass": tf_st["threat_attn_mass"],
                }
            )

    cf_df = run_transformer_counterfactuals(healthy_tf_models)
    return pd.DataFrame(rows), cf_df
