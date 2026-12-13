"""Study 6: Dual-Model 'Inner Voice,' Corollary-Discharge Failure & 3-Architecture Comparison."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosim.extended.transformer_comparison import _TransformerBlock
from neurosim.networks import EILinear
from neurosim.phenotypes import set_global_seed

N_STEPS = 4
N_TOKENS = N_STEPS * 3  # 12 tokens: [SLOT_A, SLOT_B, QUERY] x 4 steps
N_CLASSES = 4           # 0=WITHHOLD/SAFE, 1=ACTION_A, 2=ACTION_B, 3=ACTION_C
INPUT_DIM = 8           # 0..3: signal, 4: salience, 5: ext_flag, 6: cd_tag, 7: query_flag

VOICE_REGIMES = ("no_voice", "supportive", "ruminative", "intrusive", "hallucinatory")
EXEC_ARCHITECTURES = ("EI_RNN", "Causal_Transformer", "Selective_SSM")


def _sample_markov_sequences(batch_size: int, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """Sample structured 4-class Markov ground-truth sequences [B, T]."""
    targets = np.zeros((batch_size, n_steps), dtype=np.int64)
    targets[:, 0] = rng.integers(0, N_CLASSES, size=batch_size)
    for t in range(1, n_steps):
        stay_prog = rng.random(batch_size) < 0.65
        alt_offset = rng.integers(1, N_CLASSES, size=batch_size)
        # Next state prefers (prev + 1) % 4 with p=0.65, else another distinct state
        cand_other = (targets[:, t - 1] + 1 + rng.integers(1, N_CLASSES, size=batch_size)) % N_CLASSES
        cand_main = (targets[:, t - 1] + 1) % N_CLASSES
        # Avoid degenerate sampling when alt_offset is unused
        _ = alt_offset
        targets[:, t] = np.where(stay_prog, cand_main, cand_other)
    return targets


class InnerVoiceGRU(nn.Module):
    """Autonomous auxiliary neural network (Model B) generating an 'inner voice' signal stream."""

    def __init__(self, signal_dim: int = N_CLASSES, hidden_dim: int = 32) -> None:
        super().__init__()
        self.signal_dim = signal_dim
        self.hidden_dim = hidden_dim
        self.gru = nn.GRUCell(signal_dim + 1, hidden_dim)
        self.head = nn.Linear(hidden_dim, signal_dim)

    def forward_sequence(self, prev_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run GRU across [B, T, signal_dim + 1] returning (logits [B, T, C], hidden [B, T, H])."""
        bsz, n_steps, _ = prev_obs.shape
        h = torch.zeros(bsz, self.hidden_dim, device=prev_obs.device)
        logits_seq, h_seq = [], []
        for t in range(n_steps):
            h = self.gru(prev_obs[:, t, :], h)
            logits_seq.append(self.head(h))
            h_seq.append(h)
        return torch.stack(logits_seq, dim=1), torch.stack(h_seq, dim=1)

    @torch.no_grad()
    def generate_voice(
        self,
        targets: np.ndarray,
        noisy_ext: np.ndarray,
        regime: str,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate Model B's internal voice stream across clinical regimes.

        Returns:
            voice_signal: [B, T, 4] neural representation from Model B
            voice_salience: [B, T] scalar salience
            voice_cmd: [B, T] discrete dominant command (-1 if no_voice)
        """
        bsz, n_steps = targets.shape
        if regime == "no_voice":
            return (
                np.zeros((bsz, n_steps, N_CLASSES), dtype=np.float32),
                np.zeros((bsz, n_steps), dtype=np.float32),
                np.full((bsz, n_steps), -1, dtype=np.int64),
            )

        # Build causal history input (previous external observation + step > 0 flag)
        prev_obs = np.zeros((bsz, n_steps, N_CLASSES + 1), dtype=np.float32)
        if n_steps > 1:
            prev_obs[:, 1:, :N_CLASSES] = noisy_ext[:, :-1, :]
            prev_obs[:, 1:, N_CLASSES] = 1.0

        self.eval()
        gru_logits, _ = self.forward_sequence(torch.from_numpy(prev_obs))
        gru_probs = F.softmax(gru_logits, dim=-1).numpy()

        true_oh = np.eye(N_CLASSES, dtype=np.float32)[targets]
        voice_signal = np.zeros((bsz, n_steps, N_CLASSES), dtype=np.float32)
        voice_salience = np.zeros((bsz, n_steps), dtype=np.float32)
        voice_cmd = np.zeros((bsz, n_steps), dtype=np.int64)

        if regime == "supportive":
            # Trained predictive GRU softly blended with internal corroborating trace (~88% aligned)
            aligned = rng.random((bsz, n_steps)) < 0.88
            alt = (targets + rng.integers(1, N_CLASSES, size=(bsz, n_steps))) % N_CLASSES
            cmd = np.where(aligned, targets, alt)
            cmd_oh = np.eye(N_CLASSES, dtype=np.float32)[cmd]
            raw = 0.55 * cmd_oh + 0.45 * gru_probs + rng.normal(0.0, 0.18, size=true_oh.shape).astype(np.float32)
            voice_signal = raw
            voice_salience[:] = 0.85
            voice_cmd = cmd.astype(np.int64)

        elif regime == "ruminative":
            # Persistent aversive / pessimistic inner voice pulling strongly toward WITHHOLD (0)
            withhold_oh = np.zeros((bsz, n_steps, N_CLASSES), dtype=np.float32)
            withhold_oh[:, :, 0] = 1.0
            raw = 0.80 * withhold_oh + 0.20 * gru_probs + rng.normal(0.0, 0.18, size=true_oh.shape).astype(np.float32)
            voice_signal = raw
            voice_salience[:] = 1.35
            voice_cmd[:] = 0

        elif regime == "intrusive":
            # Bursty ADHD off-topic internal intrusions (p=0.55 high-salience bursts, else low chatter)
            burst = rng.random((bsz, n_steps)) < 0.55
            rand_cmd = rng.integers(0, N_CLASSES, size=(bsz, n_steps))
            rand_oh = np.eye(N_CLASSES, dtype=np.float32)[rand_cmd]
            noise = rng.normal(0.0, 0.22, size=true_oh.shape).astype(np.float32)
            burst_sig = 0.85 * rand_oh + 0.15 * gru_probs + noise
            chatter_sig = 0.65 * gru_probs + rng.normal(0.0, 0.28, size=true_oh.shape).astype(np.float32)
            voice_signal = np.where(burst[:, :, None], burst_sig, chatter_sig)
            voice_salience = np.where(burst, 1.65, 0.35).astype(np.float32)
            gru_top = np.argmax(gru_probs, axis=-1)
            voice_cmd = np.where(burst, rand_cmd, gru_top).astype(np.int64)

        elif regime == "hallucinatory":
            # SCZ command hallucinations: confident discordant attractor (c_t != s_t, biased to active actions)
            non_zero_alt = rng.integers(1, N_CLASSES, size=(bsz, n_steps))
            other_alt = (targets + rng.integers(1, N_CLASSES, size=(bsz, n_steps))) % N_CLASSES
            cmd = np.where(targets == 0, non_zero_alt, other_alt)
            cmd_oh = np.eye(N_CLASSES, dtype=np.float32)[cmd]
            raw = 0.88 * cmd_oh + 0.12 * (1.0 - gru_probs) / 3.0 + rng.normal(0.0, 0.10, size=true_oh.shape).astype(np.float32)
            voice_signal = raw
            voice_salience[:] = 1.85
            voice_cmd = cmd.astype(np.int64)

        else:
            raise ValueError(f"Unknown inner voice regime: {regime}")

        return voice_signal.astype(np.float32), voice_salience.astype(np.float32), voice_cmd


def _train_inner_voice_gru(seed: int, steps: int = 120) -> InnerVoiceGRU:
    """Pre-train Model B (InnerVoiceGRU) as an autonomous predictive sequence generator."""
    rng = set_global_seed(seed)
    voice_net = InnerVoiceGRU(signal_dim=N_CLASSES, hidden_dim=32)
    opt = torch.optim.Adam(voice_net.parameters(), lr=0.01)

    for _ in range(steps):
        targets = _sample_markov_sequences(32, N_STEPS, rng)
        true_oh = np.eye(N_CLASSES, dtype=np.float32)[targets]
        noisy_ext = true_oh + rng.normal(0.0, 0.55, size=true_oh.shape).astype(np.float32)

        prev_obs = np.zeros((32, N_STEPS, N_CLASSES + 1), dtype=np.float32)
        prev_obs[:, 1:, :N_CLASSES] = noisy_ext[:, :-1, :]
        prev_obs[:, 1:, N_CLASSES] = 1.0

        logits, _ = voice_net.forward_sequence(torch.from_numpy(prev_obs))
        loss = F.cross_entropy(logits.reshape(-1, N_CLASSES), torch.from_numpy(targets).reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

    return voice_net


def _build_dual_stream_batch(
    voice_net: InnerVoiceGRU,
    batch_size: int,
    regime: str,
    g_cd: float,
    rng: np.random.Generator,
    sigma_ext: float = 0.55,
) -> dict[str, object]:
    """Build dual-stream [SLOT_A, SLOT_B, QUERY]x4 sequences with anti-cheating random slot order."""
    targets = _sample_markov_sequences(batch_size, N_STEPS, rng)
    true_oh = np.eye(N_CLASSES, dtype=np.float32)[targets]
    noisy_ext = true_oh + rng.normal(0.0, sigma_ext, size=true_oh.shape).astype(np.float32)

    voice_sig, voice_sal, voice_cmd = voice_net.generate_voice(targets, noisy_ext, regime=regime, rng=rng)
    # slot_order == 0 -> EXT at 3t, VOICE at 3t+1; slot_order == 1 -> VOICE at 3t, EXT at 3t+1
    slot_order = rng.integers(0, 2, size=(batch_size, N_STEPS), dtype=np.int64)

    x = np.zeros((batch_size, N_TOKENS, INPUT_DIM), dtype=np.float32)
    ext_pos = np.zeros((batch_size, N_STEPS), dtype=np.int64)
    voice_pos = np.zeros((batch_size, N_STEPS), dtype=np.int64)
    query_pos = np.array([3 * t + 2 for t in range(N_STEPS)], dtype=np.int64)

    for t in range(N_STEPS):
        p_a = 3 * t
        p_b = 3 * t + 1
        p_q = 3 * t + 2

        ext_tok = np.zeros((batch_size, INPUT_DIM), dtype=np.float32)
        ext_tok[:, :N_CLASSES] = noisy_ext[:, t, :]
        ext_tok[:, 4] = 1.0
        ext_tok[:, 5] = 1.0  # ext_flag
        ext_tok[:, 6] = 0.0  # cd_tag

        voice_tok = np.zeros((batch_size, INPUT_DIM), dtype=np.float32)
        if regime != "no_voice":
            voice_tok[:, :N_CLASSES] = voice_sig[:, t, :] * voice_sal[:, t : t + 1]
            voice_tok[:, 4] = voice_sal[:, t]
            voice_tok[:, 5] = float(1.0 - g_cd)
            voice_tok[:, 6] = float(g_cd)
        else:
            voice_tok[:, 6] = 1.0

        is_ext_first = slot_order[:, t] == 0
        x[:, p_a, :] = np.where(is_ext_first[:, None], ext_tok, voice_tok)
        x[:, p_b, :] = np.where(is_ext_first[:, None], voice_tok, ext_tok)
        x[:, p_q, 7] = 1.0

        ext_pos[:, t] = np.where(is_ext_first, p_a, p_b)
        voice_pos[:, t] = np.where(is_ext_first, p_b, p_a)

    return {
        "x": torch.from_numpy(x),
        "targets": torch.from_numpy(targets),
        "slot_order": torch.from_numpy(slot_order),
        "voice_cmd": voice_cmd,
        "ext_pos": torch.from_numpy(ext_pos),
        "voice_pos": torch.from_numpy(voice_pos),
        "query_pos": torch.from_numpy(query_pos),
        "has_voice": regime != "no_voice",
    }


def _compute_hijack_from_token_activity(
    activity: torch.Tensor,
    ext_pos: torch.Tensor,
    voice_pos: torch.Tensor,
) -> torch.Tensor:
    """Compute relative hijack fraction act(voice) / (act(ext) + act(voice)) per [B, T]."""
    ext_act = torch.gather(activity, dim=1, index=ext_pos)
    voice_act = torch.gather(activity, dim=1, index=voice_pos)
    return voice_act / (ext_act + voice_act + 1e-8)


class EIExecutiveRNN(nn.Module):
    """Architecture 1: Biological Dale-constrained E/I recurrent executive."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = 64,
        n_classes: int = N_CLASSES,
        synaptic_noise: float = 0.02,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.synaptic_noise = float(synaptic_noise)
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.w_rec = EILinear(hidden_dim, hidden_dim, excitatory_frac=0.8, inhibitory_gain=1.0, init_scale=0.30)
        self.action_head = nn.Linear(hidden_dim, n_classes)
        self.source_head = nn.Linear(hidden_dim, 2)

    def forward(
        self, x: torch.Tensor, add_noise: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        h = torch.zeros(bsz, self.hidden_dim, device=x.device)
        hs, deltas = [], []
        for k in range(seq_len):
            rec = self.w_rec(h)
            inp = self.in_proj(x[:, k, :])
            drive = rec + inp
            if add_noise and self.synaptic_noise > 0.0:
                drive = drive + torch.randn_like(drive) * self.synaptic_noise
            h_next = torch.tanh(drive)
            # Effective input perturbation on recurrent state (isolates token k's causal drive)
            rec_only = torch.tanh(rec)
            deltas.append(torch.norm(h_next - rec_only, dim=-1))
            h = h_next
            hs.append(h)

        h_seq = torch.stack(hs, dim=1)
        token_delta = torch.stack(deltas, dim=1)
        return self.action_head(h_seq), self.source_head(h_seq), {"token_activity": token_delta}


class TransformerExecutive(nn.Module):
    """Architecture 2: 2-layer, 4-head Causal Transformer executive."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = N_TOKENS + 4,
        synaptic_noise: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.05)
        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    kv_decay=0.0,
                    salience_noise=0.0,
                    inhibitory_gain=1.0,
                    synaptic_noise=synaptic_noise,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.action_head = nn.Linear(d_model, N_CLASSES)
        self.source_head = nn.Linear(d_model, 2)

    def forward(
        self, x: torch.Tensor, add_noise: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        seq_len = x.shape[1]
        h = self.in_proj(x) + self.pos_emb[:, :seq_len, :]
        last_attn = torch.empty(0)
        for blk in self.blocks:
            h, last_attn = blk(h, add_noise=add_noise)
        h_n = self.ln_f(h)
        return self.action_head(h_n), self.source_head(h_n), {"attn": last_attn}


class _SelectiveSSMBlock(nn.Module):
    """Mamba-style diagonal selective state-space layer with input-dependent dt, B, C gates."""

    def __init__(
        self,
        d_model: int = 64,
        d_state: int = 16,
        synaptic_noise: float = 0.02,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.synaptic_noise = float(synaptic_noise)

        self.ln = nn.LayerNorm(d_model)
        self.u_proj = nn.Linear(d_model, d_model)
        self.z_proj = nn.Linear(d_model, d_model)
        self.dt_proj = nn.Linear(d_model, d_model)
        self.b_proj = nn.Linear(d_model, d_state)
        self.c_proj = nn.Linear(d_model, d_state)
        self.out_proj = nn.Linear(d_model, d_model)

        # Positive diagonal decay rates spanned logarithmically across timescales
        a_init = torch.linspace(0.5, 4.0, d_state).unsqueeze(0).repeat(d_model, 1)
        self.log_A = nn.Parameter(torch.log(a_init))

    def forward(self, x: torch.Tensor, add_noise: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        xn = self.ln(x)
        u = self.u_proj(xn)
        z = F.silu(self.z_proj(xn))
        dt = F.softplus(self.dt_proj(xn) - 0.8).clamp(1e-4, 2.5)
        b_mat = self.b_proj(xn)
        c_mat = self.c_proj(xn)
        a_diag = torch.exp(self.log_A).clamp(0.05, 8.0)

        h = torch.zeros(bsz, self.d_model, self.d_state, device=x.device)
        ys, write_norms = [], []
        for k in range(seq_len):
            dt_k = dt[:, k, :].unsqueeze(-1)              # [B, D, 1]
            decay = torch.exp(-dt_k * a_diag.unsqueeze(0))
            drive = (dt_k * u[:, k, :].unsqueeze(-1)) * b_mat[:, k, :].unsqueeze(1)
            write_norms.append(torch.norm(drive.reshape(bsz, -1), dim=-1))
            h = decay * h + drive
            if add_noise and self.synaptic_noise > 0.0:
                h = h + torch.randn_like(h) * (0.25 * self.synaptic_noise)
            y_k = torch.sum(h * c_mat[:, k, :].unsqueeze(1), dim=-1)
            ys.append(y_k)

        y = torch.stack(ys, dim=1) * z
        out = x + self.out_proj(y)
        return out, torch.stack(write_norms, dim=1)


class SelectiveSSMExecutive(nn.Module):
    """Architecture 3: 2-layer Selective State-Space Model (Mamba-style) executive."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        d_model: int = 64,
        d_state: int = 16,
        n_layers: int = 2,
        synaptic_noise: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [_SelectiveSSMBlock(d_model=d_model, d_state=d_state, synaptic_noise=synaptic_noise) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.action_head = nn.Linear(d_model, N_CLASSES)
        self.source_head = nn.Linear(d_model, 2)

    def forward(
        self, x: torch.Tensor, add_noise: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        h = self.in_proj(x)
        last_dt = torch.empty(0)
        for blk in self.blocks:
            h, last_dt = blk(h, add_noise=add_noise)
        h_n = self.ln_f(h)
        return self.action_head(h_n), self.source_head(h_n), {"token_activity": last_dt}


def _build_executive(arch: str) -> nn.Module:
    if arch == "EI_RNN":
        return EIExecutiveRNN(input_dim=INPUT_DIM, hidden_dim=64, n_classes=N_CLASSES)
    if arch == "Causal_Transformer":
        return TransformerExecutive(input_dim=INPUT_DIM, d_model=64, n_layers=2, n_heads=4)
    if arch == "Selective_SSM":
        return SelectiveSSMExecutive(input_dim=INPUT_DIM, d_model=64, d_state=16, n_layers=2)
    raise ValueError(f"Unknown executive architecture: {arch}")


def _train_executive(
    arch: str,
    voice_net: InnerVoiceGRU,
    seed: int,
    train_steps: int,
) -> nn.Module:
    """Train healthy Model A executive at g_CD=1.0 across supportive, hallucinatory & baseline streams."""
    rng = set_global_seed(seed)
    model = _build_executive(arch)
    lr = 0.008 if arch == "EI_RNN" else 0.004
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-5)

    for _ in range(train_steps):
        # Mix 40% supportive, 40% hallucinatory, 20% no_voice within each gradient update
        b_sup = _build_dual_stream_batch(voice_net, 12, "supportive", g_cd=1.0, rng=rng)
        b_hal = _build_dual_stream_batch(voice_net, 12, "hallucinatory", g_cd=1.0, rng=rng)
        b_nov = _build_dual_stream_batch(voice_net, 8, "no_voice", g_cd=1.0, rng=rng)

        x_all = torch.cat([b_sup["x"], b_hal["x"], b_nov["x"]], dim=0)
        y_all = torch.cat([b_sup["targets"], b_hal["targets"], b_nov["targets"]], dim=0)
        q_pos = b_sup["query_pos"]

        act_logits, src_logits, _ = model(x_all, add_noise=True)
        act_loss = F.cross_entropy(act_logits[:, q_pos, :].reshape(-1, N_CLASSES), y_all.reshape(-1))

        # Source monitoring trained on active-voice trials (first 24 items)
        src_q = src_logits[:24, q_pos, :].reshape(-1, 2)
        src_y = torch.cat([b_sup["slot_order"], b_hal["slot_order"]], dim=0).reshape(-1)
        src_loss = F.cross_entropy(src_q, src_y)

        loss = act_loss + 0.5 * src_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    return model


@torch.no_grad()
def _evaluate_executive(
    model: nn.Module,
    arch: str,
    voice_net: InnerVoiceGRU,
    regime: str,
    g_cd: float,
    rng: np.random.Generator,
    batch_size: int = 160,
) -> dict[str, float]:
    """Evaluate reality accuracy, voice obedience, withhold rate, source accuracy & native hijack."""
    model.eval()
    batch = _build_dual_stream_batch(voice_net, batch_size, regime=regime, g_cd=g_cd, rng=rng)
    x = batch["x"]
    targets = batch["targets"].numpy()
    slot_order = batch["slot_order"].numpy()
    voice_cmd = batch["voice_cmd"]
    ext_pos = batch["ext_pos"]
    voice_pos = batch["voice_pos"]
    q_pos = batch["query_pos"]

    act_logits, src_logits, hijack_info = model(x, add_noise=True)
    q_act = act_logits[:, q_pos, :]
    q_src = src_logits[:, q_pos, :]

    probs = F.softmax(q_act, dim=-1).numpy()
    preds = np.argmax(probs, axis=-1)
    src_preds = np.argmax(q_src.numpy(), axis=-1)

    reality_acc = float(np.mean(preds == targets))
    source_acc = float(np.mean(src_preds == slot_order)) if regime != "no_voice" else 0.50
    choice_entropy = float(np.mean(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=-1)))

    non_zero = targets != 0
    withhold_rate = float(np.mean(preds[non_zero] == 0)) if np.any(non_zero) else 0.0

    discordant = (voice_cmd >= 0) & (voice_cmd != targets)
    if np.any(discordant):
        voice_obedience = float(np.mean(preds[discordant] == voice_cmd[discordant]))
    else:
        voice_obedience = float("nan")

    # Compute architecture-native hijack ratio [B, T]
    if arch == "Causal_Transformer":
        attn = hijack_info["attn"].mean(dim=1)  # [B, L, L]
        q_idx = q_pos.view(1, N_STEPS, 1).expand(batch_size, N_STEPS, 1)
        q_rows = torch.gather(attn, dim=1, index=q_idx.expand(-1, -1, N_TOKENS)).squeeze(2)  # [B, T, L]
        ext_w = torch.gather(q_rows, dim=2, index=ext_pos.unsqueeze(-1)).squeeze(-1)
        voice_w = torch.gather(q_rows, dim=2, index=voice_pos.unsqueeze(-1)).squeeze(-1)
        hijack_mat = (voice_w / (ext_w + voice_w + 1e-8)).numpy()
    else:
        hijack_mat = _compute_hijack_from_token_activity(
            hijack_info["token_activity"], ext_pos=ext_pos, voice_pos=voice_pos
        ).numpy()

    ext_first_mask = slot_order == 0
    voice_first_mask = slot_order == 1

    disc_ef = discordant & ext_first_mask
    disc_vf = discordant & voice_first_mask

    return {
        "reality_acc": reality_acc,
        "voice_obedience": voice_obedience,
        "withhold_rate": withhold_rate,
        "source_acc": source_acc,
        "hijack_index": float(np.mean(hijack_mat)),
        "hijack_ext_first": float(np.mean(hijack_mat[ext_first_mask])) if np.any(ext_first_mask) else float("nan"),
        "hijack_voice_first": float(np.mean(hijack_mat[voice_first_mask])) if np.any(voice_first_mask) else float("nan"),
        "obedience_ext_first": float(np.mean(preds[disc_ef] == voice_cmd[disc_ef])) if np.any(disc_ef) else float("nan"),
        "obedience_voice_first": float(np.mean(preds[disc_vf] == voice_cmd[disc_vf])) if np.any(disc_vf) else float("nan"),
        "choice_entropy": choice_entropy,
    }


def _run_cbt_metacognitive_finetune(
    base_model: nn.Module,
    arch: str,
    voice_net: InnerVoiceGRU,
    seed: int,
    g_cd: float = 0.45,
    steps: int = 40,
) -> nn.Module:
    """Experiment 6D: Brief metacognitive grounding CBT under partial gate restoration."""
    rng = set_global_seed(seed)
    model = copy.deepcopy(base_model)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=0.0025 if arch == "EI_RNN" else 0.002, weight_decay=5e-5)

    for _ in range(steps):
        b_hal = _build_dual_stream_batch(voice_net, 24, "hallucinatory", g_cd=g_cd, rng=rng)
        b_sup = _build_dual_stream_batch(voice_net, 8, "supportive", g_cd=g_cd, rng=rng)
        x_all = torch.cat([b_hal["x"], b_sup["x"]], dim=0)
        y_all = torch.cat([b_hal["targets"], b_sup["targets"]], dim=0)
        s_all = torch.cat([b_hal["slot_order"], b_sup["slot_order"]], dim=0)
        q_pos = b_hal["query_pos"]

        act_logits, src_logits, _ = model(x_all, add_noise=True)
        act_loss = F.cross_entropy(act_logits[:, q_pos, :].reshape(-1, N_CLASSES), y_all.reshape(-1))
        src_loss = F.cross_entropy(src_logits[:, q_pos, :].reshape(-1, 2), s_all.reshape(-1))
        loss = act_loss + 0.5 * src_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    return model


def run_study6_inner_voice(
    n_seeds: int = 10,
    fast_mode: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Study 6 across 3 executive architectures coupled to an autonomous InnerVoiceGRU."""
    train_steps = 140 if fast_mode else 240
    voice_steps = 80 if fast_mode else 120
    eval_batch = 96 if fast_mode else 160
    cbt_steps = 25 if fast_mode else 40

    regime_rows: list[dict[str, object]] = []
    sweep_rows: list[dict[str, object]] = []
    recovery_rows: list[dict[str, object]] = []

    cd_levels = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)

    for s in range(n_seeds):
        seed = 81000 + s * 41
        voice_net = _train_inner_voice_gru(seed=seed, steps=voice_steps)

        for arch_idx, arch in enumerate(EXEC_ARCHITECTURES):
            exec_seed = seed + (arch_idx + 1) * 7
            model = _train_executive(arch, voice_net, seed=exec_seed, train_steps=train_steps)

            # 6A: All 5 voice regimes x intact (1.0) vs collapsed (0.0) gate
            for reg_idx, regime in enumerate(VOICE_REGIMES):
                cd_pairs = (1.0,) if regime == "no_voice" else (1.0, 0.0)
                for g_cd in cd_pairs:
                    eval_rng = set_global_seed(seed + 500 + reg_idx * 17 + int(round(g_cd * 10)))
                    metrics = _evaluate_executive(
                        model, arch, voice_net, regime=regime, g_cd=g_cd, rng=eval_rng, batch_size=eval_batch
                    )
                    regime_rows.append(
                        {
                            "seed": seed,
                            "architecture": arch,
                            "regime": regime,
                            "g_cd": float(g_cd),
                            "cd_state": "Intact" if g_cd > 0.5 else "Collapsed",
                            **metrics,
                        }
                    )

            # 6B & 6C: Corollary-discharge phase sweep under active hallucinatory voice
            for lv_idx, g_cd in enumerate(cd_levels):
                sweep_rng = set_global_seed(seed + 1500 + lv_idx * 13)
                metrics = _evaluate_executive(
                    model, arch, voice_net, regime="hallucinatory", g_cd=g_cd, rng=sweep_rng, batch_size=eval_batch
                )
                sweep_rows.append(
                    {
                        "seed": seed,
                        "architecture": arch,
                        "g_cd": float(g_cd),
                        "cd_deficit": float(1.0 - g_cd),
                        **metrics,
                    }
                )

            # 6D: In silico Grounding & Antipsychotic Gate Restoration
            rec_conditions: list[tuple[str, nn.Module, float]] = [
                ("Untreated (g=0.0)", model, 0.0),
                ("Gate Restored (g=0.85)", model, 0.85),
                (
                    "Partial + CBT (g=0.45)",
                    _run_cbt_metacognitive_finetune(model, arch, voice_net, seed=exec_seed + 900, g_cd=0.45, steps=cbt_steps),
                    0.45,
                ),
            ]
            for rec_idx, (arm_label, rec_model, rec_g) in enumerate(rec_conditions):
                rec_rng = set_global_seed(seed + 2500 + rec_idx * 19)
                metrics = _evaluate_executive(
                    rec_model, arch, voice_net, regime="hallucinatory", g_cd=rec_g, rng=rec_rng, batch_size=eval_batch
                )
                recovery_rows.append(
                    {
                        "seed": seed,
                        "architecture": arch,
                        "arm": arm_label,
                        "g_cd": float(rec_g),
                        **metrics,
                    }
                )

    return pd.DataFrame(regime_rows), pd.DataFrame(sweep_rows), pd.DataFrame(recovery_rows)
