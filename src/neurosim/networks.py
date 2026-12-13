"""Biologically grounded Dale-constrained E/I neural network architectures."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EILinear(nn.Module):
    """Linear layer obeying Dale's principle (80% excitatory, 20% inhibitory units).

    Input units are partitioned into excitatory (+1) and inhibitory (-1) columns.
    Weight magnitudes are parameterized smoothly via softplus, scaled by a dynamic
    inhibitory gain `g_inh` on inhibitory columns, and masked by a synaptic pruning
    mask.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        excitatory_frac: float = 0.8,
        inhibitory_gain: float = 1.0,
        init_scale: float = 1.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.inhibitory_gain = float(inhibitory_gain)
        self.excitatory_gain = 1.0
        self.init_scale = float(init_scale)

        n_exc = max(1, min(in_features - 1, int(round(in_features * excitatory_frac))))
        signs = torch.ones(in_features, dtype=torch.float32)
        signs[n_exc:] = -1.0
        self.register_buffer("signs", signs)
        self.register_buffer("is_inhibitory", (signs < 0).float())
        self.register_buffer("prune_mask", torch.ones(out_features, in_features, dtype=torch.float32))

        self.raw_weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize nonnegative weight magnitudes balanced across E/I pools."""
        target_std = self.init_scale / math.sqrt(max(1, self.in_features))
        init_mag = torch.empty(self.out_features, self.in_features).uniform_(0.1 * target_std, 1.5 * target_std)
        # Scale inhibitory weights so 20% inhibitory neurons balance 80% excitatory ones
        inh_ratio = max(1.0, (self.signs > 0).sum().item() / max(1, (self.signs < 0).sum().item()))
        col_scale = torch.where(self.is_inhibitory > 0.5, inh_ratio * 0.85, 1.0)
        init_mag = init_mag * col_scale.unsqueeze(0)
        # Inverse softplus: log(exp(x) - 1)
        with torch.no_grad():
            self.raw_weight.copy_(torch.log(torch.expm1(init_mag.clamp_min(1e-4))))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def effective_weight(self) -> torch.Tensor:
        """Compute signed, gain-modulated, pruned weight matrix [out, in]."""
        mag = F.softplus(self.raw_weight)
        gain = torch.where(
            self.is_inhibitory > 0.5,
            torch.full_like(self.signs, self.inhibitory_gain),
            torch.full_like(self.signs, self.excitatory_gain),
        )
        return mag * (self.signs * gain).unsqueeze(0) * self.prune_mask

    @torch.no_grad()
    def apply_pruning(self, rate: float) -> float:
        """Prune the smallest-magnitude weights (excluding already pruned) and return sparsity."""
        rate = float(np.clip(rate, 0.0, 0.95))
        if rate <= 0.0:
            self.prune_mask.fill_(1.0)
            return 0.0
        mag = F.softplus(self.raw_weight).abs().flatten()
        k = int(math.floor(rate * mag.numel()))
        if k <= 0:
            self.prune_mask.fill_(1.0)
            return 0.0
        threshold = torch.kthvalue(mag, k).values
        mask = (F.softplus(self.raw_weight).abs() > threshold).float()
        self.prune_mask.copy_(mask)
        return float(1.0 - self.prune_mask.mean().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)


class EIControlMLP(nn.Module):
    """Feedforward cognitive-control network with E/I hidden layer and synaptic noise."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        synaptic_noise: float = 0.02,
        inhibitory_gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.synaptic_noise = float(synaptic_noise)
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.fc_ei = EILinear(hidden_dim, hidden_dim, inhibitory_gain=inhibitory_gain)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def set_inhibitory_gain(self, gain: float) -> None:
        self.fc_ei.inhibitory_gain = float(gain)

    def apply_pruning(self, rate: float) -> float:
        return self.fc_ei.apply_pruning(rate)

    def forward(self, x: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
        h = torch.tanh(self.fc_in(x))
        if add_noise and self.synaptic_noise > 0.0:
            h = h + torch.randn_like(h) * self.synaptic_noise
        h2 = torch.tanh(self.fc_ei(h))
        if add_noise and self.synaptic_noise > 0.0:
            h2 = h2 + torch.randn_like(h2) * (0.5 * self.synaptic_noise)
        return self.fc_out(h2)


class EIWorkingMemoryRNN(nn.Module):
    """Leaky E/I recurrent neural network for sequential N-back working memory."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 40,
        output_dim: int = 2,
        synaptic_noise: float = 0.02,
        inhibitory_gain: float = 1.0,
        wm_leak: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.synaptic_noise = float(synaptic_noise)
        self.wm_leak = float(wm_leak)

        self.w_in = nn.Linear(input_dim, hidden_dim, bias=False)
        self.w_rec = EILinear(
            hidden_dim,
            hidden_dim,
            inhibitory_gain=inhibitory_gain,
            init_scale=0.32,
            bias=True,
        )
        self.readout = nn.Linear(hidden_dim, output_dim)

    def set_inhibitory_gain(self, gain: float) -> None:
        self.w_rec.inhibitory_gain = float(gain)

    def set_excitatory_gain(self, gain: float) -> None:
        self.w_rec.excitatory_gain = float(gain)

    def apply_pruning(self, rate: float) -> float:
        return self.w_rec.apply_pruning(rate)

    def forward(
        self,
        x: torch.Tensor,
        add_noise: bool = True,
        weight_noise_std: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run RNN over sequence [batch, seq_len, input_dim].

        Returns:
            logits: [batch, seq_len, output_dim]
            states: [batch, seq_len, hidden_dim]
        """
        batch_size, seq_len, _ = x.shape
        h = torch.zeros(batch_size, self.hidden_dim, device=x.device, dtype=x.dtype)
        w_rec_eff = self.w_rec.effective_weight()
        if weight_noise_std > 0.0:
            w_rec_eff = w_rec_eff + torch.randn_like(w_rec_eff) * weight_noise_std

        retention = 1.0 - float(np.clip(self.wm_leak, 0.0, 0.85))
        states = []
        for t in range(seq_len):
            pre = self.w_in(x[:, t, :]) + F.linear(h, w_rec_eff, self.w_rec.bias)
            if add_noise and self.synaptic_noise > 0.0:
                pre = pre + torch.randn_like(pre) * self.synaptic_noise
            h = retention * torch.tanh(pre)
            states.append(h)

        states_tensor = torch.stack(states, dim=1)
        logits = self.readout(states_tensor)
        return logits, states_tensor


class NeuralActorCritic(nn.Module):
    """PyTorch Actor-Critic network with E/I control trunk for Gridworld RL."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 32,
        synaptic_noise: float = 0.02,
        inhibitory_gain: float = 1.0,
        policy_gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.synaptic_noise = float(synaptic_noise)
        self.policy_gain = float(policy_gain)

        self.encoder = nn.Linear(obs_dim, hidden_dim)
        self.ei_layer = EILinear(hidden_dim, hidden_dim, inhibitory_gain=inhibitory_gain)
        self.policy_head = nn.Linear(hidden_dim, n_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def apply_pruning(self, rate: float) -> float:
        return self.ei_layer.apply_pruning(rate)

    def forward(
        self, obs: torch.Tensor, add_noise: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.encoder(obs))
        if add_noise and self.synaptic_noise > 0.0:
            h = h + torch.randn_like(h) * self.synaptic_noise
        h = torch.tanh(self.ei_layer(h))
        if add_noise and self.synaptic_noise > 0.0:
            h = h + torch.randn_like(h) * (0.5 * self.synaptic_noise)
        logits = self.policy_head(h) * self.policy_gain
        value = self.value_head(h).squeeze(-1)
        return logits, value
