"""Study 1: In silico pharmacological and therapeutic intervention recovery."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import norm

from neurosim.networks import EIControlMLP, EIWorkingMemoryRNN
from neurosim.phenotypes import PHENOTYPES, PhenotypeConfig, set_global_seed
from neurosim.tasks.go_nogo import _generate_go_nogo_trials
from neurosim.tasks.rl_gridworld import (
    GRID_SIZE,
    ApproachAvoidanceGridworld,
    _compute_subjective_reward,
)
from neurosim.tasks.stroop_wm import (
    N_SYMBOLS,
    evaluate_nback_rnn,
    generate_nback_batch,
)


def _get_treatment_arms() -> list[tuple[str, str, PhenotypeConfig, PhenotypeConfig]]:
    """Return (arm_name, base_disorder, untreated_cfg, treated_cfg) specs."""
    mdd = PHENOTYPES["depression"]
    adhd = PHENOTYPES["adhd"]
    gad = PHENOTYPES["anxiety"]
    scz = PHENOTYPES["schizophrenia"]

    return [
        (
            "MDD + SSRI/DA",
            "depression",
            mdd,
            replace(
                mdd,
                name="mdd_treated",
                label="MDD + SSRI/DA",
                reward_sensitivity=0.98,
                punishment_sensitivity=1.02,
                lr_pos_scale=1.00,
                lr_neg_scale=1.00,
                discount_factor=0.94,
                policy_gain=0.98,
                weight_decay_scale=1.05,
                # Structural pruning developed prior to treatment persists
            ),
        ),
        (
            "ADHD + Stimulant",
            "adhd",
            adhd,
            replace(
                adhd,
                name="adhd_treated",
                label="ADHD + Stimulant",
                discount_factor=0.92,
                policy_gain=0.95,
                inhibitory_gain=0.96,
                synaptic_noise=0.03,
                wm_leak=0.03,
                salience_noise=0.01,
            ),
        ),
        (
            "GAD + Anxiolytic",
            "anxiety",
            gad,
            replace(
                gad,
                name="gad_treated",
                label="GAD + Anxiolytic",
                punishment_sensitivity=1.08,
                lr_neg_scale=1.05,
                risk_aversion=0.08,
                threat_bias=1.05,
                inhibitory_gain=1.05,
                policy_gain=0.96,
            ),
        ),
        (
            "SCZ + D2-Only",
            "schizophrenia",
            scz,
            replace(
                scz,
                name="scz_d2_only",
                label="SCZ + D2-Only",
                salience_noise=0.02,
                policy_gain=0.88,
                # GABAergic deficit (g_inh=0.45), synaptic_noise=0.16, wm_leak=0.20, pruning=0.35 remain
            ),
        ),
        (
            "SCZ + D2+GABA",
            "schizophrenia",
            scz,
            replace(
                scz,
                name="scz_d2_gaba",
                label="SCZ + D2+GABA",
                salience_noise=0.02,
                policy_gain=0.92,
                inhibitory_gain=1.00,
                synaptic_noise=0.03,
                wm_leak=0.03,
                # Structural pruning (pruning_rate=0.35) remains permanently locked on prune_mask
            ),
        ),
    ]


def _eval_gonogo_model(
    model: EIControlMLP, phen: PhenotypeConfig, rng: np.random.Generator, n_trials: int = 350
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        x_eval, y_eval = _generate_go_nogo_trials(n_trials, rng)
        logits = model(x_eval, add_noise=True)
        prepotent_go_bias = 0.12 + max(0.0, 1.0 - phen.inhibitory_gain) * 2.15
        vigor_shift = (phen.reward_sensitivity - 1.0) * 1.15
        scaled_logits = logits * (0.62 * phen.policy_gain)
        scaled_logits[:, 1] = scaled_logits[:, 1] + prepotent_go_bias + vigor_shift
        probs = F.softmax(scaled_logits, dim=-1)
        actions = torch.multinomial(probs, num_samples=1).squeeze(-1).numpy()
        y_np = y_eval.numpy()

    go_mask = y_np == 1
    nogo_mask = y_np == 0
    hit_rate = float(np.mean(actions[go_mask] == 1))
    comm_err = float(np.mean(actions[nogo_mask] == 1))
    h_adj = np.clip((actions[go_mask].sum() + 0.5) / (max(1, int(go_mask.sum())) + 1.0), 1e-4, 1.0 - 1e-4)
    fa_adj = np.clip((actions[nogo_mask].sum() + 0.5) / (max(1, int(nogo_mask.sum())) + 1.0), 1e-4, 1.0 - 1e-4)
    return {
        "d_prime": float(norm.ppf(h_adj) - norm.ppf(fa_adj)),
        "commission_error_rate": comm_err,
        "omission_error_rate": float(1.0 - hit_rate),
    }


def _train_and_intervene_gonogo(
    untreated: PhenotypeConfig,
    treated: PhenotypeConfig,
    seed: int,
    base_steps: int,
    adapt_steps: int,
) -> tuple[dict[str, float], dict[str, float]]:
    rng = set_global_seed(seed)
    model = EIControlMLP(8, 32, 2, untreated.synaptic_noise, untreated.inhibitory_gain)
    opt = torch.optim.Adam(model.parameters(), lr=0.012, weight_decay=2e-4 * untreated.weight_decay_scale)

    for step in range(base_steps):
        xb, yb = _generate_go_nogo_trials(64, rng)
        cw = torch.tensor([untreated.punishment_sensitivity, untreated.reward_sensitivity], dtype=torch.float32)
        loss = F.cross_entropy(model(xb, add_noise=True), yb, weight=cw)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == int(0.6 * base_steps) and untreated.pruning_rate > 0.0:
            model.apply_pruning(untreated.pruning_rate)
    if untreated.pruning_rate > 0.0:
        model.apply_pruning(untreated.pruning_rate)

    m_un = _eval_gonogo_model(model, untreated, rng)

    # Apply pharmacological modulation in-place while keeping existing prune_mask intact
    model.synaptic_noise = treated.synaptic_noise
    model.set_inhibitory_gain(treated.inhibitory_gain)
    model.train()
    opt_t = torch.optim.Adam(model.parameters(), lr=0.008, weight_decay=2e-4 * treated.weight_decay_scale)
    for _ in range(adapt_steps):
        xb, yb = _generate_go_nogo_trials(64, rng)
        cw = torch.tensor([treated.punishment_sensitivity, treated.reward_sensitivity], dtype=torch.float32)
        loss = F.cross_entropy(model(xb, add_noise=True), yb, weight=cw)
        opt_t.zero_grad()
        loss.backward()
        opt_t.step()

    m_tr = _eval_gonogo_model(model, treated, rng)
    return m_un, m_tr


def _train_and_intervene_nback(
    untreated: PhenotypeConfig,
    treated: PhenotypeConfig,
    seed: int,
    base_steps: int,
    adapt_steps: int,
) -> tuple[dict[str, float], dict[str, float]]:
    rng = set_global_seed(seed)
    model = EIWorkingMemoryRNN(
        N_SYMBOLS + 3,
        hidden_dim=32,
        output_dim=2,
        synaptic_noise=untreated.synaptic_noise,
        inhibitory_gain=untreated.inhibitory_gain,
        wm_leak=untreated.wm_leak,
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.012, weight_decay=6e-5 * untreated.weight_decay_scale)

    for step in range(base_steps):
        loads = (1,) if step < int(0.2 * base_steps) else ((1, 2) if step < int(0.45 * base_steps) else (1, 2, 3))
        loss = torch.tensor(0.0)
        for n in loads:
            xb, yb = generate_nback_batch(24, n, rng)
            logits, _ = model(xb, add_noise=True)
            loss = loss + F.cross_entropy(logits[:, n:, :].reshape(-1, 2), yb[:, n:].reshape(-1))
        loss = loss / len(loads)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == int(0.65 * base_steps) and untreated.pruning_rate > 0.0:
            model.apply_pruning(untreated.pruning_rate)
    if untreated.pruning_rate > 0.0:
        model.apply_pruning(untreated.pruning_rate)

    m_un, _ = evaluate_nback_rnn(model, rng, batch_size=96)

    # Apply intervention preserving prune_mask
    model.synaptic_noise = treated.synaptic_noise
    model.set_inhibitory_gain(treated.inhibitory_gain)
    model.wm_leak = treated.wm_leak
    model.train()
    opt_t = torch.optim.Adam(model.parameters(), lr=0.008, weight_decay=6e-5 * treated.weight_decay_scale)
    for _ in range(adapt_steps):
        loss = torch.tensor(0.0)
        for n in (1, 2, 3):
            xb, yb = generate_nback_batch(24, n, rng)
            logits, _ = model(xb, add_noise=True)
            loss = loss + F.cross_entropy(logits[:, n:, :].reshape(-1, 2), yb[:, n:].reshape(-1))
        loss = loss / 3.0
        opt_t.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_t.step()

    m_tr, _ = evaluate_nback_rnn(model, rng, batch_size=96)
    return m_un, m_tr


def _eval_gw(
    agent: EIControlMLP,
    env: ApproachAvoidanceGridworld,
    phen: PhenotypeConfig,
    rng: np.random.Generator,
    eval_eps: int = 35,
) -> dict[str, float]:
    agent.eval()
    rets, outcomes, dist_visits = [], {"goal": 0, "safe_shortcut": 0, "timeout": 0}, 0
    with torch.no_grad():
        for _ in range(eval_eps):
            obs = env.reset()
            ep_r, done = 0.0, False
            while not done:
                qv = agent(torch.from_numpy(obs).unsqueeze(0), add_noise=True).squeeze(0)
                probs = torch.softmax(qv * (3.2 * phen.policy_gain), dim=-1).numpy()
                act = int(rng.choice(4, p=probs))
                obs, obj_r, done, info = env.step(act)
                ep_r += obj_r
                if info["distractor_visit"]:
                    dist_visits += 1
            rets.append(ep_r)
            outcomes[str(info["outcome"])] += 1
    return {
        "mean_return": float(np.mean(rets)),
        "goal_rate": float(outcomes["goal"] / eval_eps),
        "safe_shortcut_rate": float(outcomes["safe_shortcut"] / eval_eps),
        "distractor_visit_rate": float(dist_visits / eval_eps),
    }


def _train_and_intervene_gridworld(
    untreated: PhenotypeConfig,
    treated: PhenotypeConfig,
    seed: int,
    base_eps: int,
    adapt_eps: int,
) -> tuple[dict[str, float], dict[str, float]]:
    rng = set_global_seed(seed)
    env = ApproachAvoidanceGridworld(rng=rng)
    obs_dim = GRID_SIZE * GRID_SIZE + 2
    agent = EIControlMLP(obs_dim, 32, 4, untreated.synaptic_noise, untreated.inhibitory_gain)
    target_net = copy.deepcopy(agent)
    target_net.eval()
    opt = torch.optim.Adam(agent.parameters(), lr=0.008, weight_decay=2e-4 * untreated.weight_decay_scale)
    buf: deque[tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=1200)

    def _run_phase(n_ep: int, phen: PhenotypeConfig, optimizer: torch.optim.Optimizer, prune_at: bool, es_frac: float = 0.40) -> None:
        for ep in range(n_ep):
            frac = min(1.0, ep / max(1.0, 0.80 * n_ep))
            eps = 0.60 - frac * (0.60 - 0.08)
            if ep < int(es_frac * n_ep):
                es_obs = env.reset(random_start=True)
                es_done = False
                while not es_done:
                    es_act = int(rng.integers(0, 4)) if rng.random() < max(0.35, eps) else int(
                        rng.choice(4, p=torch.softmax(agent(torch.from_numpy(es_obs).unsqueeze(0), add_noise=True).squeeze(0) * (3.0 * phen.policy_gain), dim=-1).detach().numpy())
                    )
                    es_next, es_or, es_done, es_info = env.step(es_act)
                    buf.append((es_obs, es_act, _compute_subjective_reward(es_or, es_info, phen, rng), es_next, 1.0 if es_done else 0.0))
                    es_obs = es_next

            obs, done = env.reset(random_start=False), False
            while not done:
                if rng.random() < eps:
                    act = int(rng.integers(0, 4))
                else:
                    with torch.no_grad():
                        qv = agent(torch.from_numpy(obs).unsqueeze(0), add_noise=True).squeeze(0)
                        act = int(rng.choice(4, p=torch.softmax(qv * (3.0 * phen.policy_gain), dim=-1).numpy()))
                nobs, obj_r, done, info = env.step(act)
                buf.append((obs, act, _compute_subjective_reward(obj_r, info, phen, rng), nobs, 1.0 if done else 0.0))
                obs = nobs

            if len(buf) >= 64:
                for _ in range(3):
                    idx = rng.choice(len(buf), size=64, replace=False)
                    batch = [buf[int(i)] for i in idx]
                    sb = torch.from_numpy(np.stack([b[0] for b in batch]))
                    ab = torch.tensor([b[1] for b in batch], dtype=torch.int64)
                    rb = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                    nsb = torch.from_numpy(np.stack([b[3] for b in batch]))
                    db = torch.tensor([b[4] for b in batch], dtype=torch.float32)
                    with torch.no_grad():
                        yt = rb + (1.0 - db) * phen.discount_factor * target_net(nsb, add_noise=False).max(dim=-1).values
                    qp = agent(sb, add_noise=True).gather(1, ab.unsqueeze(1)).squeeze(1)
                    err = yt - qp
                    w = torch.where(err.detach() >= 0, torch.full_like(err, phen.lr_pos_scale), torch.full_like(err, phen.lr_neg_scale))
                    loss = (w * (err ** 2)).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), 2.0)
                    optimizer.step()

            if (ep + 1) % 10 == 0:
                target_net.load_state_dict(agent.state_dict())
            if prune_at and ep == int(0.65 * n_ep) and phen.pruning_rate > 0.0:
                agent.apply_pruning(phen.pruning_rate)
                target_net.load_state_dict(agent.state_dict())

    _run_phase(base_eps, untreated, opt, prune_at=True, es_frac=0.40)
    if untreated.pruning_rate > 0.0:
        agent.apply_pruning(untreated.pruning_rate)
    m_un = _eval_gw(agent, env, untreated, rng)

    # Clear buffer of old subjective rewards so treated value function adapts under new neuromodulation
    buf.clear()
    agent.synaptic_noise = treated.synaptic_noise
    agent.set_inhibitory_gain(treated.inhibitory_gain)
    target_net.synaptic_noise = treated.synaptic_noise
    target_net.set_inhibitory_gain(treated.inhibitory_gain)
    agent.train()
    opt_t = torch.optim.Adam(agent.parameters(), lr=0.022, weight_decay=2e-4 * treated.weight_decay_scale)
    _run_phase(adapt_eps, treated, opt_t, prune_at=False, es_frac=0.45)
    m_tr = _eval_gw(agent, env, treated, rng)
    return m_un, m_tr


def run_therapy_recovery_study(
    n_seeds: int = 10,
    fast_mode: bool = False,
) -> pd.DataFrame:
    """Run Study 1 across Healthy Control baseline and 5 treatment arms."""
    gng_base, gng_adapt = (100, 40) if fast_mode else (140, 60)
    nb_base, nb_adapt = (150, 50) if fast_mode else (230, 80)
    gw_base, gw_adapt = (130, 80) if fast_mode else (200, 130)

    ctrl = PHENOTYPES["control"]
    rows: list[dict[str, object]] = []

    # Healthy Control reference
    for s in range(n_seeds):
        seed = 21000 + s * 37
        g_un, _ = _train_and_intervene_gonogo(ctrl, ctrl, seed + 1, gng_base, 0)
        n_un, _ = _train_and_intervene_nback(ctrl, ctrl, seed + 2, nb_base, 0)
        gw_un, _ = _train_and_intervene_gridworld(ctrl, ctrl, seed + 3, gw_base, 0)
        rows.append(
            {
                "arm": "Healthy Control",
                "base_disorder": "control",
                "stage": "Control",
                "seed": seed,
                **g_un,
                "nback_2_acc": n_un["nback_2_acc"],
                "nback_3_acc": n_un["nback_3_acc"],
                **gw_un,
            }
        )

    for arm_name, base_dis, un_cfg, tr_cfg in _get_treatment_arms():
        for s in range(n_seeds):
            seed = 21000 + s * 37
            g_un, g_tr = _train_and_intervene_gonogo(un_cfg, tr_cfg, seed + 1, gng_base, gng_adapt)
            n_un, n_tr = _train_and_intervene_nback(un_cfg, tr_cfg, seed + 2, nb_base, nb_adapt)
            gw_un, gw_tr = _train_and_intervene_gridworld(un_cfg, tr_cfg, seed + 3, gw_base, gw_adapt)

            for stage, gm, nm, gwm in (
                ("Untreated", g_un, n_un, gw_un),
                ("Treated", g_tr, n_tr, gw_tr),
            ):
                rows.append(
                    {
                        "arm": arm_name,
                        "base_disorder": base_dis,
                        "stage": stage,
                        "seed": seed,
                        **gm,
                        "nback_2_acc": nm["nback_2_acc"],
                        "nback_3_acc": nm["nback_3_acc"],
                        **gwm,
                    }
                )

    return pd.DataFrame(rows)
