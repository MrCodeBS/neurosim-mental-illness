"""Study 2: 2D comorbidity and E/I x pruning phase-transition landscapes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from neurosim.phenotypes import PHENOTYPES
from neurosim.tasks.go_nogo import run_go_nogo_task
from neurosim.tasks.rl_gridworld import run_rl_gridworld_task
from neurosim.tasks.stroop_wm import run_nback_task, run_stroop_task
from neurosim.weight_analysis import analyze_rnn_weights_and_states


def run_phase_landscapes_study(
    grid_size: int = 7,
    n_seeds: int = 4,
    fast_mode: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute 2D parameter phase diagrams for internalizing comorbidity and E/I x pruning."""
    ctrl = PHENOTYPES["control"]
    gng_steps = 100 if fast_mode else 140
    gw_eps = 140 if fast_mode else 200
    stroop_steps = 100 if fast_mode else 140
    nback_steps = 160 if fast_mode else 230

    # Landscape A: Internalizing Comorbidity Plane (reward_sensitivity x risk_aversion)
    rew_vals = np.linspace(0.40, 1.10, grid_size)
    risk_vals = np.linspace(0.00, 0.85, grid_size)
    rows_a: list[dict[str, float]] = []

    for r_val in rew_vals:
        for k_val in risk_vals:
            pun_val = float(1.0 + 1.2 * k_val)
            cfg = replace(
                ctrl,
                name=f"int_r{r_val:.2f}_k{k_val:.2f}",
                reward_sensitivity=float(r_val),
                risk_aversion=float(k_val),
                punishment_sensitivity=pun_val,
                lr_pos_scale=float(np.clip(0.45 + 0.55 * r_val, 0.4, 1.2)),
                lr_neg_scale=float(np.clip(1.0 + 0.65 * k_val, 0.9, 1.7)),
            )
            gw_goals, gw_short, gw_rets, gng_dp, gng_om = [], [], [], [], []
            for s in range(n_seeds):
                seed = 31000 + s * 43
                gw = run_rl_gridworld_task(cfg, seed=seed, n_episodes=gw_eps, eval_episodes=30)
                gng = run_go_nogo_task(cfg, seed=seed + 100, train_steps=gng_steps, eval_trials=280)
                gw_goals.append(float(gw["goal_rate"]))
                gw_short.append(float(gw["safe_shortcut_rate"]))
                gw_rets.append(float(gw["mean_return"]))
                gng_dp.append(float(gng["d_prime"]))
                gng_om.append(float(gng["omission_error_rate"]))

            rows_a.append(
                {
                    "reward_sensitivity": float(r_val),
                    "risk_aversion": float(k_val),
                    "punishment_sensitivity": pun_val,
                    "goal_rate": float(np.mean(gw_goals)),
                    "safe_shortcut_rate": float(np.mean(gw_short)),
                    "mean_return": float(np.mean(gw_rets)),
                    "d_prime": float(np.mean(gng_dp)),
                    "omission_error_rate": float(np.mean(gng_om)),
                }
            )

    # Landscape B: Cortical E/I x Structural Pruning Plane (inhibitory_gain x pruning_rate)
    inh_vals = np.linspace(0.35, 1.25, grid_size)
    prune_vals = np.linspace(0.00, 0.50, grid_size)
    rows_b: list[dict[str, float]] = []

    for g_val in inh_vals:
        for p_val in prune_vals:
            # Co-vary mild synaptic noise naturally as E/I drops below 1.0
            syn_n = float(np.clip(0.02 + max(0.0, 1.0 - g_val) * 0.14 + p_val * 0.10, 0.02, 0.22))
            cfg = replace(
                ctrl,
                name=f"ei_g{g_val:.2f}_p{p_val:.2f}",
                inhibitory_gain=float(g_val),
                pruning_rate=float(p_val),
                synaptic_noise=syn_n,
            )
            nb2, nb3, rho_list, stroop_costs = [], [], [], []
            for s in range(n_seeds):
                seed = 35000 + s * 47
                nb_m, rnn, hidden = run_nback_task(cfg, seed=seed, train_steps=nback_steps)
                w_m, _ = analyze_rnn_weights_and_states(rnn, hidden)
                st = run_stroop_task(cfg, seed=seed + 200, train_steps=stroop_steps, eval_trials=280)
                nb2.append(float(nb_m["nback_2_acc"]))
                nb3.append(float(nb_m["nback_3_acc"]))
                rho_list.append(float(w_m["spectral_radius"]))
                stroop_costs.append(float(st["stroop_interference_cost"]))

            rows_b.append(
                {
                    "inhibitory_gain": float(g_val),
                    "pruning_rate": float(p_val),
                    "nback_2_acc": float(np.mean(nb2)),
                    "nback_3_acc": float(np.mean(nb3)),
                    "spectral_radius": float(np.mean(rho_list)),
                    "stroop_interference_cost": float(np.mean(stroop_costs)),
                }
            )

    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)
