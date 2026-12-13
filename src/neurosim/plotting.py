"""Publication-quality multi-panel visualizations (300 DPI PNG + vector PDF)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig_neurosim"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from neurosim.phenotypes import DISORDER_NAMES, PHENOTYPE_ORDER, PHENOTYPES
from neurosim.tasks.delay_discounting import DELAYS
from neurosim.tasks.rl_gridworld import (
    DISTRACTOR_TILES,
    GOAL_POS,
    GRID_SIZE,
    SAFE_SHORTCUT_POS,
    START_POS,
    THREAT_TILES,
)

SHORT_LABELS = {
    "control": "Control",
    "depression": "MDD",
    "adhd": "ADHD",
    "anxiety": "GAD",
    "schizophrenia": "SCZ",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_phenotypes(out_dir: Path) -> None:
    """Figure 1: Mechanistic neurocomputational parameter profiles across phenotypes."""
    _configure_style()
    param_specs = [
        ("reward_sensitivity", "Reward Gain ($\\rho_+$)"),
        ("punishment_sensitivity", "Punish. Gain ($\\rho_-$)"),
        ("lr_pos_scale", "LR+ Scale ($\\alpha_+$)"),
        ("lr_neg_scale", "LR- Scale ($\\alpha_-$)"),
        ("discount_factor", "Discount ($\\gamma$)"),
        ("policy_gain", "Policy Gain ($\\beta$)"),
        ("inhibitory_gain", "Inhib. Gain ($g_{\\mathrm{inh}}$)"),
        ("synaptic_noise", "Synaptic Noise ($\\sigma_{\\mathrm{syn}}$)"),
        ("wm_leak", "WM Leak ($\\lambda_{\\mathrm{wm}}$)"),
        ("pruning_rate", "Synaptic Pruning ($\\psi$)"),
        ("salience_noise", "Salience Noise ($\\sigma_{\\mathrm{sal}}$)"),
        ("risk_aversion", "Risk Aversion ($\\kappa$)"),
        ("threat_bias", "Threat Bias"),
    ]

    mat = np.zeros((len(PHENOTYPE_ORDER), len(param_specs)), dtype=np.float64)
    raw_mat = np.zeros_like(mat)
    for i, p in enumerate(PHENOTYPE_ORDER):
        cfg = PHENOTYPES[p]
        for j, (attr, _) in enumerate(param_specs):
            raw_mat[i, j] = float(getattr(cfg, attr))

    # Min-max normalize per parameter column for clean visual comparison, annotating raw values
    col_min = np.min(raw_mat, axis=0, keepdims=True)
    col_max = np.max(raw_mat, axis=0, keepdims=True)
    mat = (raw_mat - col_min) / np.where(col_max - col_min < 1e-8, 1.0, col_max - col_min)

    fig, (ax_hm, ax_bar) = plt.subplots(
        1, 2, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.85, 1.0]}
    )

    sns.heatmap(
        mat,
        ax=ax_hm,
        cmap="RdBu_r",
        center=0.5,
        cbar_kws={"label": "Normalized Parameter Range", "shrink": 0.85},
        linewidths=0.6,
        linecolor="white",
        xticklabels=[lbl for _, lbl in param_specs],
        yticklabels=[PHENOTYPES[p].label for p in PHENOTYPE_ORDER],
    )
    for i in range(raw_mat.shape[0]):
        for j in range(raw_mat.shape[1]):
            val = raw_mat[i, j]
            txt = f"{val:.2f}"
            txt_color = "white" if (mat[i, j] < 0.22 or mat[i, j] > 0.78) else "#1a1a1a"
            ax_hm.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=7.5, color=txt_color)

    ax_hm.set_title("A. Neurocomputational Phenotype Parameter Matrix")
    ax_hm.tick_params(axis="x", rotation=32)

    # Panel B: Core mechanistic axes (E/I ratio proxy vs. Reward/Punishment balance)
    x_pos = np.arange(len(PHENOTYPE_ORDER))
    width = 0.26
    rew_pun = [PHENOTYPES[p].reward_sensitivity / PHENOTYPES[p].punishment_sensitivity for p in PHENOTYPE_ORDER]
    ei_g = [PHENOTYPES[p].inhibitory_gain for p in PHENOTYPE_ORDER]
    noise_tot = [PHENOTYPES[p].synaptic_noise + PHENOTYPES[p].salience_noise for p in PHENOTYPE_ORDER]

    ax_bar.bar(x_pos - width, rew_pun, width, label="Reward / Punish. Ratio", color="#2B5C8F")
    ax_bar.bar(x_pos, ei_g, width, label="Inhibitory Gain ($g_{\\mathrm{inh}}$)", color="#2E8B57")
    ax_bar.bar(x_pos + width, noise_tot, width, label="Total Noise ($\\sigma_{\\mathrm{syn}}+\\sigma_{\\mathrm{sal}}$)", color="#C0392B")
    ax_bar.axhline(1.0, color="gray", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([SHORT_LABELS[p] for p in PHENOTYPE_ORDER])
    ax_bar.set_ylim(0.0, 1.78)
    ax_bar.set_ylabel("Parameter Value")
    ax_bar.set_title("B. Key Mechanistic Dissociation Axes")
    ax_bar.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig1_phenotypes")


def plot_fig2_cognitive_tasks(
    df: pd.DataFrame,
    bandit_curves: dict[str, np.ndarray],
    discount_curves: dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    """Figure 2: Suite A behavioral signatures across four classic cognitive/clinical tasks."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    palette = [PHENOTYPES[p].color for p in PHENOTYPE_ORDER]
    labels = [SHORT_LABELS[p] for p in PHENOTYPE_ORDER]

    # Panel A: Go/No-Go Commission Error vs. Omission Error + d' annotation
    ax = axes[0, 0]
    x = np.arange(len(PHENOTYPE_ORDER))
    w = 0.35
    comm_m = [df[df["phenotype"] == p]["commission_error_rate"].mean() for p in PHENOTYPE_ORDER]
    comm_s = [df[df["phenotype"] == p]["commission_error_rate"].std() for p in PHENOTYPE_ORDER]
    omis_m = [df[df["phenotype"] == p]["omission_error_rate"].mean() for p in PHENOTYPE_ORDER]
    omis_s = [df[df["phenotype"] == p]["omission_error_rate"].std() for p in PHENOTYPE_ORDER]

    ax.bar(x - w / 2, comm_m, w, yerr=comm_s, capsize=3, label="Commission Error (No-Go FA)", color="#E07A5F", alpha=0.9)
    ax.bar(x + w / 2, omis_m, w, yerr=omis_s, capsize=3, label="Omission Error (Go Miss)", color="#6C5B7B", alpha=0.9)
    for i, p in enumerate(PHENOTYPE_ORDER):
        dp = df[df["phenotype"] == p]["d_prime"].mean()
        ax.text(i, max(comm_m[i] + comm_s[i], omis_m[i] + omis_s[i]) + 0.03, f"$d'$={dp:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(max(comm_m), max(omis_m)) + 0.16)
    ax.set_ylabel("Error Rate")
    ax.set_title("A. Go/No-Go Inhibitory Control & Sensitivity ($d'$)")
    ax.legend(loc="upper left", frameon=True)

    # Panel B: Probabilistic Reversal Bandit adaptation curves
    ax = axes[0, 1]
    window = 12
    kernel = np.ones(window) / window
    for p in PHENOTYPE_ORDER:
        curves = bandit_curves[p]  # [n_seeds, n_trials]
        smoothed = np.array([np.convolve(c, kernel, mode="valid") for c in curves])
        mean_c = np.mean(smoothed, axis=0)
        sem_c = np.std(smoothed, axis=0) / np.sqrt(smoothed.shape[0])
        trials = np.arange(len(mean_c)) + window // 2
        ax.plot(trials, mean_c, color=PHENOTYPES[p].color, label=SHORT_LABELS[p], linewidth=1.9)
        ax.fill_between(trials, mean_c - 1.96 * sem_c, mean_c + 1.96 * sem_c, color=PHENOTYPES[p].color, alpha=0.14)
    for rev in (60, 120, 180):
        ax.axvline(rev, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.9)
    ax.set_ylim(0.2, 1.02)
    ax.set_xlabel("Trial (Reversals at 60, 120, 180)")
    ax.set_ylabel("Optimal Arm Selection Rate")
    ax.set_title("B. Probabilistic Reversal Bandit Adaptation")
    ax.legend(loc="lower right", ncol=2, frameon=True)

    # Panel C: Delay Discounting Indifference Curves
    ax = axes[1, 0]
    for p in PHENOTYPE_ORDER:
        ips = discount_curves[p]  # [n_seeds, 5]
        mean_ip = np.mean(ips, axis=0)
        sem_ip = np.std(ips, axis=0) / np.sqrt(ips.shape[0])
        k_mean = df[df["phenotype"] == p]["hyperbolic_k"].mean()
        ax.errorbar(
            DELAYS,
            mean_ip,
            yerr=1.96 * sem_ip,
            marker="o",
            markersize=4.5,
            capsize=3,
            color=PHENOTYPES[p].color,
            linewidth=1.8,
            label=f"{SHORT_LABELS[p]} ($k$={k_mean:.2f})",
        )
    ax.set_xlabel("Delay $D$ (steps)")
    ax.set_ylabel("Indifference Point (Value of $R_L=10$)")
    ax.set_title("C. Intertemporal Delay Discounting Curves")
    ax.legend(loc="upper right", frameon=True)

    # Panel D: N-Back Working Memory Load Degradation + Stroop Interference inset/bars
    ax = axes[1, 1]
    loads = np.array([1, 2, 3])
    for p in PHENOTYPE_ORDER:
        sub = df[df["phenotype"] == p]
        means = [sub["nback_1_acc"].mean(), sub["nback_2_acc"].mean(), sub["nback_3_acc"].mean()]
        sems = [
            sub["nback_1_acc"].std() / np.sqrt(len(sub)),
            sub["nback_2_acc"].std() / np.sqrt(len(sub)),
            sub["nback_3_acc"].std() / np.sqrt(len(sub)),
        ]
        stroop_c = sub["stroop_interference_cost"].mean()
        ax.errorbar(
            loads,
            means,
            yerr=1.96 * np.array(sems),
            marker="s",
            markersize=5,
            capsize=3,
            color=PHENOTYPES[p].color,
            linewidth=1.9,
            label=f"{SHORT_LABELS[p]} (Stroop={stroop_c:.2f})",
        )
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.9, label="Chance (0.50)")
    ax.set_xticks(loads)
    ax.set_xticklabels(["1-Back", "2-Back", "3-Back"])
    ax.set_ylim(0.42, 1.03)
    ax.set_xlabel("Working Memory Cognitive Load")
    ax.set_ylabel("RNN Match Accuracy")
    ax.set_title("D. N-Back Working Memory & Stroop Cost")
    ax.legend(loc="lower left", frameon=True, fontsize=7.6)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig2_cognitive_tasks")


def plot_fig3_rl_gridworld(
    df: pd.DataFrame,
    learning_curves: dict[str, np.ndarray],
    visitation_maps: dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    """Figure 3: RL Gridworld learning trajectories, strategy breakdown, and spatial maps."""
    _configure_style()
    fig = plt.figure(figsize=(13.4, 7.6))
    gs = fig.add_gridspec(
        2,
        6,
        height_ratios=[1.1, 1.0],
        width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 0.12],
        hspace=0.35,
        wspace=0.22,
    )

    # Top Left (cols 0-2): Learning curves
    ax_lc = fig.add_subplot(gs[0, :3])
    win = 15
    kern = np.ones(win) / win
    for p in PHENOTYPE_ORDER:
        curves = learning_curves[p]
        sm = np.array([np.convolve(c, kern, mode="valid") for c in curves])
        m = np.mean(sm, axis=0)
        sem = np.std(sm, axis=0) / np.sqrt(sm.shape[0])
        eps = np.arange(len(m)) + win // 2
        ax_lc.plot(eps, m, color=PHENOTYPES[p].color, label=PHENOTYPES[p].label, linewidth=2.0)
        ax_lc.fill_between(eps, m - 1.96 * sem, m + 1.96 * sem, color=PHENOTYPES[p].color, alpha=0.14)
    ax_lc.set_xlabel("Training Episode")
    ax_lc.set_ylabel("Objective Episode Return")
    ax_lc.set_title("A. EI-DQN Learning Trajectories (Approach-Avoidance Gridworld)")
    ax_lc.legend(loc="lower right", ncol=2, frameon=True)

    # Top Right (cols 3-5): Stacked strategy outcomes
    ax_st = fig.add_subplot(gs[0, 3:])
    x = np.arange(len(PHENOTYPE_ORDER))
    goal_r = np.array([df[df["phenotype"] == p]["goal_rate"].mean() for p in PHENOTYPE_ORDER])
    safe_r = np.array([df[df["phenotype"] == p]["safe_shortcut_rate"].mean() for p in PHENOTYPE_ORDER])
    time_r = np.array([df[df["phenotype"] == p]["timeout_rate"].mean() for p in PHENOTYPE_ORDER])

    ax_st.bar(x, goal_r, label="High Goal (+10)", color="#2E8B57")
    ax_st.bar(x, safe_r, bottom=goal_r, label="Safe Shortcut (+1.80)", color="#D4A017")
    ax_st.bar(x, time_r, bottom=goal_r + safe_r, label="Timeout / Wander", color="#7F8C8D")
    ax_st.set_xticks(x)
    ax_st.set_xticklabels([SHORT_LABELS[p] for p in PHENOTYPE_ORDER])
    ax_st.set_ylim(0, 1.08)
    ax_st.set_ylabel("Evaluation Episode Fraction")
    ax_st.set_title("B. Terminal Strategy Composition")
    ax_st.legend(loc="upper right", frameon=True, fontsize=7.8)

    # Bottom row: 5 equal-size spatial visitation heatmaps + dedicated colorbar axis
    vmax = max(float(np.max(visitation_maps[p])) for p in PHENOTYPE_ORDER)
    cbar_ax = fig.add_subplot(gs[1, 5])
    for idx, p in enumerate(PHENOTYPE_ORDER):
        ax_m = fig.add_subplot(gs[1, idx])
        vmap = visitation_maps[p]
        sns.heatmap(
            vmap,
            ax=ax_m,
            cmap="YlOrRd",
            vmin=0.0,
            vmax=max(0.5, vmax * 0.8),
            cbar=(idx == len(PHENOTYPE_ORDER) - 1),
            cbar_ax=cbar_ax if idx == len(PHENOTYPE_ORDER) - 1 else None,
            cbar_kws={"label": "Visits / Ep"} if idx == len(PHENOTYPE_ORDER) - 1 else None,
            square=True,
            xticklabels=False,
            yticklabels=False,
        )
        # Annotate landmarks
        ax_m.text(START_POS[1] + 0.5, START_POS[0] + 0.5, "S", ha="center", va="center", color="blue", fontweight="bold", fontsize=8)
        ax_m.text(SAFE_SHORTCUT_POS[1] + 0.5, SAFE_SHORTCUT_POS[0] + 0.5, "+1.8", ha="center", va="center", color="#111", fontweight="bold", fontsize=6.5)
        ax_m.text(GOAL_POS[1] + 0.5, GOAL_POS[0] + 0.5, "+10", ha="center", va="center", color="#0B5345", fontweight="bold", fontsize=7.5)
        for tr, tc in THREAT_TILES:
            ax_m.text(tc + 0.5, tr + 0.5, "X", ha="center", va="center", color="#8B0000", fontsize=7.5, fontweight="bold")
        for dr, dc in DISTRACTOR_TILES:
            ax_m.text(dc + 0.5, dr + 0.5, "D", ha="center", va="center", color="purple", fontsize=7.5, fontweight="bold")
        ax_m.set_title(f"{SHORT_LABELS[p]} Map", fontsize=9.5)

    _save_fig(fig, out_dir, "fig3_rl_gridworld")


def plot_fig4_weight_analysis(
    df: pd.DataFrame,
    weight_samples: dict[str, np.ndarray],
    counterfactual_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 4: RQ2 & RQ3 — Weight distributions, spectral geometry, PR, and counterfactuals."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))

    # Panel A: Recurrent weight distributions (KDE)
    ax = axes[0, 0]
    for p in PHENOTYPE_ORDER:
        w = weight_samples[p]
        nz = w[np.abs(w) > 1e-4]
        if len(nz) > 20:
            sns.kdeplot(nz, ax=ax, color=PHENOTYPES[p].color, label=SHORT_LABELS[p], linewidth=1.8, warn_singular=False)
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_xlim(-0.75, 0.75)
    ax.set_xlabel("Effective Recurrent Synaptic Weight $w_{ij}$")
    ax.set_ylabel("Density (Nonzero Weights)")
    ax.set_title("A. RNN E/I Weight Distributions")
    ax.legend(loc="upper right", frameon=True)

    # Panel B: Spectral Radius vs 2-Back Accuracy
    ax = axes[0, 1]
    for p in PHENOTYPE_ORDER:
        sub = df[df["phenotype"] == p]
        ax.scatter(
            sub["spectral_radius"],
            sub["nback_2_acc"],
            color=PHENOTYPES[p].color,
            label=SHORT_LABELS[p],
            s=42,
            alpha=0.82,
            edgecolors="white",
            linewidth=0.5,
        )
    ax.set_xlabel("Recurrent Spectral Radius $\\rho(W_{\\mathrm{rec}})$")
    ax.set_ylabel("2-Back Working Memory Accuracy")
    ax.set_title("B. Spectral Radius vs. Working Memory Performance")
    ax.legend(loc="lower left", frameon=True)

    # Panel C: Hidden-state Participation Ratio across loads
    ax = axes[1, 0]
    loads = np.array([1, 2, 3])
    for p in PHENOTYPE_ORDER:
        sub = df[df["phenotype"] == p]
        prs = [
            sub["participation_ratio_1back"].mean(),
            sub["participation_ratio_2back"].mean(),
            sub["participation_ratio_3back"].mean(),
        ]
        sems = [
            sub["participation_ratio_1back"].std() / np.sqrt(len(sub)),
            sub["participation_ratio_2back"].std() / np.sqrt(len(sub)),
            sub["participation_ratio_3back"].std() / np.sqrt(len(sub)),
        ]
        ax.errorbar(
            loads,
            prs,
            yerr=1.96 * np.array(sems),
            marker="o",
            capsize=3,
            color=PHENOTYPES[p].color,
            linewidth=1.9,
            label=SHORT_LABELS[p],
        )
    ax.set_xticks(loads)
    ax.set_xticklabels(["1-Back", "2-Back", "3-Back"])
    ax.set_xlabel("Cognitive Load")
    ax.set_ylabel("Effective Dimensionality (Participation Ratio)")
    ax.set_title("C. Hidden-State Dimensionality Shifts Across Load")
    ax.legend(loc="best", frameon=True)

    # Panel D: Counterfactual Weight-Only Perturbations on Healthy RNNs (2-Back & 3-Back)
    ax = axes[1, 1]
    pert_colors = {
        "Synaptic Pruning": "#C0392B",
        "Inhibitory Deficit": "#E07A5F",
        "Excitatory Attenuation": "#6C5B7B",
        "Weight Corruption": "#D4A017",
    }
    for pert_name, color in pert_colors.items():
        sub = counterfactual_df[counterfactual_df["perturbation"] == pert_name]
        # Normalize perturbation intensity [0..1] by step index (0=baseline -> 1=max perturbation)
        levels = sorted(sub["level"].unique())
        # For gain parameters (1.0 -> 0.15), reverse order so index 0 is baseline
        if pert_name in ("Inhibitory Deficit", "Excitatory Attenuation"):
            levels = sorted(levels, reverse=True)
        norm_intensity = np.linspace(0.0, 1.0, len(levels))
        acc_means = [sub[sub["level"] == lv]["nback_2_acc"].mean() for lv in levels]
        acc_sems = [sub[sub["level"] == lv]["nback_2_acc"].std() / np.sqrt(max(1, len(sub[sub["level"] == lv]))) for lv in levels]
        ax.errorbar(
            norm_intensity,
            acc_means,
            yerr=1.96 * np.array(acc_sems),
            marker="^",
            capsize=3,
            color=color,
            linewidth=1.9,
            label=pert_name,
        )
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Normalized Perturbation Intensity (0 = Intact Healthy RNN)")
    ax.set_ylabel("2-Back Accuracy (No Retraining)")
    ax.set_title("D. Counterfactual Weight-Only Perturbations")
    ax.legend(loc="lower left", frameon=True, fontsize=8.0)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig4_weight_analysis")


def plot_fig5_severity_sweep(sweep_df: pd.DataFrame, out_dir: Path) -> None:
    """Figure 5: Continuous severity dose-response trajectories (s = 0.0 to 1.5)."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0))
    metrics = [
        ("d_prime", "A. Go/No-Go Sensitivity ($d'$)", "Sensitivity $d'$"),
        ("cumulative_reward", "B. Reversal Bandit Cumulative Reward", "Cumulative Reward"),
        ("nback_2_acc", "C. 2-Back Working Memory Accuracy", "Accuracy"),
        ("goal_rate", "D. RL Gridworld High-Value Goal Rate", "Goal Attainment Rate"),
    ]

    for ax, (col, title, ylabel) in zip(axes.flat, metrics):
        for dis in DISORDER_NAMES:
            sub = sweep_df[sweep_df["disorder"] == dis]
            grouped = sub.groupby("severity")[col]
            sevs = grouped.mean().index.to_numpy()
            means = grouped.mean().to_numpy()
            sems = (grouped.std() / np.sqrt(grouped.count())).to_numpy()
            ax.plot(sevs, means, marker="o", markersize=4, color=PHENOTYPES[dis].color, label=SHORT_LABELS[dis], linewidth=1.9)
            ax.fill_between(sevs, means - 1.96 * sems, means + 1.96 * sems, color=PHENOTYPES[dis].color, alpha=0.14)
        ax.axvline(1.0, color="gray", linestyle="--", linewidth=0.9, label="Nominal ($s=1.0$)" if col == "d_prime" else None)
        ax.set_xlabel("Phenotype Severity $s$ (0 = Control)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if col == "d_prime":
            ax.legend(loc="lower left", ncol=2, frameon=True)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig5_severity_sweep")


def plot_fig6_behavioral_fingerprints(
    df: pd.DataFrame,
    feature_cols: list[str],
    sep_report: dict[str, object],
    out_dir: Path,
) -> None:
    """Figure 6: Standardized behavioral biomarker z-scores, PCA embedding, and CV confusion."""
    _configure_style()
    fig = plt.figure(figsize=(13.6, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.1, 0.95], wspace=0.30)

    # Panel A: Z-score heatmap relative to Healthy Control
    ax_z = fig.add_subplot(gs[0, 0])
    ctrl_sub = df[df["phenotype"] == "control"]
    ctrl_mean = ctrl_sub[feature_cols].mean()
    ctrl_std = ctrl_sub[feature_cols].std().replace(0.0, 1.0)

    z_mat = np.zeros((len(PHENOTYPE_ORDER), len(feature_cols)), dtype=np.float64)
    for i, p in enumerate(PHENOTYPE_ORDER):
        p_mean = df[df["phenotype"] == p][feature_cols].mean()
        z_mat[i, :] = np.clip(((p_mean - ctrl_mean) / ctrl_std).to_numpy(), -5.0, 5.0)

    pretty_feat = {
        "d_prime": "Go/No-Go d'",
        "commission_error_rate": "Commission Err",
        "rt_variability": "RT SD",
        "optimal_choice_rate": "Bandit Opt",
        "post_reversal_accuracy": "Post-Rev Acc",
        "perseverative_error_rate": "Persev Err",
        "auc": "Delay AUC",
        "stroop_interference_cost": "Stroop Cost",
        "nback_2_acc": "2-Back Acc",
        "nback_3_acc": "3-Back Acc",
        "goal_rate": "GW Goal Rate",
        "safe_shortcut_rate": "GW Safe Short",
        "spectral_radius": "Spectral Rad",
        "participation_ratio_2back": "Hidden PR",
    }

    sns.heatmap(
        z_mat.T,
        ax=ax_z,
        cmap="coolwarm",
        center=0.0,
        vmin=-4.0,
        vmax=4.0,
        xticklabels=[SHORT_LABELS[p] for p in PHENOTYPE_ORDER],
        yticklabels=[pretty_feat.get(f, f) for f in feature_cols],
        cbar_kws={"label": "$z$-score vs. Control"},
        linewidths=0.4,
        linecolor="white",
    )
    ax_z.set_title("A. Standardized Behavioral & Neural Fingerprints")

    # Panel B: 2D PCA subject embedding
    ax_pca = fig.add_subplot(gs[0, 1])
    coords = np.asarray(sep_report["pca_coords"])
    for p in PHENOTYPE_ORDER:
        mask = (df["phenotype"] == p).to_numpy()
        ax_pca.scatter(
            coords[mask, 0],
            coords[mask, 1],
            color=PHENOTYPES[p].color,
            label=SHORT_LABELS[p],
            s=46,
            alpha=0.88,
            edgecolors="white",
            linewidth=0.6,
        )
    ax_pca.set_xlabel(f"PC1 ({100 * sep_report['pca_var_pc1']:.1f}% var)")
    ax_pca.set_ylabel(f"PC2 ({100 * sep_report['pca_var_pc2']:.1f}% var)")
    ax_pca.set_title("B. PCA Phenotype Embedding")
    ax_pca.legend(loc="best", frameon=True, fontsize=7.8)

    # Panel C: 5-fold CV confusion matrix
    ax_cm = fig.add_subplot(gs[0, 2])
    cm = np.asarray(sep_report["confusion_matrix"])
    cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))
    cls_names = [SHORT_LABELS[c] for c in sep_report["class_names"]]
    sns.heatmap(
        cm_norm,
        ax=ax_cm,
        annot=cm,
        fmt="d",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        cbar=False,
        xticklabels=cls_names,
        yticklabels=cls_names,
    )
    ax_cm.set_xlabel("Predicted Phenotype")
    ax_cm.set_ylabel("True Phenotype")
    ax_cm.set_title(f"C. {sep_report['cv_folds']}-Fold CV (Acc={100 * sep_report['cv_accuracy']:.1f}%)")

    fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.14, wspace=0.34)
    _save_fig(fig, out_dir, "fig6_behavioral_fingerprints")
