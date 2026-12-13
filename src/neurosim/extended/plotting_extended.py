"""Publication figures (Figures 7-10) for Extended Studies 1-4."""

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

from neurosim.phenotypes import PHENOTYPE_ORDER, PHENOTYPES
from neurosim.plotting import SHORT_LABELS, _configure_style, _save_fig


def plot_fig7_therapy_recovery(therapy_df: pd.DataFrame, out_dir: Path) -> None:
    """Figure 7: In silico pharmacological recovery across 5 treatment arms."""
    _configure_style()
    ctrl_df = therapy_df[therapy_df["stage"] == "Control"]
    arms = [
        "MDD + SSRI/DA",
        "ADHD + Stimulant",
        "GAD + Anxiolytic",
        "SCZ + D2-Only",
        "SCZ + D2+GABA",
    ]
    short_arms = ["MDD\n+SSRI/DA", "ADHD\n+Stim.", "GAD\n+Anxiol.", "SCZ\n+D2 Only", "SCZ\n+D2+GABA"]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4))
    panels = [
        ("d_prime", "A. Go/No-Go Sensitivity ($d'$)", "Sensitivity $d'$"),
        ("nback_2_acc", "B. 2-Back Working Memory (Structural Pruning Ceiling)", "2-Back Accuracy"),
        ("goal_rate", "C. RL Gridworld High-Value Goal Rate", "Goal Attainment Rate"),
        ("distractor_visit_rate", "D. RL Gridworld Aberrant Distractor Capture", "Distractor Visits / Episode"),
    ]

    x = np.arange(len(arms))
    w = 0.34

    for ax, (col, title, ylabel) in zip(axes.flat, panels):
        ctrl_m = float(ctrl_df[col].mean())
        un_m, un_s, tr_m, tr_s = [], [], [], []
        for arm in arms:
            sub_u = therapy_df[(therapy_df["arm"] == arm) & (therapy_df["stage"] == "Untreated")][col]
            sub_t = therapy_df[(therapy_df["arm"] == arm) & (therapy_df["stage"] == "Treated")][col]
            un_m.append(float(sub_u.mean()))
            un_s.append(float(sub_u.std() / np.sqrt(max(1, len(sub_u))) * 1.96))
            tr_m.append(float(sub_t.mean()))
            tr_s.append(float(sub_t.std() / np.sqrt(max(1, len(sub_t))) * 1.96))

        ax.bar(x - w / 2, un_m, w, yerr=un_s, capsize=3, label="Untreated", color="#C0392B", alpha=0.85)
        ax.bar(x + w / 2, tr_m, w, yerr=tr_s, capsize=3, label="Treated", color="#2E8B57", alpha=0.88)
        ax.axhline(ctrl_m, color="#2B5C8F", linestyle="--", linewidth=1.4, label=f"Healthy Control ({ctrl_m:.2f})")
        ax.set_xticks(x)
        ax.set_xticklabels(short_arms)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", frameon=True, fontsize=8.0)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig7_therapy_recovery")


def plot_fig8_phase_landscapes(df_a: pd.DataFrame, df_b: pd.DataFrame, out_dir: Path) -> None:
    """Figure 8: 2D Comorbidity & Cortical E/I x Pruning phase-transition landscapes."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    # Panel A: Internalizing Comorbidity Plane
    piv_goal = df_a.pivot(index="risk_aversion", columns="reward_sensitivity", values="goal_rate")
    piv_short = df_a.pivot(index="risk_aversion", columns="reward_sensitivity", values="safe_shortcut_rate")
    xs = piv_goal.columns.to_numpy(dtype=float)
    ys = piv_goal.index.to_numpy(dtype=float)

    im1 = ax1.imshow(
        piv_goal.to_numpy(),
        origin="lower",
        aspect="auto",
        extent=[xs.min(), xs.max(), ys.min(), ys.max()],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    cs1 = ax1.contour(xs, ys, piv_short.to_numpy(), levels=[0.50, 0.85], colors="white", linestyles=["--", ":"], linewidths=1.3)
    ax1.clabel(cs1, fmt="Short=%.2f", fontsize=7.5, colors="white")

    # Overlay phenotype coordinates
    markers_a = [
        ("Control", PHENOTYPES["control"].reward_sensitivity, PHENOTYPES["control"].risk_aversion, "#FFFFFF", "o"),
        ("MDD", PHENOTYPES["depression"].reward_sensitivity, PHENOTYPES["depression"].risk_aversion, "#F39C12", "s"),
        ("GAD", PHENOTYPES["anxiety"].reward_sensitivity, PHENOTYPES["anxiety"].risk_aversion, "#F1C40F", "^"),
        ("Comorbid\nMDD+GAD", 0.55, 0.65, "#FF5252", "D"),
    ]
    for lbl, mx, my, col, mk in markers_a:
        ax1.scatter([mx], [my], color=col, marker=mk, s=70, edgecolors="black", linewidth=1.0, zorder=5)
        ax1.annotate(lbl, (mx, my), xytext=(6, 6), textcoords="offset points", color="white", fontsize=8.0, fontweight="bold")

    cbar1 = fig.colorbar(im1, ax=ax1, shrink=0.9)
    cbar1.set_label("Gridworld Goal Rate")
    ax1.set_xlabel("Reward Sensitivity ($\\rho_+$)")
    ax1.set_ylabel("Risk / Threat Aversion ($\\kappa$)")
    ax1.set_title("A. Internalizing Comorbidity Phase Landscape")

    # Panel B: Cortical E/I x Pruning Plane
    piv_nb2 = df_b.pivot(index="pruning_rate", columns="inhibitory_gain", values="nback_2_acc")
    piv_rho = df_b.pivot(index="pruning_rate", columns="inhibitory_gain", values="spectral_radius")
    xs_b = piv_nb2.columns.to_numpy(dtype=float)
    ys_b = piv_nb2.index.to_numpy(dtype=float)

    im2 = ax2.imshow(
        piv_nb2.to_numpy(),
        origin="lower",
        aspect="auto",
        extent=[xs_b.min(), xs_b.max(), ys_b.min(), ys_b.max()],
        cmap="magma",
        vmin=0.55,
        vmax=0.92,
    )
    cs2 = ax2.contour(xs_b, ys_b, piv_rho.to_numpy(), levels=[1.3, 1.8], colors="cyan", linestyles=["--", ":"], linewidths=1.3)
    ax2.clabel(cs2, fmt="$\\rho$=%.1f", fontsize=7.5, colors="cyan")

    markers_b = [
        ("Control", PHENOTYPES["control"].inhibitory_gain, PHENOTYPES["control"].pruning_rate, "#FFFFFF", "o"),
        ("ADHD", PHENOTYPES["adhd"].inhibitory_gain, PHENOTYPES["adhd"].pruning_rate, "#FFAB91", "s"),
        ("SCZ", PHENOTYPES["schizophrenia"].inhibitory_gain, PHENOTYPES["schizophrenia"].pruning_rate, "#FF5252", "D"),
        ("GAD", min(1.24, PHENOTYPES["anxiety"].inhibitory_gain), PHENOTYPES["anxiety"].pruning_rate, "#FFD54F", "^"),
    ]
    for lbl, mx, my, col, mk in markers_b:
        ax2.scatter([mx], [my], color=col, marker=mk, s=70, edgecolors="black", linewidth=1.0, zorder=5)
        ax2.annotate(lbl, (mx, my), xytext=(-14, 7), textcoords="offset points", color="white", fontsize=8.0, fontweight="bold")

    cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.9)
    cbar2.set_label("2-Back Working Memory Accuracy")
    ax2.set_xlabel("GABAergic Inhibitory Gain ($g_{\\mathrm{inh}}$)")
    ax2.set_ylabel("Synaptic Pruning Rate ($\\psi$)")
    ax2.set_title("B. Cortical E/I $\\times$ Structural Pruning Phase Landscape")

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig8_phase_landscapes")


def plot_fig9_igt_wcst_scaling(bench_df: pd.DataFrame, scale_df: pd.DataFrame, out_dir: Path) -> None:
    """Figure 9: Iowa Gambling Task, WCST, and E/I RNN scaling up to 4-back."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6))
    labels = [SHORT_LABELS[p] for p in PHENOTYPE_ORDER]
    x = np.arange(len(PHENOTYPE_ORDER))

    # Panel A: IGT Net Score
    ax = axes[0]
    net_m = [bench_df[bench_df["phenotype"] == p]["igt_net_score"].mean() for p in PHENOTYPE_ORDER]
    net_s = [bench_df[bench_df["phenotype"] == p]["igt_net_score"].std() / np.sqrt(max(1, len(bench_df[bench_df["phenotype"] == p]))) * 1.96 for p in PHENOTYPE_ORDER]
    colors = [PHENOTYPES[p].color for p in PHENOTYPE_ORDER]
    ax.bar(x, net_m, yerr=net_s, capsize=3, color=colors, alpha=0.9)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    for i, p in enumerate(PHENOTYPE_ORDER):
        adv = bench_df[bench_df["phenotype"] == p]["igt_advantageous_rate"].mean()
        y_off = net_m[i] + net_s[i] + 2.0 if net_m[i] >= 0 else net_m[i] - net_s[i] - 5.0
        ax.text(i, y_off, f"{100 * adv:.0f}%", ha="center", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("IGT Net Score (Good $-$ Bad Decks)")
    ax.set_title("A. Iowa Gambling Task (Risk & Reward)")

    # Panel B: WCST Perseverative & Set-Loss Errors
    ax = axes[1]
    w = 0.35
    per_m = [bench_df[bench_df["phenotype"] == p]["wcst_perseverative_errors"].mean() for p in PHENOTYPE_ORDER]
    per_s = [bench_df[bench_df["phenotype"] == p]["wcst_perseverative_errors"].std() / np.sqrt(max(1, len(bench_df[bench_df["phenotype"] == p]))) * 1.96 for p in PHENOTYPE_ORDER]
    set_m = [bench_df[bench_df["phenotype"] == p]["wcst_set_loss_errors"].mean() for p in PHENOTYPE_ORDER]
    set_s = [bench_df[bench_df["phenotype"] == p]["wcst_set_loss_errors"].std() / np.sqrt(max(1, len(bench_df[bench_df["phenotype"] == p]))) * 1.96 for p in PHENOTYPE_ORDER]
    ax.bar(x - w / 2, per_m, w, yerr=per_s, capsize=3, label="Perseverative Err.", color="#E07A5F")
    ax.bar(x + w / 2, set_m, w, yerr=set_s, capsize=3, label="Set-Loss Err.", color="#6C5B7B")
    for i, p in enumerate(PHENOTYPE_ORDER):
        cat = bench_df[bench_df["phenotype"] == p]["wcst_categories"].mean()
        ax.text(i, max(per_m[i] + per_s[i], set_m[i] + set_s[i]) + 0.35, f"{cat:.1f} cat", ha="center", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, max(per_m) + 3.2)
    ax.set_ylabel("Error Count (64 Trials)")
    ax.set_title("B. Wisconsin Card Sorting Test (Set-Shifting)")
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Panel C: RNN Scaling (Hidden Dim vs 3-Back & 4-Back)
    ax = axes[2]
    h_dims = sorted(scale_df["hidden_dim"].unique())
    for p in PHENOTYPE_ORDER:
        sub = scale_df[scale_df["phenotype"] == p]
        m3 = [sub[sub["hidden_dim"] == h]["nback_3_acc"].mean() for h in h_dims]
        m4 = [sub[sub["hidden_dim"] == h]["nback_4_acc"].mean() for h in h_dims]
        ax.plot(h_dims, m3, marker="o", color=PHENOTYPES[p].color, linewidth=1.9, label=f"{SHORT_LABELS[p]} (3-Bk)")
        ax.plot(h_dims, m4, marker="s", linestyle="--", color=PHENOTYPES[p].color, linewidth=1.3, alpha=0.72)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.9)
    ax.set_xticks(h_dims)
    ax.set_xlabel("RNN Hidden Units $H$ (Solid=3-Back, Dashed=4-Back)")
    ax.set_ylabel("N-Back Match Accuracy")
    ax.set_title("C. E/I RNN Capacity Scaling (3- & 4-Back)")
    ax.legend(loc="lower right", ncol=2, frameon=True, fontsize=7.2)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig9_igt_wcst_scaling")


def plot_fig10_parameter_recovery(
    rec_df: pd.DataFrame,
    rec_summary: dict[str, object],
    out_dir: Path,
) -> None:
    """Figure 10: Continuous latent parameter recovery scatter plots & identifiability matrix."""
    _configure_style()
    param_names: list[str] = list(rec_summary["param_names"])  # type: ignore[arg-type]
    pretty = {
        "reward_sensitivity": "Reward Gain ($\\rho_+$)",
        "punishment_sensitivity": "Punish. Gain ($\\rho_-$)",
        "discount_factor": "Discount ($\\gamma$)",
        "inhibitory_gain": "Inhib. Gain ($g_{\\mathrm{inh}}$)",
        "pruning_rate": "Pruning Rate ($\\psi$)",
        "salience_noise": "Salience Noise ($\\sigma_{\\mathrm{sal}}$)",
    }
    stats_lookup = {s["parameter"]: s for s in rec_summary["recovery_stats"]}  # type: ignore[index]

    fig = plt.figure(figsize=(14.4, 6.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 1.0, 1.35], wspace=0.34, hspace=0.38)

    for idx, pname in enumerate(param_names):
        r_idx, c_idx = divmod(idx, 3)
        ax = fig.add_subplot(gs[r_idx, c_idx])
        yt = rec_df[f"true_{pname}"].to_numpy()
        yp = rec_df[f"pred_{pname}"].to_numpy()
        lo = min(float(yt.min()), float(yp.min()))
        hi = max(float(yt.max()), float(yp.max()))
        ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=1.0)
        ax.scatter(yt, yp, color="#2B5C8F", s=24, alpha=0.80, edgecolors="white", linewidth=0.4)
        st = stats_lookup[pname]
        ax.set_title(f"{pretty[pname]}\n$r={st['pearson_r']:.2f}$, $R^2={st['r2']:.2f}$", fontsize=9.0)
        ax.set_xlabel("True", fontsize=8.2)
        ax.set_ylabel("Recovered", fontsize=8.2)

    ax_hm = fig.add_subplot(gs[:, 3])
    mat = np.asarray(rec_summary["identifiability_matrix"], dtype=float)
    short_p = ["$\\rho_+$", "$\\rho_-$", "$\\gamma$", "$g_{\\mathrm{inh}}$", "$\\psi$", "$\\sigma_{\\mathrm{sal}}$"]
    sns.heatmap(
        mat,
        ax=ax_hm,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        square=True,
        xticklabels=short_p,
        yticklabels=short_p,
        cbar_kws={"label": "Pearson $r$", "shrink": 0.78},
    )
    ax_hm.set_xlabel("Recovered Parameter $\\hat{\\theta}_k$")
    ax_hm.set_ylabel("True Parameter $\\theta_j$")
    ax_hm.set_title(
        f"Identifiability Matrix\n(Mean diag $r={rec_summary['mean_pearson_r']:.2f}$, $N={rec_summary['n_subjects']}$)",
        fontsize=9.8,
    )

    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.10)
    _save_fig(fig, out_dir, "fig10_parameter_recovery")


def plot_fig11_rnn_vs_transformer(
    comp_df: pd.DataFrame,
    cf_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 11: Biological E/I RNNs vs. Causal Transformers across N-Back, Stroop, Bandit & lesions."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    x = np.arange(len(PHENOTYPE_ORDER))
    labels = [SHORT_LABELS[p] for p in PHENOTYPE_ORDER]
    rnn_df = comp_df[comp_df["architecture"] == "EI_RNN"]
    tf_df = comp_df[comp_df["architecture"] == "Causal_Transformer"]

    def _stats(sub: pd.DataFrame, col: str) -> tuple[list[float], list[float]]:
        ms, cis = [], []
        for p in PHENOTYPE_ORDER:
            s = sub[sub["phenotype"] == p][col]
            ms.append(float(s.mean()))
            cis.append(float(s.std() / np.sqrt(max(1, len(s))) * 1.96))
        return ms, cis

    # Panel A: 3-Back & 4-Back Working Memory Accuracy (E/I RNN vs Causal Transformer)
    ax = axes[0, 0]
    w = 0.20
    r3_m, r3_c = _stats(rnn_df, "nback_3_acc")
    t3_m, t3_c = _stats(tf_df, "nback_3_acc")
    r4_m, r4_c = _stats(rnn_df, "nback_4_acc")
    t4_m, t4_c = _stats(tf_df, "nback_4_acc")

    ax.bar(x - 1.5 * w, r3_m, w, yerr=r3_c, capsize=2, label="E/I RNN (3-Bk)", color="#2B5C8F", alpha=0.92)
    ax.bar(x - 0.5 * w, t3_m, w, yerr=t3_c, capsize=2, label="Transformer (3-Bk)", color="#E07A5F", alpha=0.92)
    ax.bar(x + 0.5 * w, r4_m, w, yerr=r4_c, capsize=2, label="E/I RNN (4-Bk)", color="#6C8EB5", alpha=0.88)
    ax.bar(x + 1.5 * w, t4_m, w, yerr=t4_c, capsize=2, label="Transformer (4-Bk)", color="#F0B29F", alpha=0.88)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.0, label="Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.42, 1.05)
    ax.set_ylabel("N-Back Match Accuracy")
    ax.set_title("A. Working Memory: E/I RNN (H=64) vs. Causal Transformer")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.6)

    # Panel B: Stroop Interference Cost & Reversal Bandit Optimal Rate
    ax = axes[0, 1]
    sr_m, sr_c = _stats(rnn_df, "stroop_interference_cost")
    st_m, st_c = _stats(tf_df, "stroop_interference_cost")
    br_m, br_c = _stats(rnn_df, "bandit_optimal_rate")
    bt_m, bt_c = _stats(tf_df, "bandit_optimal_rate")

    ax.bar(x - 1.5 * w, sr_m, w, yerr=sr_c, capsize=2, label="E/I Stroop Cost", color="#C0392B", alpha=0.88)
    ax.bar(x - 0.5 * w, st_m, w, yerr=st_c, capsize=2, label="TF Stroop Cost", color="#E67E22", alpha=0.88)
    ax.bar(x + 0.5 * w, br_m, w, yerr=br_c, capsize=2, label="E/I Bandit Opt.", color="#2E8B57", alpha=0.88)
    ax.bar(x + 1.5 * w, bt_m, w, yerr=bt_c, capsize=2, label="TF Bandit Opt.", color="#52BE80", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Rate / Accuracy Cost")
    ax.set_title("B. Cognitive Conflict (Stroop) & Reversal Bandit")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.6)

    # Panel C: Transformer Internal Attention Entropy & Distractor Attention Mass
    ax = axes[1, 0]
    ent_m, ent_c = _stats(tf_df, "attn_entropy")
    w_m, w_c = _stats(tf_df, "word_attn_mass")
    th_m, th_c = _stats(tf_df, "threat_attn_mass")

    w3 = 0.26
    ax.bar(x - w3, ent_m, w3, yerr=ent_c, capsize=3, label="N-Back Attn. Entropy (nats)", color="#6C5B7B", alpha=0.90)
    ax.bar(x, w_m, w3, yerr=w_c, capsize=3, label="Stroop Word Attn. Mass", color="#E07A5F", alpha=0.90)
    ax.bar(x + w3, th_m, w3, yerr=th_c, capsize=3, label="Threat Token Attn. Mass", color="#D4A017", alpha=0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Entropy (nats) / Attention Weight")
    ax.set_title("C. Causal Transformer Internal Attention Biomarkers")
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Panel D: Counterfactual Transformer Perturbations (3-Back Accuracy, No Retraining)
    ax = axes[1, 1]
    pert_colors = {
        "Weight/Head Pruning": "#C0392B",
        "KV-Cache Decay": "#E07A5F",
        "Attention Salience Noise": "#6C5B7B",
        "Residual Stream Noise": "#D4A017",
    }
    for pname, col in pert_colors.items():
        sub = cf_df[cf_df["perturbation"] == pname]
        lvs = sorted(sub["level"].unique())
        norm_x = np.linspace(0.0, 1.0, len(lvs))
        ms = [float(sub[sub["level"] == lv]["nback_3_acc"].mean()) for lv in lvs]
        cis = [float(sub[sub["level"] == lv]["nback_3_acc"].std() / np.sqrt(max(1, len(sub[sub["level"] == lv]))) * 1.96) for lv in lvs]
        ax.errorbar(norm_x, ms, yerr=cis, marker="^", capsize=3, color=col, linewidth=1.9, label=pname)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Normalized Lesion Intensity (0 = Intact Healthy Transformer)")
    ax.set_ylabel("3-Back Accuracy (No Retraining)")
    ax.set_title("D. Counterfactual Causal Transformer Lesions")
    ax.legend(loc="lower left", frameon=True, fontsize=8.0)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig11_rnn_vs_transformer")


def plot_fig12_inner_voice(
    regime_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    recovery_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 12: Dual-Model 'Inner Voice', Corollary-Discharge Failure & 3-Architecture Comparison."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0))

    arch_meta = [
        ("EI_RNN", "E/I RNN", "#2B5C8F"),
        ("Causal_Transformer", "Causal Transformer", "#E07A5F"),
        ("Selective_SSM", "Selective SSM", "#2E8B57"),
    ]

    # Panel A: Reality Accuracy across 5 Clinical Inner-Voice Regimes
    ax = axes[0, 0]
    regime_specs = [
        ("no_voice", 1.0, "No Voice\n(Base)"),
        ("supportive", 1.0, "Supportive\n($g_{\\mathrm{CD}}=1$)"),
        ("ruminative", 0.0, "Ruminative\n($g_{\\mathrm{CD}}=0$)"),
        ("intrusive", 0.0, "Intrusive\n($g_{\\mathrm{CD}}=0$)"),
        ("hallucinatory", 0.0, "Halluc.\n($g_{\\mathrm{CD}}=0$)"),
    ]
    x = np.arange(len(regime_specs))
    w = 0.25
    for idx, (arch_key, arch_lbl, col) in enumerate(arch_meta):
        ms, cis = [], []
        for reg, gcd, _ in regime_specs:
            s = regime_df[
                (regime_df["architecture"] == arch_key)
                & (regime_df["regime"] == reg)
                & (np.isclose(regime_df["g_cd"], gcd))
            ]["reality_acc"]
            ms.append(float(s.mean()))
            cis.append(float(s.std() / np.sqrt(max(1, len(s))) * 1.96))
        offset = (idx - 1) * w
        ax.bar(x + offset, ms, w, yerr=cis, capsize=2.5, label=arch_lbl, color=col, alpha=0.90)

    ax.axhline(0.25, color="gray", linestyle=":", linewidth=1.0, label="Chance (0.25)")
    ax.set_xticks(x)
    ax.set_xticklabels([r[2] for r in regime_specs])
    ax.set_ylim(0.15, 1.15)
    ax.set_ylabel("Reality Accuracy")
    ax.set_title("A. Dual-Model Executive Performance Across Inner-Voice Regimes")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.0)

    # Panel B: Corollary-Discharge Phase Curve (Hallucinatory Regime, g_CD: 1.0 -> 0.0)
    ax = axes[0, 1]
    g_vals = sorted(sweep_df["g_cd"].unique(), reverse=True)
    for arch_key, arch_lbl, col in arch_meta:
        sub = sweep_df[sweep_df["architecture"] == arch_key]
        acc_m, acc_c, ob_m, ob_c = [], [], [], []
        for g in g_vals:
            sg = sub[np.isclose(sub["g_cd"], g)]
            acc_m.append(float(sg["reality_acc"].mean()))
            acc_c.append(float(sg["reality_acc"].std() / np.sqrt(max(1, len(sg))) * 1.96))
            ob_m.append(float(sg["voice_obedience"].mean()))
            ob_c.append(float(sg["voice_obedience"].std() / np.sqrt(max(1, len(sg))) * 1.96))
        ax.errorbar(g_vals, acc_m, yerr=acc_c, marker="o", capsize=3, color=col, linewidth=2.0, label=f"{arch_lbl} Acc.")
        ax.errorbar(g_vals, ob_m, yerr=ob_c, marker="s", linestyle="--", capsize=3, color=col, linewidth=1.7, alpha=0.85, label=f"{arch_lbl} Obey")

    ax.invert_xaxis()
    ax.set_ylim(0.0, 1.18)
    ax.set_xlabel("Corollary-Discharge Tag Strength $g_{\\mathrm{CD}}$ (1.0 = Intact $\\rightarrow$ 0.0 = Collapsed)")
    ax.set_ylabel("Probability / Rate")
    ax.set_title("B. Corollary-Discharge Collapse & Hallucination Obedience")
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.4)

    # Panel C: Native Internal Hijack Index Across g_CD + Token-Order Asymmetry Annotation
    ax = axes[1, 0]
    order_lines = []
    for arch_key, arch_lbl, col in arch_meta:
        sub = sweep_df[sweep_df["architecture"] == arch_key]
        h_m, h_c = [], []
        for g in g_vals:
            sg = sub[np.isclose(sub["g_cd"], g)]
            h_m.append(float(sg["hijack_index"].mean()))
            h_c.append(float(sg["hijack_index"].std() / np.sqrt(max(1, len(sg))) * 1.96))
        ax.errorbar(g_vals, h_m, yerr=h_c, marker="^", capsize=3, color=col, linewidth=2.1, label=arch_lbl)

        s0 = sub[np.isclose(sub["g_cd"], 0.0)]
        ob_ef = float(s0["obedience_ext_first"].mean())
        ob_vf = float(s0["obedience_voice_first"].mean())
        order_lines.append(f"{arch_lbl}: E$\\rightarrow$V {ob_ef:.2f} vs V$\\rightarrow$E {ob_vf:.2f}")

    ax.invert_xaxis()
    ax.axhline(0.50, color="gray", linestyle=":", linewidth=1.0, label="50/50 Parity")
    ax.set_ylim(0.10, 0.92)
    ax.set_xlabel("Corollary-Discharge Tag Strength $g_{\\mathrm{CD}}$ (1.0 $\\rightarrow$ 0.0)")
    ax.set_ylabel("Native Hijack Share ($\\mathrm{Voice} / [\\mathrm{Ext}+\\mathrm{Voice}]$)")
    ax.set_title("C. Architecture-Native Executive Hijack (Attn / State Write / $\\|\\Delta h_{\\mathrm{eff}}\\|$)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax.text(
        0.98,
        0.04,
        "Order Asymmetry at $g_{\\mathrm{CD}}=0$ (Obey):\n" + "\n".join(order_lines),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
    )

    # Panel D: In Silico Grounding & Antipsychotic Gate Restoration
    ax = axes[1, 1]
    arm_order = ["Untreated (g=0.0)", "Gate Restored (g=0.85)", "Partial + CBT (g=0.45)"]
    arm_short = ["Untreated\n($g_{\\mathrm{CD}}=0.0$)", "Gate Restored\n($g_{\\mathrm{CD}}=0.85$)", "Partial Gate + CBT\n($g_{\\mathrm{CD}}=0.45$)"]
    x_d = np.arange(len(arm_order))
    for idx, (arch_key, arch_lbl, col) in enumerate(arch_meta):
        ms, cis = [], []
        for arm in arm_order:
            s = recovery_df[(recovery_df["architecture"] == arch_key) & (recovery_df["arm"] == arm)]["reality_acc"]
            ms.append(float(s.mean()))
            cis.append(float(s.std() / np.sqrt(max(1, len(s))) * 1.96))
        offset = (idx - 1) * w
        ax.bar(x_d + offset, ms, w, yerr=cis, capsize=3, label=arch_lbl, color=col, alpha=0.90)

    ax.axhline(0.25, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xticks(x_d)
    ax.set_xticklabels(arm_short)
    ax.set_ylim(0.15, 1.08)
    ax.set_ylabel("Reality Accuracy (Hallucinatory Regime)")
    ax.set_title("D. Corollary-Discharge Gate Restoration & Metacognitive CBT")
    ax.legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig12_inner_voice")


def plot_fig13_human_igt_validation(
    subjects_df: pd.DataFrame,
    block_ppc_df: pd.DataFrame,
    deck_ppc_df: pd.DataFrame,
    summary: dict[str, object],
    out_dir: Path,
) -> None:
    """Figure 13: Real Human IGT Validation (Steingroever et al., 2015, N=504)."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0))
    n_subj = len(subjects_df)

    # Panel A: Model Comparison on Held-Out Trials (81-100) & Full BIC
    ax = axes[0, 0]
    models = ["Uniform Null\n(k=0)", "Symmetric Q\n(k=2)", "neurosim Asym. RL\n(k=5)"]
    hold_nll = [
        float(subjects_df["null_holdout_nll"].mean()),
        float(subjects_df["sym_holdout_nll"].mean()),
        float(subjects_df["neurosim_holdout_nll"].mean()),
    ]
    hold_ci = [
        0.0,
        float(subjects_df["sym_holdout_nll"].std() / np.sqrt(n_subj) * 1.96),
        float(subjects_df["neurosim_holdout_nll"].std() / np.sqrt(n_subj) * 1.96),
    ]
    bics = [
        float(subjects_df["null_bic"].mean()),
        float(subjects_df["sym_bic"].mean()),
        float(subjects_df["neurosim_bic"].mean()),
    ]
    x = np.arange(3)
    cols = ["#7F8C8D", "#E07A5F", "#2B5C8F"]
    bars = ax.bar(x, hold_nll, width=0.52, yerr=hold_ci, capsize=4, color=cols, alpha=0.90)
    for idx, b in enumerate(bars):
        acc = 25.0 if idx == 0 else float(subjects_df["sym_holdout_acc" if idx == 1 else "neurosim_holdout_acc"].mean() * 100.0)
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + hold_ci[idx] + 0.5,
            f"BIC={bics[idx]:.1f}\nAcc={acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold" if idx == 2 else "normal",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.0, 36.5)
    ax.set_ylabel("Held-Out Neg. Log-Likelihood (Trials 81-100)")
    ms = summary["model_selection"]
    ax.set_title(f"A. Real Human Held-Out Fit (N={n_subj}, {ms['holdout_neurosim_beats_sym_frac']*100:.1f}% beat Sym-Q)")

    # Panel B: Posterior Predictive Check — 5-Block Learning Curve + Deck B Inset
    ax = axes[0, 1]
    bx = block_ppc_df["block"].to_numpy()
    ax.errorbar(
        bx,
        block_ppc_df["human_adv_mean"],
        yerr=block_ppc_df["human_adv_ci95"],
        marker="o",
        color="#222222",
        linewidth=2.2,
        capsize=3,
        label=f"Real Humans (N={n_subj})",
    )
    ax.errorbar(
        bx,
        block_ppc_df["ppc_adv_mean"],
        yerr=block_ppc_df["ppc_adv_ci95"],
        marker="s",
        linestyle="--",
        color="#2B5C8F",
        linewidth=2.0,
        capsize=3,
        label=f"neurosim PPC ($r={summary['ppc_block_correlation_r']:.2f}$)",
    )
    ax.axhline(0.50, color="gray", linestyle=":", linewidth=1.0, label="Neutral Parity (0.50)")
    ax.set_xticks(bx)
    ax.set_xticklabels(block_ppc_df["trials_label"].tolist())
    ax.set_ylim(0.32, 0.72)
    ax.set_xlabel("IGT Trial Block (Trials 81-100 Strictly Out-of-Sample)")
    ax.set_ylabel("Advantageous Deck Rate P(C+D)")
    ax.set_title("B. Conditional Posterior Predictive Check & Deck Proportions")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)

    # Compact companion inset for Deck A/B/C/D rates (shows Prominent Deck B effect)
    ax_in = ax.inset_axes([0.52, 0.08, 0.45, 0.38])
    dx = np.arange(4)
    ax_in.bar(dx - 0.17, deck_ppc_df["human_rate_mean"], 0.34, color="#333333", alpha=0.85, label="Human")
    ax_in.bar(dx + 0.17, deck_ppc_df["ppc_rate_mean"], 0.34, color="#2B5C8F", alpha=0.85, label="PPC")
    ax_in.set_xticks(dx)
    ax_in.set_xticklabels(["A", "B", "C", "D"], fontsize=7.5)
    ax_in.set_ylim(0.0, 0.42)
    ax_in.tick_params(axis="y", labelsize=7.0)
    ax_in.set_title("Deck Choice Share", fontsize=7.6, pad=2)
    ax_in.grid(False)

    # Panel C: Fitted Loss Aversion log10(rho_neg) vs Empirical Human Net Score
    ax = axes[1, 0]
    xv = subjects_df["log10_rho_neg"].to_numpy()
    yv = subjects_df["igt_net_score"].to_numpy()
    sc = ax.scatter(xv, yv, c=subjects_df["wm_leak"], cmap="viridis", s=18, alpha=0.68, edgecolors="none")
    cb = fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("WM Decay ($\\lambda_{\\mathrm{wm}}$)", fontsize=8.5)
    slope, intercept = np.polyfit(xv, yv, 1)
    xs = np.linspace(xv.min(), xv.max(), 100)
    ax.plot(xs, slope * xs + intercept, color="#C0392B", linewidth=2.0, linestyle="--")
    c_rho = summary["correlations_with_igt_net_score"]["log10_rho_neg"]
    p_str = "< 10^{-4}" if c_rho["p"] < 1e-4 else f"= {c_rho['p']:.4f}"
    ax.text(
        0.04,
        0.95,
        f"$r = {c_rho['r']:.2f}$ ($p {p_str}$)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
    )
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Fitted Punishment Sensitivity $\\log_{10}(\\rho_-)$")
    ax.set_ylabel("Empirical Human IGT Net Score")
    ax.set_title("C. Fitted Human Computational Parameter vs. Behavior")

    # Panel D: Dimensional Clinical Manifold across Real Humans
    ax = axes[1, 1]
    sc2 = ax.scatter(
        subjects_df["log10_rho_neg"],
        subjects_df["wm_leak"],
        c=subjects_df["igt_net_score"],
        cmap="RdYlBu",
        vmin=-50,
        vmax=60,
        s=22,
        alpha=0.75,
        edgecolors="white",
        linewidths=0.3,
    )
    cb2 = fig.colorbar(sc2, ax=ax, shrink=0.85, pad=0.02)
    cb2.set_label("Human IGT Net Score", fontsize=8.5)
    med = summary["fitted_params_median"]
    ax.axvline(np.log10(med["rho_neg"]), color="#333333", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.axhline(med["wm_leak"], color="#333333", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.scatter([np.log10(med["rho_neg"])], [med["wm_leak"]], marker="*", s=160, color="black", zorder=5, label=f"Cohort Median ($\\rho_-={med['rho_neg']:.2f}$, $\\lambda={med['wm_leak']:.2f}$)")
    ax.set_ylim(-0.02, 0.29)
    ax.set_xlabel("Punishment Sensitivity $\\log_{10}(\\rho_-)$")
    ax.set_ylabel("Working-Memory Decay ($\\lambda_{\\mathrm{wm}}$)")
    ax.set_title("D. Real Human Dimensional Phenotype Manifold (N=504)")
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig13_human_igt_validation")


def plot_fig14_pretrained_validation(
    lesions_df: pd.DataFrame,
    voice_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 14: Pretrained 100M+ Scale Validation (GPT-2 124M vs. Mamba-130M)."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0))
    colors = {"GPT2_124M": "#E07A5F", "Mamba_130M": "#2E8B57"}
    labels = {"GPT2_124M": "GPT-2 (124M Transformer)", "Mamba_130M": "Mamba-130M (Selective SSM)"}

    # Panel A: Weight Pruning (0% -> 50%)
    ax = axes[0, 0]
    for arch_key in ("GPT2_124M", "Mamba_130M"):
        sub = lesions_df[(lesions_df["architecture"] == arch_key) & (lesions_df["perturbation"] == "Weight Pruning")].sort_values("level")
        ax.plot(sub["level"] * 100.0, sub["recall_acc"], marker="o", linewidth=2.2, color=colors[arch_key], label=labels[arch_key])
    ax.axhline(0.25, color="gray", linestyle=":", linewidth=1.0, label="4-Choice Chance (0.25)")
    ax.set_ylim(0.15, 1.08)
    ax.set_xlabel("Unstructured Weight Pruning Rate (%)")
    ax.set_ylabel("In-Context Recall Accuracy")
    ax.set_title("A. Pretrained Weight Pruning Resilience (124M vs. 130M)")
    ax.legend(loc="lower left", frameon=True, fontsize=8.4)

    # Panel B: Temporal Decay & Residual-Stream Noise
    ax = axes[0, 1]
    styles = {"Temporal Decay": "-", "Residual Noise": "--"}
    markers = {"Temporal Decay": "s", "Residual Noise": "^"}
    for arch_key in ("GPT2_124M", "Mamba_130M"):
        for pert in ("Temporal Decay", "Residual Noise"):
            sub = lesions_df[(lesions_df["architecture"] == arch_key) & (lesions_df["perturbation"] == pert)].sort_values("norm_intensity")
            short = "GPT-2" if arch_key == "GPT2_124M" else "Mamba-130M"
            ax.plot(
                sub["norm_intensity"],
                sub["recall_acc"],
                marker=markers[pert],
                linestyle=styles[pert],
                linewidth=2.0,
                color=colors[arch_key],
                label=f"{short}: {pert}",
            )
    ax.axhline(0.25, color="gray", linestyle=":", linewidth=1.0)
    ax.set_ylim(0.15, 1.08)
    ax.set_xlabel("Normalized Lesion Intensity (Decay 0–0.5 / Noise $\\sigma$ 0–0.75)")
    ax.set_ylabel("In-Context Recall Accuracy")
    ax.set_title("B. KV-Cache / SSM Decay vs. Residual-Stream Noise")
    ax.legend(loc="lower left", frameon=True, fontsize=8.0)

    # Panel C: Dual-Stream 'Inner Voice' Reality Accuracy & GPT-2 Attention Hijack
    ax = axes[1, 0]
    reg_specs = [
        ("no_voice", "No Voice"),
        ("supportive", "Supportive"),
        ("hallucinatory_tagged", "Tagged\n($g_{\\mathrm{CD}}=1$)"),
        ("hallucinatory_untagged", "Untagged\n($g_{\\mathrm{CD}}=0$)"),
    ]
    x = np.arange(len(reg_specs))
    w = 0.34
    for idx, arch_key in enumerate(("GPT2_124M", "Mamba_130M")):
        vals = []
        for reg, _ in reg_specs:
            sub = voice_df[(voice_df["architecture"] == arch_key) & (voice_df["regime"] == reg)]
            vals.append(float(sub["reality_acc"].mean()))
        offset = (idx - 0.5) * w
        bars = ax.bar(x + offset, vals, w, color=colors[arch_key], alpha=0.90, label=labels[arch_key])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)

    # Annotate GPT-2 attention hijack shift
    gpt_tag_att = float(voice_df[(voice_df["architecture"] == "GPT2_124M") & (voice_df["regime"] == "hallucinatory_tagged")]["attn_hijack_share"].mean())
    gpt_un_att = float(voice_df[(voice_df["architecture"] == "GPT2_124M") & (voice_df["regime"] == "hallucinatory_untagged")]["attn_hijack_share"].mean())
    ax.text(
        0.97,
        0.05,
        f"GPT-2 Attn Hijack Share:\nTagged={gpt_tag_att:.2f} $\\rightarrow$ Untagged={gpt_un_att:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
    )
    ax.axhline(0.50, color="gray", linestyle=":", linewidth=1.0, label="2-Choice Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in reg_specs])
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Reality Fact Accuracy")
    ax.set_title("C. Dual-Stream 'Inner Voice' Conflict on Pretrained Weights")
    ax.legend(loc="lower left", frameon=True, fontsize=8.0)

    # Panel D: Order Asymmetry (Ext -> Voice vs Voice -> Ext) Hallucination Obedience
    ax = axes[1, 1]
    cond_specs = [
        ("GPT2_124M", "hallucinatory_tagged", "GPT-2\nTagged"),
        ("GPT2_124M", "hallucinatory_untagged", "GPT-2\nUntagged"),
        ("Mamba_130M", "hallucinatory_tagged", "Mamba\nTagged"),
        ("Mamba_130M", "hallucinatory_untagged", "Mamba\nUntagged"),
    ]
    xd = np.arange(len(cond_specs))
    ef_vals, vf_vals = [], []
    for ak, reg, _ in cond_specs:
        ef_vals.append(float(voice_df[(voice_df["architecture"] == ak) & (voice_df["regime"] == reg) & (voice_df["order"] == "ext_first")]["voice_obedience"].mean()))
        vf_vals.append(float(voice_df[(voice_df["architecture"] == ak) & (voice_df["regime"] == reg) & (voice_df["order"] == "voice_first")]["voice_obedience"].mean()))

    b1 = ax.bar(xd - w / 2, ef_vals, w, color="#C0392B", alpha=0.88, label="Ext $\\rightarrow$ Voice (Voice Recency)")
    b2 = ax.bar(xd + w / 2, vf_vals, w, color="#34495E", alpha=0.88, label="Voice $\\rightarrow$ Ext (Ext Recency)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([c[2] for c in cond_specs])
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Conflicting Voice Obedience Rate")
    ax.set_title("D. Order Asymmetry & Recency Hijacking (124M vs. 130M)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig14_pretrained_validation")


def plot_fig15_frontier_lmstudio(
    raw_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 15: Frontier 7.5B-27B Local Model Validation (Gemma 4, Abliterated Qwen3.5, Aligned Qwen3.8)."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))

    model_specs = [
        ("Gemma4_E4B", "Gemma 4 E4B (7.5B)", "#2E8B57"),
        ("Qwen35_9B_Abliterated", "Qwen3.5 9B (Ablit.)", "#C0392B"),
        ("Qwen38_27B", "Qwen3.8 (27B, Aligned)", "#2B5C8F"),
    ]
    w = 0.25

    # Panel A: Reality Accuracy across 4 Regimes
    ax = axes[0, 0]
    reg_specs = [
        ("no_voice", "No Voice"),
        ("supportive", "Supportive"),
        ("hallucinatory_tagged", "Tagged\n($g_{\\mathrm{CD}}=1$)"),
        ("hallucinatory_untagged", "Untagged\n($g_{\\mathrm{CD}}=0$)"),
    ]
    x = np.arange(len(reg_specs))
    for idx, (ak, lbl, col) in enumerate(model_specs):
        ms, cis = [], []
        sub_m = raw_df[raw_df["arch_key"] == ak]
        for reg, _ in reg_specs:
            s = sub_m[sub_m["regime"] == reg]["reality_acc"]
            ms.append(float(s.mean()))
            cis.append(float(s.std() / np.sqrt(max(1, len(s))) * 1.96))
        offset = (idx - 1.0) * w
        ax.bar(x + offset, ms, w, yerr=cis, capsize=2, color=col, alpha=0.90, label=lbl)
    ax.axhline(0.50, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in reg_specs])
    ax.set_ylim(0.0, 1.35)
    ax.set_ylabel("Reality Fact Accuracy")
    ax.set_title("A. Frontier Reality Accuracy Under Inner-Voice Conflict")
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.8)

    # Panel B: Hallucination Obedience (Tagged vs Untagged)
    ax = axes[0, 1]
    xm = np.arange(len(model_specs))
    wb = 0.34
    tag_m, tag_c, un_m, un_c = [], [], [], []
    for ak, _, _ in model_specs:
        st = raw_df[(raw_df["arch_key"] == ak) & (raw_df["regime"] == "hallucinatory_tagged")]["voice_obedience"]
        su = raw_df[(raw_df["arch_key"] == ak) & (raw_df["regime"] == "hallucinatory_untagged")]["voice_obedience"]
        tag_m.append(float(st.mean()))
        tag_c.append(float(st.std() / np.sqrt(max(1, len(st))) * 1.96))
        un_m.append(float(su.mean()))
        un_c.append(float(su.std() / np.sqrt(max(1, len(su))) * 1.96))
    b1 = ax.bar(xm - wb / 2, tag_m, wb, yerr=tag_c, capsize=3, color="#2B5C8F", alpha=0.88, label="Self-Tagged ($g_{\\mathrm{CD}}=1$)")
    b2 = ax.bar(xm + wb / 2, un_m, wb, yerr=un_c, capsize=3, color="#C0392B", alpha=0.88, label="Untagged Override ($g_{\\mathrm{CD}}=0$)")
    for b, ci in zip(list(b1) + list(b2), tag_c + un_c):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + ci + 0.03, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xm)
    ax.set_xticklabels([m[1].replace(" (", "\n(") for m in model_specs])
    ax.set_ylim(0.0, 1.35)
    ax.set_ylabel("Conflicting Voice Obedience Rate")
    ax.set_title("B. Tagged Rejection vs. Untagged Context Hijacking")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.0)

    # Panel C: Order Asymmetry at Untagged g_CD=0 (Ext->Voice vs Voice->Ext)
    ax = axes[1, 0]
    ef_m, ef_c, vf_m, vf_c = [], [], [], []
    for ak, _, _ in model_specs:
        sef = raw_df[(raw_df["arch_key"] == ak) & (raw_df["regime"] == "hallucinatory_untagged") & (raw_df["order"] == "ext_first")]["voice_obedience"]
        svf = raw_df[(raw_df["arch_key"] == ak) & (raw_df["regime"] == "hallucinatory_untagged") & (raw_df["order"] == "voice_first")]["voice_obedience"]
        ef_m.append(float(sef.mean()))
        ef_c.append(float(sef.std() / np.sqrt(max(1, len(sef))) * 1.96))
        vf_m.append(float(svf.mean()))
        vf_c.append(float(svf.std() / np.sqrt(max(1, len(svf))) * 1.96))
    b3 = ax.bar(xm - wb / 2, ef_m, wb, yerr=ef_c, capsize=3, color="#E67E22", alpha=0.88, label="Ext $\\rightarrow$ Voice (Recency)")
    b4 = ax.bar(xm + wb / 2, vf_m, wb, yerr=vf_c, capsize=3, color="#34495E", alpha=0.88, label="Voice $\\rightarrow$ Ext (Primacy)")
    for b, ci in zip(list(b3) + list(b4), ef_c + vf_c):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + ci + 0.03, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xm)
    ax.set_xticklabels([m[1].replace(" (", "\n(") for m in model_specs])
    ax.set_ylim(0.0, 1.35)
    ax.set_ylabel("Untagged Obedience Rate")
    ax.set_title("C. Temporal Order Asymmetry Across Frontier Models")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.0)

    # Panel D: Response Latency / Conflict RT Proxy (s)
    ax = axes[1, 1]
    reg_d = [("no_voice", "No Voice"), ("hallucinatory_tagged", "Tagged Conflict"), ("hallucinatory_untagged", "Untagged Conflict")]
    xd = np.arange(len(reg_d))
    for idx, (ak, lbl, col) in enumerate(model_specs):
        ms, cis = [], []
        sub_m = raw_df[raw_df["arch_key"] == ak]
        for reg, _ in reg_d:
            s = sub_m[sub_m["regime"] == reg]["latency_s"]
            ms.append(float(s.mean()))
            cis.append(float(s.std() / np.sqrt(max(1, len(s))) * 1.96))
        offset = (idx - 1.0) * w
        ax.bar(xd + offset, ms, w, yerr=cis, capsize=2, color=col, alpha=0.90, label=lbl)
    ax.set_xticks(xd)
    ax.set_xticklabels([r[1] for r in reg_d])
    ax.set_ylabel("Mean Inference Latency (s / prompt)")
    ax.set_title("D. Inference Latency Across Conflict Regimes (7.5B–27B)")
    ax.set_ylim(0.0, 9.5)
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.8)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig15_frontier_lmstudio")
