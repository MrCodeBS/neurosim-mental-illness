"""End-to-end reproducible experiment runner for neurosim."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neurosim.phenotypes import (
    DISORDER_NAMES,
    PHENOTYPE_ORDER,
    PHENOTYPES,
    PhenotypeConfig,
    interpolate_phenotype,
)
from neurosim.plotting import (
    plot_fig1_phenotypes,
    plot_fig2_cognitive_tasks,
    plot_fig3_rl_gridworld,
    plot_fig4_weight_analysis,
    plot_fig5_severity_sweep,
    plot_fig6_behavioral_fingerprints,
)
from neurosim.statistics import (
    compute_group_comparisons,
    compute_phenotype_separability,
    export_latex_tables,
)
from neurosim.tasks.delay_discounting import run_delay_discounting_task
from neurosim.tasks.go_nogo import run_go_nogo_task
from neurosim.tasks.reversal_bandit import run_reversal_bandit_task
from neurosim.tasks.rl_gridworld import run_rl_gridworld_task
from neurosim.tasks.stroop_wm import run_nback_task, run_stroop_task
from neurosim.weight_analysis import (
    analyze_rnn_weights_and_states,
    run_counterfactual_weight_perturbations,
)

FEATURE_COLS = [
    "d_prime",
    "commission_error_rate",
    "rt_variability",
    "optimal_choice_rate",
    "post_reversal_accuracy",
    "perseverative_error_rate",
    "auc",
    "stroop_interference_cost",
    "nback_2_acc",
    "nback_3_acc",
    "goal_rate",
    "safe_shortcut_rate",
    "spectral_radius",
    "participation_ratio_2back",
]


def _run_subject_suite(
    phenotype: PhenotypeConfig,
    seed: int,
    fast_mode: bool = False,
) -> tuple[dict[str, float], dict[str, object], object, np.ndarray]:
    """Run all tasks for a single simulated subject (phenotype + seed)."""
    gng_steps = 110 if fast_mode else 150
    dd_steps = 120 if fast_mode else 180
    stroop_steps = 110 if fast_mode else 150
    nback_steps = 180 if fast_mode else 260
    gw_eps = 160 if fast_mode else 220

    gng = run_go_nogo_task(phenotype, seed=seed + 1000, train_steps=gng_steps)
    bandit = run_reversal_bandit_task(phenotype, seed=seed + 2000)
    dd = run_delay_discounting_task(phenotype, seed=seed + 3000, train_steps=dd_steps)
    stroop = run_stroop_task(phenotype, seed=seed + 4000, train_steps=stroop_steps)
    nback_metrics, rnn_model, hidden_by_load = run_nback_task(
        phenotype, seed=seed + 5000, train_steps=nback_steps
    )
    weight_metrics, flat_weights = analyze_rnn_weights_and_states(rnn_model, hidden_by_load)
    gw = run_rl_gridworld_task(phenotype, seed=seed + 6000, n_episodes=gw_eps)

    row: dict[str, float] = {}
    row.update(gng)
    for k, v in bandit.items():
        if k != "optimal_choice_curve":
            row[k] = float(v)  # type: ignore[arg-type]
    for k, v in dd.items():
        if k != "indifference_points":
            row[k] = float(v)  # type: ignore[arg-type]
    row.update(stroop)
    row.update(nback_metrics)
    row.update(weight_metrics)
    for k, v in gw.items():
        if k not in ("learning_curve", "visitation_map"):
            row[k] = float(v)  # type: ignore[arg-type]

    traces = {
        "bandit_curve": bandit["optimal_choice_curve"],
        "discount_ip": dd["indifference_points"],
        "gw_curve": gw["learning_curve"],
        "gw_vmap": gw["visitation_map"],
    }
    return row, traces, rnn_model, flat_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Run neurosim computational psychiatry experiments.")
    parser.add_argument("--seeds", type=int, default=15, help="Number of random seeds per phenotype.")
    parser.add_argument("--sweep-seeds", type=int, default=6, help="Seeds per severity point.")
    parser.add_argument("--fast", action="store_true", help="Run reduced-step smoke configuration.")
    parser.add_argument("--output", type=str, default="results", help="Output directory.")
    args = parser.parse_args()

    if args.fast:
        n_seeds = min(args.seeds, 3)
        sweep_seeds = min(args.sweep_seeds, 2)
    else:
        n_seeds = args.seeds
        sweep_seeds = args.sweep_seeds

    torch.set_num_threads(1)

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.output)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir

    raw_dir = out_dir / "raw"
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    latex_tables_dir = repo_root / "paper" / "tables"
    for d in (raw_dir, tables_dir, figures_dir, latex_tables_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[neurosim] Running main cohort: {len(PHENOTYPE_ORDER)} phenotypes x {n_seeds} seeds (fast={args.fast})")

    subject_rows = []
    bandit_curves: dict[str, list[np.ndarray]] = {p: [] for p in PHENOTYPE_ORDER}
    discount_curves: dict[str, list[np.ndarray]] = {p: [] for p in PHENOTYPE_ORDER}
    gw_curves: dict[str, list[np.ndarray]] = {p: [] for p in PHENOTYPE_ORDER}
    gw_vmaps: dict[str, list[np.ndarray]] = {p: [] for p in PHENOTYPE_ORDER}
    weight_samples: dict[str, list[np.ndarray]] = {p: [] for p in PHENOTYPE_ORDER}
    healthy_rnn_models = []

    for p_name in PHENOTYPE_ORDER:
        cfg = PHENOTYPES[p_name]
        for s in range(n_seeds):
            seed = 100 + s * 37
            row, traces, rnn_model, flat_w = _run_subject_suite(cfg, seed=seed, fast_mode=args.fast)
            row["phenotype"] = p_name  # type: ignore[assignment]
            row["seed"] = seed  # type: ignore[assignment]
            subject_rows.append(row)

            bandit_curves[p_name].append(np.asarray(traces["bandit_curve"]))
            discount_curves[p_name].append(np.asarray(traces["discount_ip"]))
            gw_curves[p_name].append(np.asarray(traces["gw_curve"]))
            gw_vmaps[p_name].append(np.asarray(traces["gw_vmap"]))
            weight_samples[p_name].append(flat_w)
            if p_name == "control":
                healthy_rnn_models.append(rnn_model)

    df_subjects = pd.DataFrame(subject_rows)
    df_subjects.to_csv(raw_dir / "subject_metrics.csv", index=False)

    # Counterfactual post-hoc weight perturbations on healthy control RNNs
    print("[neurosim] Running counterfactual post-hoc weight perturbations...")
    cf_records = run_counterfactual_weight_perturbations(healthy_rnn_models)
    df_cf = pd.DataFrame(cf_records)
    df_cf.to_csv(raw_dir / "counterfactual_perturbations.csv", index=False)

    # Continuous severity sweep (s in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    severities = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    print(f"[neurosim] Running severity sweep ({len(DISORDER_NAMES)} disorders x {len(severities)} levels x {sweep_seeds} seeds)...")
    sweep_rows = []
    for dis in DISORDER_NAMES:
        for sev in severities:
            cfg = interpolate_phenotype(dis, sev)
            for s in range(sweep_seeds):
                seed = 7000 + s * 41
                gng = run_go_nogo_task(cfg, seed=seed + 1000, train_steps=110 if args.fast else 140)
                bandit = run_reversal_bandit_task(cfg, seed=seed + 2000)
                nback_m, _, _ = run_nback_task(cfg, seed=seed + 5000, train_steps=160 if args.fast else 220)
                gw = run_rl_gridworld_task(cfg, seed=seed + 6000, n_episodes=140 if args.fast else 180)
                sweep_rows.append(
                    {
                        "disorder": dis,
                        "severity": sev,
                        "seed": seed,
                        "d_prime": gng["d_prime"],
                        "commission_error_rate": gng["commission_error_rate"],
                        "cumulative_reward": bandit["cumulative_reward"],
                        "optimal_choice_rate": bandit["optimal_choice_rate"],
                        "nback_2_acc": nback_m["nback_2_acc"],
                        "goal_rate": gw["goal_rate"],
                        "safe_shortcut_rate": gw["safe_shortcut_rate"],
                    }
                )
    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(raw_dir / "severity_sweep.csv", index=False)

    # Statistics & Separability
    all_metric_cols = [
        c for c in df_subjects.columns if c not in ("phenotype", "seed")
    ]
    summary_df = compute_group_comparisons(df_subjects, all_metric_cols)
    summary_df.to_csv(tables_dir / "summary_stats.csv", index=False)
    export_latex_tables(summary_df, latex_tables_dir)

    sep_report = compute_phenotype_separability(df_subjects, FEATURE_COLS, n_folds=5)
    sep_json = {
        "class_names": sep_report["class_names"],
        "cv_folds": sep_report["cv_folds"],
        "cv_accuracy": sep_report["cv_accuracy"],
        "cv_macro_f1": sep_report["cv_macro_f1"],
        "pca_var_pc1": sep_report["pca_var_pc1"],
        "pca_var_pc2": sep_report["pca_var_pc2"],
        "confusion_matrix": np.asarray(sep_report["confusion_matrix"]).tolist(),
    }
    (tables_dir / "separability_report.json").write_text(
        json.dumps(sep_json, indent=2), encoding="utf-8"
    )

    # Generate all 6 publication figures
    print("[neurosim] Generating 6 publication figures...")
    plot_fig1_phenotypes(figures_dir)
    plot_fig2_cognitive_tasks(
        df_subjects,
        {p: np.stack(bandit_curves[p]) for p in PHENOTYPE_ORDER},
        {p: np.stack(discount_curves[p]) for p in PHENOTYPE_ORDER},
        figures_dir,
    )
    plot_fig3_rl_gridworld(
        df_subjects,
        {p: np.stack(gw_curves[p]) for p in PHENOTYPE_ORDER},
        {p: np.mean(np.stack(gw_vmaps[p]), axis=0) for p in PHENOTYPE_ORDER},
        figures_dir,
    )
    plot_fig4_weight_analysis(
        df_subjects,
        {p: np.concatenate(weight_samples[p]) for p in PHENOTYPE_ORDER},
        df_cf,
        figures_dir,
    )
    plot_fig5_severity_sweep(df_sweep, figures_dir)
    plot_fig6_behavioral_fingerprints(df_subjects, FEATURE_COLS, sep_report, figures_dir)

    elapsed = time.perf_counter() - t0
    print(f"[neurosim] Completed in {elapsed:.1f}s")
    print(
        f"[neurosim] 5-fold CV accuracy: {100 * sep_report['cv_accuracy']:.1f}% | "
        f"Macro-F1: {100 * sep_report['cv_macro_f1']:.1f}% | "
        f"PCA PC1+PC2: {100 * (sep_report['pca_var_pc1'] + sep_report['pca_var_pc2']):.1f}%"
    )
    print("\n--- Mean Metrics by Phenotype ---")
    key_cols = [
        "hit_rate",
        "commission_error_rate",
        "d_prime",
        "optimal_choice_rate",
        "auc",
        "stroop_interference_cost",
        "nback_1_acc",
        "nback_2_acc",
        "nback_3_acc",
        "goal_rate",
        "safe_shortcut_rate",
        "spectral_radius",
    ]
    print(df_subjects.groupby("phenotype")[key_cols].mean().loc[list(PHENOTYPE_ORDER)].round(3).to_string())


if __name__ == "__main__":
    main()
