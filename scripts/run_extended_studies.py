"""CLI runner for Extended Studies 1-4 (therapy, phase landscapes, IGT/WCST/scaling, recovery)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neurosim.extended.benchmarks_scaling import run_scaling_study
from neurosim.extended.parameter_recovery import run_parameter_recovery_study
from neurosim.extended.phase_landscapes import run_phase_landscapes_study
from neurosim.extended.plotting_extended import (
    plot_fig7_therapy_recovery,
    plot_fig8_phase_landscapes,
    plot_fig9_igt_wcst_scaling,
    plot_fig10_parameter_recovery,
)
from neurosim.extended.therapy import run_therapy_recovery_study
from neurosim.phenotypes import PHENOTYPE_ORDER

MODE_PRESETS: dict[str, dict[str, object]] = {
    "fast": {
        "therapy_seeds": 3,
        "grid_size": 4,
        "grid_seeds": 2,
        "bench_seeds": 4,
        "hidden_dims": (32, 64),
        "rec_subjects": 18,
        "fast_flag": True,
    },
    "standard": {
        "therapy_seeds": 8,
        "grid_size": 6,
        "grid_seeds": 3,
        "bench_seeds": 10,
        "hidden_dims": (32, 64, 128),
        "rec_subjects": 55,
        "fast_flag": False,
    },
    "overnight": {
        "therapy_seeds": 35,
        "grid_size": 11,
        "grid_seeds": 10,
        "bench_seeds": 35,
        "hidden_dims": (32, 64, 128, 256),
        "rec_subjects": 180,
        "fast_flag": False,
    },
}


def _export_extended_latex_table(
    therapy_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Export LaTeX summary table covering IGT, WCST, and Therapeutic Recovery."""
    short = {"control": "Control", "depression": "MDD", "adhd": "ADHD", "anxiety": "GAD", "schizophrenia": "SCZ"}

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Extended clinical benchmarks (Iowa Gambling Task and Wisconsin Card Sorting Test) across simulated phenotypes (mean $\\pm$ SD).}",
        "\\label{tab:extended_benchmarks}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Metric & " + " & ".join(short[p] for p in PHENOTYPE_ORDER) + " \\\\",
        "\\midrule",
    ]

    bench_specs = [
        ("igt_net_score", "IGT Net Score"),
        ("igt_advantageous_rate", "IGT Adv.\\ Rate"),
        ("wcst_categories", "WCST Categories"),
        ("wcst_perseverative_errors", "WCST Persev.\\ Err."),
        ("wcst_set_loss_errors", "WCST Set-Loss Err."),
    ]
    for col, disp in bench_specs:
        cells = []
        for p in PHENOTYPE_ORDER:
            sub = bench_df[bench_df["phenotype"] == p][col]
            if col == "igt_advantageous_rate":
                cells.append(f"${sub.mean():.2f} \\pm {sub.std():.2f}$")
            else:
                cells.append(f"${sub.mean():.1f} \\pm {sub.std():.1f}$")
        lines.append(f"{disp} & " + " & ".join(cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _summarize_therapy_recovery(therapy_df: pd.DataFrame) -> pd.DataFrame:
    ctrl = therapy_df[therapy_df["stage"] == "Control"]
    arms = [a for a in therapy_df["arm"].unique() if a != "Healthy Control"]
    metrics = ["d_prime", "nback_2_acc", "goal_rate", "distractor_visit_rate", "mean_return"]

    rows = []
    for arm in arms:
        un = therapy_df[(therapy_df["arm"] == arm) & (therapy_df["stage"] == "Untreated")]
        tr = therapy_df[(therapy_df["arm"] == arm) & (therapy_df["stage"] == "Treated")]
        for m in metrics:
            cm = float(ctrl[m].mean())
            um = float(un[m].mean())
            tm = float(tr[m].mean())
            denom = cm - um
            rec_pct = float(100.0 * (tm - um) / denom) if abs(denom) > 0.05 else float("nan")
            rows.append(
                {
                    "arm": arm,
                    "metric": m,
                    "control_mean": cm,
                    "untreated_mean": um,
                    "treated_mean": tm,
                    "recovery_pct": rec_pct,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run neurosim extended studies 1-4.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("fast", "standard", "overnight"),
        default="standard",
        help="Execution preset (fast ~1m, standard ~5-8m, overnight ~2-4h).",
    )
    parser.add_argument("--output", type=str, default="results/extended", help="Extended output directory.")
    args = parser.parse_args()

    torch.set_num_threads(1)
    preset = MODE_PRESETS[args.mode]
    fast_flag = bool(preset["fast_flag"])

    repo_root = Path(__file__).resolve().parent.parent
    ext_dir = Path(args.output)
    if not ext_dir.is_absolute():
        ext_dir = repo_root / ext_dir
    fig_dir = repo_root / "results" / "figures"
    latex_tables_dir = repo_root / "paper" / "tables"
    ext_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    latex_tables_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[extended] Starting Studies 1-4 (mode={args.mode})", flush=True)

    # Study 1: In Silico Therapeutic Recovery
    t_s = time.perf_counter()
    print(f"[extended] Study 1/4: Therapeutic Recovery (seeds={preset['therapy_seeds']})...", flush=True)
    therapy_df = run_therapy_recovery_study(
        n_seeds=int(preset["therapy_seeds"]),  # type: ignore[arg-type]
        fast_mode=fast_flag,
    )
    therapy_df.to_csv(ext_dir / "therapy_recovery.csv", index=False)
    therapy_sum = _summarize_therapy_recovery(therapy_df)
    therapy_sum.to_csv(ext_dir / "therapy_recovery_summary.csv", index=False)
    print(f"[extended] Study 1 complete in {time.perf_counter() - t_s:.1f}s", flush=True)

    # Study 2: 2D Phase Landscapes
    t_s = time.perf_counter()
    print(
        f"[extended] Study 2/4: Phase Landscapes (grid={preset['grid_size']}x{preset['grid_size']}, seeds={preset['grid_seeds']})...",
        flush=True,
    )
    df_a, df_b = run_phase_landscapes_study(
        grid_size=int(preset["grid_size"]),  # type: ignore[arg-type]
        n_seeds=int(preset["grid_seeds"]),  # type: ignore[arg-type]
        fast_mode=fast_flag,
    )
    df_a.to_csv(ext_dir / "landscape_internalizing.csv", index=False)
    df_b.to_csv(ext_dir / "landscape_ei_pruning.csv", index=False)
    print(f"[extended] Study 2 complete in {time.perf_counter() - t_s:.1f}s", flush=True)

    # Study 3: IGT, WCST & RNN Capacity Scaling
    t_s = time.perf_counter()
    print(
        f"[extended] Study 3/4: IGT, WCST & RNN Scaling (H={preset['hidden_dims']}, seeds={preset['bench_seeds']})...",
        flush=True,
    )
    bench_df, scale_df = run_scaling_study(
        hidden_dims=tuple(preset["hidden_dims"]),  # type: ignore[arg-type]
        n_seeds=int(preset["bench_seeds"]),  # type: ignore[arg-type]
        fast_mode=fast_flag,
    )
    bench_df.to_csv(ext_dir / "benchmarks_igt_wcst.csv", index=False)
    scale_df.to_csv(ext_dir / "rnn_scaling_4back.csv", index=False)
    _export_extended_latex_table(therapy_df, bench_df, latex_tables_dir / "table_extended.tex")
    print(f"[extended] Study 3 complete in {time.perf_counter() - t_s:.1f}s", flush=True)

    # Study 4: Latent Parameter Recovery & Identifiability
    t_s = time.perf_counter()
    print(f"[extended] Study 4/4: Latent Parameter Recovery (subjects={preset['rec_subjects']})...", flush=True)
    rec_df, rec_summary = run_parameter_recovery_study(
        n_subjects=int(preset["rec_subjects"]),  # type: ignore[arg-type]
        fast_mode=fast_flag,
    )
    rec_df.to_csv(ext_dir / "parameter_recovery.csv", index=False)
    (ext_dir / "parameter_recovery_summary.json").write_text(
        json.dumps(rec_summary, indent=2), encoding="utf-8"
    )
    print(
        f"[extended] Study 4 complete in {time.perf_counter() - t_s:.1f}s | Mean diag r={rec_summary['mean_pearson_r']:.3f}",
        flush=True,
    )

    # Generate Figures 7-10
    print("[extended] Generating Figures 7-10...", flush=True)
    plot_fig7_therapy_recovery(therapy_df, fig_dir)
    plot_fig8_phase_landscapes(df_a, df_b, fig_dir)
    plot_fig9_igt_wcst_scaling(bench_df, scale_df, fig_dir)
    plot_fig10_parameter_recovery(rec_df, rec_summary, fig_dir)

    print(f"[extended] All 4 extended studies finished in {time.perf_counter() - t0:.1f}s", flush=True)
    print("\n--- Study 1 Recovery Summary ---")
    print(therapy_sum.round(3).to_string(index=False))
    print("\n--- Study 3 IGT & WCST Means ---")
    print(
        bench_df.groupby("phenotype")[["igt_net_score", "igt_advantageous_rate", "wcst_categories", "wcst_perseverative_errors", "wcst_set_loss_errors"]]
        .mean()
        .loc[list(PHENOTYPE_ORDER)]
        .round(3)
        .to_string()
    )
    print("\n--- Study 4 Parameter Recovery ---")
    print(pd.DataFrame(rec_summary["recovery_stats"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
