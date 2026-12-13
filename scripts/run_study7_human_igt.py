"""CLI runner for Extended Study 7: Real Human IGT Validation (Steingroever et al., 2015, N=504)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from neurosim.extended.human_igt_validation import run_study7_human_igt
from neurosim.extended.plotting_extended import plot_fig13_human_igt_validation


def _export_human_igt_latex_table(summary: dict[str, object], out_path: Path) -> None:
    models = summary["models"]
    ms = summary["model_selection"]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Extended Study 7: Quantitative model comparison on $N={summary['n_subjects']}$ real human participants ({summary['total_trials']:,} total trials; Steingroever et al., 2015 Many-Labs IGT). Out-of-sample metrics fit on Trials 1--80 and predict held-out Trials 81--100.}}",
        "\\label{tab:human_igt}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Model ($k$ params) & Full NLL & Mean BIC & Holdout NLL & Holdout Acc. \\\\",
        "\\midrule",
        f"Uniform Null (0) & 138.63 & {models['null']['bic_mean']:.2f} & {models['null']['holdout_nll_mean']:.2f} & 25.0\\% \\\\",
        f"Symmetric Q (2) & {models['symmetric_q']['nll_mean']:.2f} & {models['symmetric_q']['bic_mean']:.2f} & {models['symmetric_q']['holdout_nll_mean']:.2f} & {models['symmetric_q']['holdout_acc_mean']*100:.1f}\\% \\\\",
        f"\\textbf{{neurosim Asym. RL (5)}} & \\textbf{{{models['neurosim_asymmetric']['nll_mean']:.2f}}} & \\textbf{{{models['neurosim_asymmetric']['bic_mean']:.2f}}} & \\textbf{{{models['neurosim_asymmetric']['holdout_nll_mean']:.2f}}} & \\textbf{{{models['neurosim_asymmetric']['holdout_acc_mean']*100:.1f}\\%}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        f"\\vspace{{2pt}}\\footnotesize{{Mean $\\Delta\\text{{BIC}}$ vs.\\ Null $= {ms['delta_bic_vs_null']:.1f}$ ({ms['bic_neurosim_beats_null_frac']*100:.1f}\\% participants); vs.\\ Sym.-Q $= {ms['delta_bic_vs_sym']:.1f}$; held-out NLL beats Sym.-Q on {ms['holdout_neurosim_beats_sym_frac']*100:.1f}\\% ($p={ms['wilcoxon_p_holdout_vs_sym']:.2e}$).}}",
        "\\end{table}",
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Study 7: Real Human Many-Labs IGT Validation.")
    parser.add_argument("--max-subjects", type=int, default=None, help="Optional cap for quick smoke runs.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data" / "external" / "steingroever2015"
    ext_dir = repo_root / "results" / "extended"
    fig_dir = repo_root / "results" / "figures"
    tex_dir = repo_root / "paper" / "tables"
    for d in (ext_dir, fig_dir, tex_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("[study7] Fitting trial-by-trial computational models to Steingroever 2015 Human IGT...", flush=True)
    subjects_df, block_ppc_df, deck_ppc_df, summary = run_study7_human_igt(data_dir, max_subjects=args.max_subjects)

    subjects_df.to_csv(ext_dir / "study7_human_igt_subjects.csv", index=False)
    block_ppc_df.to_csv(ext_dir / "study7_human_igt_ppc_blocks.csv", index=False)
    deck_ppc_df.to_csv(ext_dir / "study7_human_igt_ppc_decks.csv", index=False)
    (ext_dir / "study7_human_igt_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _export_human_igt_latex_table(summary, tex_dir / "table_human_igt.tex")

    plot_fig13_human_igt_validation(subjects_df, block_ppc_df, deck_ppc_df, summary, fig_dir)
    print(f"[study7] Completed N={summary['n_subjects']} real humans in {time.perf_counter() - t0:.1f}s", flush=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
