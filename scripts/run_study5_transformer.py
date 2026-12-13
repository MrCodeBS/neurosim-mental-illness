"""CLI runner for Extended Study 5: Biological E/I RNNs vs. Causal Transformers."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from neurosim.extended.plotting_extended import plot_fig11_rnn_vs_transformer
from neurosim.extended.transformer_comparison import run_study5_rnn_vs_transformer
from neurosim.phenotypes import PHENOTYPE_ORDER

MODE_SEEDS = {
    "fast": (3, True),
    "standard": (10, False),
    "overnight": (30, False),
}


def _export_transformer_latex_table(comp_df: pd.DataFrame, out_path: Path) -> None:
    short = {"control": "Control", "depression": "MDD", "adhd": "ADHD", "anxiety": "GAD", "schizophrenia": "SCZ"}
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Cross-architecture comparison: Biological E/I networks ($H=64$ RNN) vs.\\ Causal Transformers ($d_{\\text{model}}=64$, 2 layers, 4 heads) across working memory, Stroop conflict, and reversal learning (mean $\\pm$ SD).}",
        "\\label{tab:rnn_vs_transformer}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Metric & Architecture & " + " & ".join(short[p] for p in PHENOTYPE_ORDER) + " \\\\",
        "\\midrule",
    ]

    specs = [
        ("nback_3_acc", "3-Back Acc."),
        ("nback_4_acc", "4-Back Acc."),
        ("stroop_interference_cost", "Stroop Cost"),
        ("bandit_optimal_rate", "Bandit Opt."),
    ]
    for col, disp in specs:
        for arch_key, arch_disp in (("EI_RNN", "E/I RNN"), ("Causal_Transformer", "Transformer")):
            sub_a = comp_df[comp_df["architecture"] == arch_key]
            cells = []
            for p in PHENOTYPE_ORDER:
                s = sub_a[sub_a["phenotype"] == p][col]
                cells.append(f"${s.mean():.2f} \\pm {s.std():.2f}$")
            lines.append(f"{disp} & {arch_disp} & " + " & ".join(cells) + " \\\\")

    tf_only = comp_df[comp_df["architecture"] == "Causal_Transformer"]
    ent_cells = [f"${tf_only[tf_only['phenotype'] == p]['attn_entropy'].mean():.2f} \\pm {tf_only[tf_only['phenotype'] == p]['attn_entropy'].std():.2f}$" for p in PHENOTYPE_ORDER]
    lines.append("Attn.\\ Entropy (nats) & Transformer & " + " & ".join(ent_cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Study 5: Biological E/I RNNs vs. Causal Transformers.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("fast", "standard", "overnight"),
        default="standard",
        help="Execution preset (fast=3 seeds, standard=10 seeds, overnight=30 seeds).",
    )
    args = parser.parse_args()

    n_seeds, fast_flag = MODE_SEEDS[args.mode]
    torch.set_num_threads(1)

    repo_root = Path(__file__).resolve().parent.parent
    ext_dir = repo_root / "results" / "extended"
    fig_dir = repo_root / "results" / "figures"
    tex_dir = repo_root / "paper" / "tables"
    for d in (ext_dir, fig_dir, tex_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[study5] Running E/I RNN vs. Causal Transformer (mode={args.mode}, seeds={n_seeds})...", flush=True)
    comp_df, cf_df = run_study5_rnn_vs_transformer(n_seeds=n_seeds, fast_mode=fast_flag)

    comp_df.to_csv(ext_dir / "study5_rnn_vs_transformer.csv", index=False)
    cf_df.to_csv(ext_dir / "study5_transformer_counterfactuals.csv", index=False)
    _export_transformer_latex_table(comp_df, tex_dir / "table_transformer.tex")

    summary = {
        "mode": args.mode,
        "n_seeds": n_seeds,
        "means": comp_df.groupby(["architecture", "phenotype"])[
            ["nback_1_acc", "nback_2_acc", "nback_3_acc", "nback_4_acc", "stroop_interference_cost", "bandit_optimal_rate", "attn_entropy", "word_attn_mass", "threat_attn_mass", "spectral_radius"]
        ]
        .mean()
        .round(4)
        .reset_index()
        .to_dict(orient="records"),
        "counterfactual_means": cf_df.groupby(["perturbation", "level"])[["nback_2_acc", "nback_3_acc", "nback_4_acc", "attn_entropy"]]
        .mean()
        .round(4)
        .reset_index()
        .to_dict(orient="records"),
    }
    (ext_dir / "study5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_fig11_rnn_vs_transformer(comp_df, cf_df, fig_dir)
    print(f"[study5] Completed in {time.perf_counter() - t0:.1f}s", flush=True)
    print("\n--- Study 5 Comparison Means ---")
    print(
        comp_df.groupby(["architecture", "phenotype"])[
            ["nback_2_acc", "nback_3_acc", "nback_4_acc", "stroop_interference_cost", "bandit_optimal_rate", "attn_entropy"]
        ]
        .mean()
        .round(3)
        .to_string()
    )
    print("\n--- Study 5 Transformer Counterfactuals ---")
    print(cf_df.groupby(["perturbation", "level"])[["nback_3_acc", "nback_4_acc", "attn_entropy"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
