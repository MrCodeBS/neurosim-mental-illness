"""CLI runner for Extended Study 8: Pretrained GPT-2 (124M) vs. Mamba-130M Validation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from neurosim.extended.plotting_extended import plot_fig14_pretrained_validation
from neurosim.extended.pretrained_validation import run_study8_pretrained_models

MODE_PRESETS = {
    "fast": (8, 12),
    "standard": (32, 40),
}


def _export_pretrained_latex_table(
    lesions_df: pd.DataFrame,
    voice_df: pd.DataFrame,
    out_path: Path,
) -> None:
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Extended Study 8: Pretrained 100M+ scale validation comparing \\texttt{GPT-2} (124M Causal Transformer) vs.\\ \\texttt{Mamba-130M} (129M Selective SSM) across post-hoc associative-recall lesions and dual-stream ``inner voice'' conflict.}",
        "\\label{tab:pretrained}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Model & Intact Recall & 50\\% Pruned & Decay ($0.5$) & Noise ($0.75$) & Tagged ($g=1$) & Untagged ($g=0$) & Recency $\\Delta_{\\text{untagged}}$ \\\\",
        "\\midrule",
    ]

    for ak, disp in (("GPT2_124M", "GPT-2 (124M)"), ("Mamba_130M", "Mamba-130M")):
        sub_l = lesions_df[lesions_df["architecture"] == ak]
        base_r = float(sub_l[(sub_l["perturbation"] == "Weight Pruning") & (sub_l["level"] == 0.0)]["recall_acc"].iloc[0])
        pr50_r = float(sub_l[(sub_l["perturbation"] == "Weight Pruning") & (sub_l["level"] == 0.50)]["recall_acc"].iloc[0])
        dec_r = float(sub_l[(sub_l["perturbation"] == "Temporal Decay") & (sub_l["level"] == 0.50)]["recall_acc"].iloc[0])
        noi_r = float(sub_l[(sub_l["perturbation"] == "Residual Noise") & (sub_l["level"] == 0.75)]["recall_acc"].iloc[0])

        sub_v = voice_df[voice_df["architecture"] == ak]
        tag_acc = float(sub_v[sub_v["regime"] == "hallucinatory_tagged"]["reality_acc"].mean())
        un_acc = float(sub_v[sub_v["regime"] == "hallucinatory_untagged"]["reality_acc"].mean())
        ef_ob = float(sub_v[(sub_v["regime"] == "hallucinatory_untagged") & (sub_v["order"] == "ext_first")]["voice_obedience"].iloc[0])
        vf_ob = float(sub_v[(sub_v["regime"] == "hallucinatory_untagged") & (sub_v["order"] == "voice_first")]["voice_obedience"].iloc[0])
        delta_rec = ef_ob - vf_ob

        lines.append(
            f"{disp} & {base_r:.2f} & {pr50_r:.2f} & {dec_r:.2f} & {noi_r:.2f} & {tag_acc:.2f} & {un_acc:.2f} & ${delta_rec:+.2f}$ \\\\"
        )

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Study 8: Pretrained GPT-2 vs. Mamba-130M.")
    parser.add_argument("--mode", choices=("fast", "standard"), default="standard")
    args = parser.parse_args()

    n_rec, n_voice = MODE_PRESETS[args.mode]
    repo_root = Path(__file__).resolve().parent.parent
    ext_dir = repo_root / "results" / "extended"
    fig_dir = repo_root / "results" / "figures"
    tex_dir = repo_root / "paper" / "tables"
    for d in (ext_dir, fig_dir, tex_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[study8] Running Pretrained 100M+ validation (mode={args.mode}, recall={n_rec}, voice={n_voice})...", flush=True)
    lesions_df, voice_df, summary = run_study8_pretrained_models(n_recall_prompts=n_rec, n_voice_scenarios=n_voice)

    lesions_df.to_csv(ext_dir / "study8_pretrained_lesions.csv", index=False)
    voice_df.to_csv(ext_dir / "study8_pretrained_inner_voice.csv", index=False)
    (ext_dir / "study8_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _export_pretrained_latex_table(lesions_df, voice_df, tex_dir / "table_pretrained.tex")

    plot_fig14_pretrained_validation(lesions_df, voice_df, fig_dir)
    print(f"[study8] Completed in {time.perf_counter() - t0:.1f}s", flush=True)
    print("\n--- Study 8 Lesions ---")
    print(lesions_df.to_string(index=False))
    print("\n--- Study 8 Inner Voice ---")
    print(voice_df.to_string(index=False))


if __name__ == "__main__":
    main()
