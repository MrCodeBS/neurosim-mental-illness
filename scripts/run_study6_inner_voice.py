"""CLI runner for Extended Study 6: Dual-Model 'Inner Voice' across 3 Executive Architectures."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neurosim.extended.inner_voice import EXEC_ARCHITECTURES, run_study6_inner_voice
from neurosim.extended.plotting_extended import plot_fig12_inner_voice

MODE_SEEDS = {
    "fast": (3, True),
    "standard": (10, False),
    "overnight": (30, False),
}


def _export_inner_voice_latex_table(
    regime_df: pd.DataFrame,
    recovery_df: pd.DataFrame,
    out_path: Path,
) -> None:
    arch_disp = {
        "EI_RNN": "E/I RNN",
        "Causal_Transformer": "Transformer",
        "Selective_SSM": "Selective SSM",
    }
    cond_specs = [
        ("No Voice", "no_voice", 1.0, "reality_acc"),
        ("Supp. ($g=1$)", "supportive", 1.0, "reality_acc"),
        ("Halluc. ($g=1$)", "hallucinatory", 1.0, "reality_acc"),
        ("Halluc. ($g=0$)", "hallucinatory", 0.0, "reality_acc"),
        ("Obey ($g=0$)", "hallucinatory", 0.0, "voice_obedience"),
        ("Hijack ($g=0$)", "hallucinatory", 0.0, "hijack_index"),
    ]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Extended Study 6: Dual-model ``inner voice'' coupling (\\texttt{InnerVoiceGRU} $\\rightarrow$ Executive Model) across three distinct architectures (mean $\\pm$ SD). Metrics cover reality accuracy, hallucination obedience, native hijack share, and recovery after gate restoration ($g_{\\text{CD}}=0.85$) or partial gate + metacognitive CBT ($g_{\\text{CD}}=0.45$).}",
        "\\label{tab:inner_voice}",
        "\\begin{tabular}{l" + "c" * (len(cond_specs) + 2) + "}",
        "\\toprule",
        "Architecture & " + " & ".join(c[0] for c in cond_specs) + " & Gate Rec. & CBT Rec. \\\\",
        "\\midrule",
    ]

    for arch in EXEC_ARCHITECTURES:
        cells = []
        sub_r = regime_df[regime_df["architecture"] == arch]
        for _, reg, gcd, col in cond_specs:
            s = sub_r[(sub_r["regime"] == reg) & (np.isclose(sub_r["g_cd"], gcd))][col]
            cells.append(f"${s.mean():.2f} \\pm {s.std():.2f}$")

        sub_rec = recovery_df[recovery_df["architecture"] == arch]
        s_gate = sub_rec[sub_rec["arm"] == "Gate Restored (g=0.85)"]["reality_acc"]
        s_cbt = sub_rec[sub_rec["arm"] == "Partial + CBT (g=0.45)"]["reality_acc"]
        cells.append(f"${s_gate.mean():.2f} \\pm {s_gate.std():.2f}$")
        cells.append(f"${s_cbt.mean():.2f} \\pm {s_cbt.std():.2f}$")
        lines.append(f"{arch_disp[arch]} & " + " & ".join(cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Study 6: Dual-Model 'Inner Voice' & 3-Architecture Comparison.")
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
    print(f"[study6] Running Dual-Model Inner Voice across 3 architectures (mode={args.mode}, seeds={n_seeds})...", flush=True)
    regime_df, sweep_df, recovery_df = run_study6_inner_voice(n_seeds=n_seeds, fast_mode=fast_flag)

    regime_df.to_csv(ext_dir / "study6_inner_voice_regimes.csv", index=False)
    sweep_df.to_csv(ext_dir / "study6_cd_sweep.csv", index=False)
    recovery_df.to_csv(ext_dir / "study6_recovery.csv", index=False)
    _export_inner_voice_latex_table(regime_df, recovery_df, tex_dir / "table_inner_voice.tex")

    metric_cols = [
        "reality_acc",
        "voice_obedience",
        "withhold_rate",
        "source_acc",
        "hijack_index",
        "hijack_ext_first",
        "hijack_voice_first",
        "obedience_ext_first",
        "obedience_voice_first",
    ]
    summary = {
        "mode": args.mode,
        "n_seeds": n_seeds,
        "regimes_means": regime_df.groupby(["architecture", "regime", "g_cd"])[metric_cols]
        .mean()
        .round(4)
        .reset_index()
        .to_dict(orient="records"),
        "sweep_means": sweep_df.groupby(["architecture", "g_cd"])[metric_cols]
        .mean()
        .round(4)
        .reset_index()
        .to_dict(orient="records"),
        "recovery_means": recovery_df.groupby(["architecture", "arm"])[
            ["reality_acc", "voice_obedience", "source_acc", "hijack_index"]
        ]
        .mean()
        .round(4)
        .reset_index()
        .to_dict(orient="records"),
    }
    (ext_dir / "study6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_fig12_inner_voice(regime_df, sweep_df, recovery_df, fig_dir)
    print(f"[study6] Completed in {time.perf_counter() - t0:.1f}s", flush=True)

    print("\n--- Study 6 Regimes (Means) ---")
    print(
        regime_df.groupby(["architecture", "regime", "g_cd"])[
            ["reality_acc", "voice_obedience", "withhold_rate", "source_acc", "hijack_index"]
        ]
        .mean()
        .round(3)
        .to_string()
    )
    print("\n--- Study 6 Recovery (Means) ---")
    print(
        recovery_df.groupby(["architecture", "arm"])[
            ["reality_acc", "voice_obedience", "source_acc", "hijack_index"]
        ]
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
