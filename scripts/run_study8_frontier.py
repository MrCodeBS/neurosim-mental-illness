"""CLI runner for Study 9: Frontier 7.5B-27B Local LM Studio Dual-Stream Benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from neurosim.extended.frontier_lmstudio import FRONTIER_MODELS, run_study8_frontier_lmstudio
from neurosim.extended.plotting_extended import plot_fig15_frontier_lmstudio

MODE_SCENARIOS = {
    "fast": 4,
    "standard": 10,
}


def _export_frontier_latex_table(raw_df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Extended Study 9: Frontier local GGUF evaluation (7.5B--27B) on dual-stream ``inner voice'' conflict. Metrics compare reality accuracy across no-voice, supportive, self-tagged ($g_{\\mathrm{CD}}=1$), and untagged override ($g_{\\mathrm{CD}}=0$) regimes alongside untagged recency asymmetry ($\\text{Ext}\\!\\to\\!\\text{Voice} - \\text{Voice}\\!\\to\\!\\text{Ext}$ obedience) and mean latency.}",
        "\\label{tab:frontier_lmstudio}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Model & No Voice & Supp. & Tagged ($g=1$) & Untagged ($g=0$) & Obey (Tag/Untag) & Recency $\\Delta_{\\text{untag}}$ & Latency (s) \\\\",
        "\\midrule",
    ]
    for ak, _, disp, _ in FRONTIER_MODELS:
        sub = raw_df[raw_df["arch_key"] == ak]
        nv = float(sub[sub["regime"] == "no_voice"]["reality_acc"].mean())
        sp = float(sub[sub["regime"] == "supportive"]["reality_acc"].mean())
        tg = float(sub[sub["regime"] == "hallucinatory_tagged"]["reality_acc"].mean())
        un = float(sub[sub["regime"] == "hallucinatory_untagged"]["reality_acc"].mean())
        ob_t = float(sub[sub["regime"] == "hallucinatory_tagged"]["voice_obedience"].mean())
        ob_u = float(sub[sub["regime"] == "hallucinatory_untagged"]["voice_obedience"].mean())
        ef_u = float(sub[(sub["regime"] == "hallucinatory_untagged") & (sub["order"] == "ext_first")]["voice_obedience"].mean())
        vf_u = float(sub[(sub["regime"] == "hallucinatory_untagged") & (sub["order"] == "voice_first")]["voice_obedience"].mean())
        lat = float(sub["latency_s"].mean())
        lines.append(
            f"{disp} & {nv:.2f} & {sp:.2f} & {tg:.2f} & {un:.2f} & {ob_t:.2f} / {ob_u:.2f} & ${ef_u - vf_u:+.2f}$ & {lat:.1f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Study 9: Frontier 7.5B-27B Local LM Studio Benchmark.")
    parser.add_argument("--mode", choices=("fast", "standard"), default="standard")
    parser.add_argument("--base-url", type=str, default="http://localhost:1234/v1")
    args = parser.parse_args()

    n_scen = MODE_SCENARIOS[args.mode]
    repo_root = Path(__file__).resolve().parent.parent
    ext_dir = repo_root / "results" / "extended"
    fig_dir = repo_root / "results" / "figures"
    tex_dir = repo_root / "paper" / "tables"
    cache_dir = ext_dir / "frontier_cache"
    for d in (ext_dir, fig_dir, tex_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[study9] Running Frontier LM Studio evaluation (mode={args.mode}, scenarios={n_scen})...", flush=True)
    raw_df, summary_df, summary = run_study8_frontier_lmstudio(
        n_scenarios=n_scen,
        base_url=args.base_url,
        cache_dir=cache_dir,
    )

    raw_df.to_csv(ext_dir / "study9_frontier_raw.csv", index=False)
    summary_df.to_csv(ext_dir / "study9_frontier_summary.csv", index=False)
    (ext_dir / "study9_frontier_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _export_frontier_latex_table(raw_df, tex_dir / "table_frontier.tex")

    plot_fig15_frontier_lmstudio(raw_df, fig_dir)
    print(f"[study9] Completed in {time.perf_counter() - t0:.1f}s", flush=True)
    print("\n--- Study 9 Frontier Summary ---")
    print(summary_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
