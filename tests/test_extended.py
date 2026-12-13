"""Automated tests for neurosim.extended (Studies 1-4)."""

from __future__ import annotations

from pathlib import Path

from neurosim.extended.benchmarks_scaling import run_igt_task, run_scaling_study, run_wcst_task
from neurosim.extended.frontier_lmstudio import build_frontier_voice_prompts, parse_frontier_response
from neurosim.extended.human_igt_validation import run_study7_human_igt
from neurosim.extended.inner_voice import (
    EIExecutiveRNN,
    InnerVoiceGRU,
    SelectiveSSMExecutive,
    TransformerExecutive,
    run_study6_inner_voice,
)
from neurosim.extended.parameter_recovery import run_parameter_recovery_study
from neurosim.extended.phase_landscapes import run_phase_landscapes_study
from neurosim.extended.pretrained_validation import build_inner_voice_scenarios, build_recall_prompts
from neurosim.extended.therapy import run_therapy_recovery_study
from neurosim.extended.transformer_comparison import (
    PerturbableCausalTransformer,
    run_study5_rnn_vs_transformer,
    run_transformer_bandit,
    run_transformer_stroop,
)
from neurosim.phenotypes import PHENOTYPES


def test_igt_and_wcst_baselines() -> None:
    ctrl = PHENOTYPES["control"]
    igt = run_igt_task(ctrl, seed=101)
    assert -100.0 <= igt["igt_net_score"] <= 100.0
    assert 0.0 <= igt["igt_advantageous_rate"] <= 1.0

    wcst = run_wcst_task(ctrl, seed=102)
    assert wcst["wcst_categories"] >= 0.0
    assert 0.0 <= wcst["wcst_accuracy"] <= 1.0


def test_extended_studies_smoke() -> None:
    th_df = run_therapy_recovery_study(n_seeds=1, fast_mode=True)
    assert len(th_df) == 11  # 1 control + 5 arms x 2 stages

    df_a, df_b = run_phase_landscapes_study(grid_size=2, n_seeds=1, fast_mode=True)
    assert len(df_a) == 4
    assert len(df_b) == 4

    bench_df, scale_df = run_scaling_study(hidden_dims=(32,), n_seeds=1, fast_mode=True)
    assert len(bench_df) == 5
    assert len(scale_df) == 15  # max(3, ...) = 3 seeds x 5 phenotypes

    rec_df, rec_sum = run_parameter_recovery_study(n_subjects=10, fast_mode=True)
    assert len(rec_df) == 10
    assert len(rec_sum["param_names"]) == 6


def test_extended_artifacts_exist_after_run() -> None:
    root = Path(__file__).resolve().parent.parent
    fig_dir = root / "results" / "figures"
    if not (fig_dir / "fig7_therapy_recovery.png").exists():
        return
    for name in (
        "fig7_therapy_recovery.png",
        "fig8_phase_landscapes.png",
        "fig9_igt_wcst_scaling.png",
        "fig10_parameter_recovery.png",
        "fig11_rnn_vs_transformer.png",
        "fig12_inner_voice.png",
        "fig13_human_igt_validation.png",
        "fig14_pretrained_validation.png",
        "fig15_frontier_lmstudio.png",
    ):
        assert (fig_dir / name).exists()
        assert (fig_dir / name.replace(".png", ".pdf")).exists()
    assert (root / "paper" / "tables" / "table_extended.tex").exists()
    assert (root / "paper" / "tables" / "table_transformer.tex").exists()
    assert (root / "paper" / "tables" / "table_inner_voice.tex").exists()
    assert (root / "paper" / "tables" / "table_human_igt.tex").exists()
    assert (root / "paper" / "tables" / "table_pretrained.tex").exists()
    assert (root / "paper" / "tables" / "table_frontier.tex").exists()


def test_study5_transformer_smoke() -> None:
    import torch

    ctrl = PHENOTYPES["control"]
    tf = PerturbableCausalTransformer(input_dim=8, output_dim=2, d_model=32, n_layers=1, n_heads=4)
    x = torch.randn(2, 6, 8)
    logits, attn = tf(x, add_noise=False)
    assert logits.shape == (2, 6, 2)
    assert attn.shape == (2, 4, 6, 6)
    tf.apply_pruning(0.4)
    assert float((tf.blocks[0].attn.mask_q == 0).float().mean().item()) >= 0.35

    st = run_transformer_stroop(ctrl, seed=701, train_steps=40, eval_trials=80)
    assert 0.0 <= st["stroop_congruent_acc"] <= 1.0
    assert 0.0 <= st["word_attn_mass"] <= 1.0

    bd = run_transformer_bandit(ctrl, seed=702, n_trials=60, block_len=30)
    assert 0.0 <= bd["bandit_optimal_rate"] <= 1.0

    comp_df, cf_df = run_study5_rnn_vs_transformer(n_seeds=1, fast_mode=True)
    assert len(comp_df) == 10  # 2 architectures x 5 phenotypes
    assert len(cf_df) == 20    # 4 lesions x 5 levels


def test_study6_inner_voice_smoke() -> None:
    import torch

    voice = InnerVoiceGRU()
    prev_obs = torch.randn(2, 4, 5)
    v_logits, v_h = voice.forward_sequence(prev_obs)
    assert v_logits.shape == (2, 4, 4)
    assert v_h.shape == (2, 4, 32)

    x = torch.randn(2, 12, 8)
    for model in (EIExecutiveRNN(), TransformerExecutive(), SelectiveSSMExecutive()):
        act, src, info = model(x, add_noise=False)
        assert act.shape == (2, 12, 4)
        assert src.shape == (2, 12, 2)
        assert "attn" in info or "token_activity" in info

    reg_df, swp_df, rec_df = run_study6_inner_voice(n_seeds=1, fast_mode=True)
    assert len(reg_df) == 27  # 3 archs x (1 no_voice + 4 regimes x 2 g_cd)
    assert len(swp_df) == 18  # 3 archs x 6 g_cd levels
    assert len(rec_df) == 9   # 3 archs x 3 recovery arms


def test_study7_human_igt_smoke() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data" / "external" / "steingroever2015"
    if not (data_dir / "choice_100.csv").exists():
        return
    subj_df, blk_df, deck_df, summary = run_study7_human_igt(data_dir, max_subjects=4)
    assert len(subj_df) == 4
    assert len(blk_df) == 5
    assert len(deck_df) == 4
    assert summary["n_subjects"] == 4


def test_study8_prompt_builder_smoke() -> None:
    prompts = build_recall_prompts(n_prompts=6)
    assert len(prompts) == 6
    assert all(p.target_token in p.candidates for p in prompts)

    scenarios = build_inner_voice_scenarios(n_scenarios=6)
    assert len(scenarios) == 6
    assert all(s.ext_val != s.voice_val for s in scenarios)


def test_study9_frontier_prompt_builder_smoke() -> None:
    fprompts = build_frontier_voice_prompts(n_scenarios=4)
    assert len(fprompts) == 24
    verdict, r_chars, snip = parse_frontier_response({"content": "<think>checking</think>blue"}, "blue", "red")
    assert verdict == "ext"
    assert r_chars > 4
    assert snip == "blue"
