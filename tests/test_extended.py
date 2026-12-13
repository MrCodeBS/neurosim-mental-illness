"""Automated tests for neurosim.extended (Studies 1-4)."""

from __future__ import annotations

from pathlib import Path

from neurosim.extended.benchmarks_scaling import run_igt_task, run_scaling_study, run_wcst_task
from neurosim.extended.parameter_recovery import run_parameter_recovery_study
from neurosim.extended.phase_landscapes import run_phase_landscapes_study
from neurosim.extended.therapy import run_therapy_recovery_study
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
    ):
        assert (fig_dir / name).exists()
        assert (fig_dir / name.replace(".png", ".pdf")).exists()
    assert (root / "paper" / "tables" / "table_extended.tex").exists()
