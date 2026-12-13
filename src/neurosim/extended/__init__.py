"""Extended computational psychiatry research studies (Studies 1-9)."""

from neurosim.extended.benchmarks_scaling import (
    run_igt_task,
    run_scaling_study,
    run_wcst_task,
)
from neurosim.extended.frontier_lmstudio import (
    build_frontier_voice_prompts,
    run_study8_frontier_lmstudio,
)
from neurosim.extended.human_igt_validation import run_study7_human_igt
from neurosim.extended.inner_voice import run_study6_inner_voice
from neurosim.extended.parameter_recovery import run_parameter_recovery_study
from neurosim.extended.phase_landscapes import run_phase_landscapes_study
from neurosim.extended.pretrained_validation import run_study8_pretrained_models
from neurosim.extended.therapy import run_therapy_recovery_study
from neurosim.extended.transformer_comparison import run_study5_rnn_vs_transformer

__all__ = [
    "run_therapy_recovery_study",
    "run_phase_landscapes_study",
    "run_igt_task",
    "run_wcst_task",
    "run_scaling_study",
    "run_parameter_recovery_study",
    "run_study5_rnn_vs_transformer",
    "run_study6_inner_voice",
    "run_study7_human_igt",
    "run_study8_pretrained_models",
    "build_frontier_voice_prompts",
    "run_study8_frontier_lmstudio",
]
