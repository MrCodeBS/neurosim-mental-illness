"""Automated tests for neurosim simulation mechanics, determinism, and paper integrity."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neurosim.networks import EIControlMLP, EILinear, EIWorkingMemoryRNN
from neurosim.phenotypes import (
    DISORDER_NAMES,
    PHENOTYPE_ORDER,
    PHENOTYPES,
    interpolate_phenotype,
    set_global_seed,
)
from neurosim.statistics import compute_group_comparisons, compute_phenotype_separability
from neurosim.tasks.delay_discounting import run_delay_discounting_task
from neurosim.tasks.go_nogo import run_go_nogo_task
from neurosim.tasks.reversal_bandit import run_reversal_bandit_task
from neurosim.tasks.rl_gridworld import run_rl_gridworld_task
from neurosim.tasks.stroop_wm import run_nback_task, run_stroop_task
from neurosim.weight_analysis import (
    analyze_rnn_weights_and_states,
    run_counterfactual_weight_perturbations,
)


def test_phenotypes_and_interpolation() -> None:
    assert len(PHENOTYPES) == 5
    for p in PHENOTYPE_ORDER:
        assert p in PHENOTYPES

    for dis in DISORDER_NAMES:
        p0 = interpolate_phenotype(dis, 0.0)
        p1 = interpolate_phenotype(dis, 1.0)
        p_high = interpolate_phenotype(dis, 1.5)
        assert np.isclose(p0.reward_sensitivity, PHENOTYPES["control"].reward_sensitivity)
        assert np.isclose(p1.reward_sensitivity, PHENOTYPES[dis].reward_sensitivity)
        assert 0.15 <= p_high.reward_sensitivity <= 2.0
        assert 0.0 <= p_high.pruning_rate <= 0.7


def test_ei_linear_dales_law_and_pruning() -> None:
    layer = EILinear(in_features=20, out_features=10, excitatory_frac=0.8, inhibitory_gain=1.0)
    w = layer.effective_weight().detach().numpy()
    signs = layer.signs.detach().numpy()

    # 80% excitatory (+), 20% inhibitory (-)
    assert int(np.sum(signs > 0)) == 16
    assert int(np.sum(signs < 0)) == 4
    assert np.all(w[:, signs > 0] >= 0.0)
    assert np.all(w[:, signs < 0] <= 0.0)

    # Inhibitory gain scales inhibitory columns proportionally
    layer.inhibitory_gain = 0.5
    w_half = layer.effective_weight().detach().numpy()
    assert np.allclose(w_half[:, signs < 0], 0.5 * w[:, signs < 0], atol=1e-5)

    # Pruning induces expected sparsity
    sparsity = layer.apply_pruning(0.4)
    assert 0.35 <= sparsity <= 0.45


def test_determinism_same_seed() -> None:
    m1 = run_go_nogo_task(PHENOTYPES["control"], seed=42, train_steps=60, eval_trials=100)
    m2 = run_go_nogo_task(PHENOTYPES["control"], seed=42, train_steps=60, eval_trials=100)
    assert m1["d_prime"] == m2["d_prime"]
    assert m1["commission_error_rate"] == m2["commission_error_rate"]


def test_task_smoke_and_weight_analysis() -> None:
    ctrl = PHENOTYPES["control"]
    gng = run_go_nogo_task(ctrl, seed=11, train_steps=80, eval_trials=120)
    assert 0.0 <= gng["hit_rate"] <= 1.0
    assert 0.0 <= gng["commission_error_rate"] <= 1.0

    bandit = run_reversal_bandit_task(ctrl, seed=12, n_trials=120, block_len=30)
    assert 0.0 <= float(bandit["optimal_choice_rate"]) <= 1.0

    dd = run_delay_discounting_task(ctrl, seed=13, train_steps=80)
    assert 0.0 <= float(dd["auc"]) <= 1.05

    stroop = run_stroop_task(ctrl, seed=14, train_steps=80, eval_trials=120)
    assert 0.0 <= stroop["stroop_congruent_acc"] <= 1.0

    nback, model, hidden = run_nback_task(ctrl, seed=15, train_steps=90, hidden_dim=24)
    assert 0.0 <= nback["nback_1_acc"] <= 1.0

    w_stats, flat_w = analyze_rnn_weights_and_states(model, hidden)
    assert w_stats["spectral_radius"] > 0.0
    assert flat_w.size == 24 * 24

    cf = run_counterfactual_weight_perturbations([model])
    assert len(cf) == 20  # 4 perturbations x 5 levels

    gw = run_rl_gridworld_task(ctrl, seed=16, n_episodes=60, eval_episodes=10)
    assert 0.0 <= float(gw["goal_rate"]) <= 1.0


def test_statistics_pipeline() -> None:
    rng = set_global_seed(7)
    rows = []
    angles = np.linspace(0, 2 * np.pi, len(PHENOTYPE_ORDER), endpoint=False)
    for i, p in enumerate(PHENOTYPE_ORDER):
        for s in range(6):
            rows.append(
                {
                    "phenotype": p,
                    "seed": s,
                    "metric_a": float(3.0 * np.cos(angles[i]) + rng.normal(0, 0.2)),
                    "metric_b": float(3.0 * np.sin(angles[i]) + rng.normal(0, 0.2)),
                }
            )
    df = pd.DataFrame(rows)
    comp = compute_group_comparisons(df, ["metric_a", "metric_b"])
    assert len(comp) == 10
    sep = compute_phenotype_separability(df, ["metric_a", "metric_b"], n_folds=3)
    assert float(sep["cv_accuracy"]) > 0.70


def test_paper_and_artifact_integrity() -> None:
    root = Path(__file__).resolve().parent.parent
    paper_tex = root / "paper" / "main.tex"
    bib_file = root / "paper" / "references.bib"
    if not paper_tex.exists():
        # Allowed only before manuscript generation step
        return

    tex_text = paper_tex.read_text(encoding="utf-8")
    bib_text = bib_file.read_text(encoding="utf-8")

    # No unresolved placeholders
    for marker in ("TODO", "TBD", "XXX"):
        assert marker not in tex_text

    # Every cited key exists in references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    cites = re.findall(r"\\cite[pt]?\{([^}]+)\}", tex_text)
    for cite_group in cites:
        for key in [k.strip() for k in cite_group.split(",")]:
            assert key in bib_keys, f"Missing BibTeX key: {key}"

    # Every included graphic exists
    imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_text)
    for img in imgs:
        img_path = (paper_tex.parent / img).resolve()
        assert img_path.exists(), f"Missing graphic: {img_path}"

    # Every inputted table exists
    inputs = re.findall(r"\\input\{([^}]+)\}", tex_text)
    for inp in inputs:
        inp_path = (paper_tex.parent / inp).resolve()
        assert inp_path.exists(), f"Missing input file: {inp_path}"
