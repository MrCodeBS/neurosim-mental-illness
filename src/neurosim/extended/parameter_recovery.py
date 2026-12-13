"""Study 4: Continuous latent parameter recovery and identifiability analysis."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from neurosim.extended.benchmarks_scaling import run_igt_task, run_wcst_task
from neurosim.phenotypes import PHENOTYPES, set_global_seed
from neurosim.tasks.delay_discounting import run_delay_discounting_task
from neurosim.tasks.go_nogo import run_go_nogo_task
from neurosim.tasks.reversal_bandit import run_reversal_bandit_task
from neurosim.tasks.rl_gridworld import run_rl_gridworld_task
from neurosim.tasks.stroop_wm import run_nback_task, run_stroop_task
from neurosim.weight_analysis import analyze_rnn_weights_and_states

LATENT_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "reward_sensitivity": (0.45, 1.15),
    "punishment_sensitivity": (0.65, 2.10),
    "discount_factor": (0.65, 0.96),
    "inhibitory_gain": (0.40, 1.35),
    "pruning_rate": (0.00, 0.45),
    "salience_noise": (0.00, 0.40),
}

RECOVERY_FEATURES: list[str] = [
    "hit_rate",
    "commission_error_rate",
    "omission_error_rate",
    "d_prime",
    "criterion_c",
    "mean_rt",
    "rt_variability",
    "optimal_choice_rate",
    "trials_to_criterion",
    "win_stay_rate",
    "lose_shift_rate",
    "policy_entropy",
    "auc",
    "hyperbolic_k",
    "log_k",
    "stroop_interference_cost",
    "stroop_rt_cost",
    "nback_1_acc",
    "nback_2_acc",
    "nback_3_acc",
    "weight_std",
    "weight_kurtosis",
    "weight_skewness",
    "ei_norm_ratio",
    "spectral_radius",
    "participation_ratio_1back",
    "participation_ratio_3back",
    "goal_rate",
    "safe_shortcut_rate",
    "distractor_visit_rate",
    "igt_net_score",
    "igt_late_net_score",
    "wcst_perseverative_errors",
    "wcst_set_loss_errors",
]


def _latin_hypercube(n_samples: int, dims: int, rng: np.random.Generator) -> np.ndarray:
    """Generate stratified [0, 1]^dims Latin-hypercube samples."""
    u = np.zeros((n_samples, dims), dtype=np.float64)
    for d in range(dims):
        perm = rng.permutation(n_samples)
        u[:, d] = (perm + rng.random(n_samples)) / float(n_samples)
    return u


def run_parameter_recovery_study(
    n_subjects: int = 60,
    fast_mode: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Sample continuous synthetic phenotypes, simulate task battery, and test 5-fold CV recovery."""
    rng = set_global_seed(51000)
    param_names = list(LATENT_PARAM_BOUNDS.keys())
    lhs = _latin_hypercube(n_subjects, len(param_names), rng)
    ctrl = PHENOTYPES["control"]

    gng_steps = 100 if fast_mode else 140
    dd_steps = 100 if fast_mode else 160
    stroop_steps = 100 if fast_mode else 140
    nback_steps = 160 if fast_mode else 230
    gw_eps = 140 if fast_mode else 200

    rows: list[dict[str, float]] = []
    for i in range(n_subjects):
        overrides = {}
        for j, pname in enumerate(param_names):
            lo, hi = LATENT_PARAM_BOUNDS[pname]
            overrides[pname] = float(lo + lhs[i, j] * (hi - lo))

        cfg = replace(ctrl, name=f"synth_{i:03d}", **overrides)
        seed = 52000 + i * 17

        gng = run_go_nogo_task(cfg, seed=seed + 1, train_steps=gng_steps, eval_trials=280)
        bandit = run_reversal_bandit_task(cfg, seed=seed + 2)
        dd = run_delay_discounting_task(cfg, seed=seed + 3, train_steps=dd_steps)
        stroop = run_stroop_task(cfg, seed=seed + 4, train_steps=stroop_steps, eval_trials=280)
        nb_m, rnn, hidden = run_nback_task(cfg, seed=seed + 5, train_steps=nback_steps)
        w_m, _ = analyze_rnn_weights_and_states(rnn, hidden)
        gw = run_rl_gridworld_task(cfg, seed=seed + 6, n_episodes=gw_eps, eval_episodes=30)
        igt = run_igt_task(cfg, seed=seed + 7)
        wcst = run_wcst_task(cfg, seed=seed + 8)

        row: dict[str, float] = {"subject_idx": float(i)}
        for pname in param_names:
            row[f"true_{pname}"] = float(overrides[pname])
        row.update(gng)
        for k, v in bandit.items():
            if k != "optimal_choice_curve":
                row[k] = float(v)  # type: ignore[arg-type]
        for k, v in dd.items():
            if k != "indifference_points":
                row[k] = float(v)  # type: ignore[arg-type]
        row.update(stroop)
        row.update(nb_m)
        row.update(w_m)
        for k, v in gw.items():
            if k not in ("learning_curve", "visitation_map"):
                row[k] = float(v)  # type: ignore[arg-type]
        row.update(igt)
        row.update(wcst)
        rows.append(row)

    df = pd.DataFrame(rows)

    # 5-fold cross-validated Ridge regression with inner closed-form LOO lambda selection
    x_raw = df[RECOVERY_FEATURES].to_numpy(dtype=np.float64)
    n_folds = min(5, max(3, n_subjects // 5))
    folds = np.arange(n_subjects) % n_folds
    lam_grid = (0.5, 2.0, 10.0, 40.0, 160.0, 400.0)

    pred_matrix = np.zeros((n_subjects, len(param_names)), dtype=np.float64)
    true_matrix = np.column_stack([df[f"true_{p}"].to_numpy(dtype=np.float64) for p in param_names])

    for fold in range(n_folds):
        te = folds == fold
        tr = ~te
        mu = np.mean(x_raw[tr], axis=0, keepdims=True)
        sd = np.std(x_raw[tr], axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)

        x_tr_lin = (x_raw[tr] - mu) / sd
        x_te_lin = (x_raw[te] - mu) / sd
        x_tr = np.hstack([x_tr_lin, np.ones((np.sum(tr), 1))])
        x_te = np.hstack([x_te_lin, np.ones((np.sum(te), 1))])

        eye_mat = np.eye(x_tr.shape[1], dtype=np.float64)
        eye_mat[-1, -1] = 0.0  # Do not regularize bias
        xtx = x_tr.T @ x_tr

        # Select optimal lambda per target via exact closed-form LOO MSE
        for j in range(len(param_names)):
            y_tr_j = true_matrix[tr, j]
            best_mse = float("inf")
            best_w = None
            for lam in lam_grid:
                inv_mat = np.linalg.inv(xtx + lam * eye_mat)
                w_cand = inv_mat @ (x_tr.T @ y_tr_j)
                y_hat_tr = x_tr @ w_cand
                h_diag = np.sum((x_tr @ inv_mat) * x_tr, axis=1)
                denom = np.clip(1.0 - h_diag, 1e-4, None)
                loo_err = (y_tr_j - y_hat_tr) / denom
                loo_mse = float(np.mean(loo_err ** 2))
                if loo_mse < best_mse:
                    best_mse = loo_mse
                    best_w = w_cand
            pred_matrix[te, j] = x_te @ best_w

    for j, pname in enumerate(param_names):
        lo, hi = LATENT_PARAM_BOUNDS[pname]
        df[f"pred_{pname}"] = np.clip(pred_matrix[:, j], lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))

    # Identifiability metrics & cross-correlation matrix (true_j vs pred_k)
    corr_mat = np.zeros((len(param_names), len(param_names)), dtype=np.float64)
    recovery_stats: list[dict[str, float | str]] = []

    for j, pname in enumerate(param_names):
        y_t = true_matrix[:, j]
        y_p = df[f"pred_{pname}"].to_numpy(dtype=np.float64)
        r_val, p_val = pearsonr(y_t, y_p)
        ss_res = float(np.sum((y_t - y_p) ** 2))
        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
        r2 = float(1.0 - ss_res / max(1e-12, ss_tot))
        mae = float(np.mean(np.abs(y_t - y_p)))
        recovery_stats.append(
            {
                "parameter": pname,
                "pearson_r": float(r_val),
                "p_value": float(p_val),
                "r2": r2,
                "mae": mae,
            }
        )
        for k, pname_k in enumerate(param_names):
            yp_k = df[f"pred_{pname_k}"].to_numpy(dtype=np.float64)
            corr_mat[j, k] = float(pearsonr(y_t, yp_k)[0])

    summary = {
        "n_subjects": n_subjects,
        "n_folds": n_folds,
        "param_names": param_names,
        "recovery_stats": recovery_stats,
        "mean_pearson_r": float(np.mean([s["pearson_r"] for s in recovery_stats])),  # type: ignore[arg-type]
        "identifiability_matrix": corr_mat.tolist(),
    }
    return df, summary
